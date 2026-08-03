#include "chat.h"

#include <stdio.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int chat_render(char *buf, int bufsz, const ChatMessage *msgs, int n,
                int add_generation_prompt, int enable_thinking) {
    int off = 0;
#define APPEND(...) do {                                        \
        int _w = snprintf(buf + off, (size_t)(bufsz - off), __VA_ARGS__); \
        if (_w < 0 || _w >= bufsz - off) return -1;             \
        off += _w;                                              \
    } while (0)

    for (int i = 0; i < n; i++)
        APPEND("<|im_start|>%s\n%s<|im_end|>\n", msgs[i].role, msgs[i].content);

    if (add_generation_prompt) {
        APPEND("<|im_start|>assistant\n");
        // 关闭思考 = 直接写一个【空的】 think 块，逼模型跳过推演。
        // 开启思考 = 只开个头，让模型自己往下写。
        // 训练时助手回复永远以 <think> 开头，所以关闭时也不能干脆不写。
        if (enable_thinking) APPEND("<think>\n");
        else                 APPEND("<think>\n\n</think>\n\n");
    }
#undef APPEND
    return off;
}

int generate(RunState *s, const Config *c, const Weights *w, const Tokenizer *tk,
             Sampler *sp, const int *prompt_ids, int n_prompt, int max_new,
             TokenCallback cb, void *ctx, GenStats *stats) {
    if (n_prompt <= 0) return 0;

    int eos1 = tokenizer_id_of(tk, "<|im_end|>");
    int eos2 = tokenizer_id_of(tk, "<|endoftext|>");

    GenStats st = { .n_prompt = n_prompt };
    char piece[512];

    // ---------------- Prefill ----------------
    // 把提示词逐个喂进去建立 KV Cache。
    // 只有最后一个 token 的 logits 有用 —— 前面那些位置的输出在推理时是浪费的
    //（训练时才有用：一次算出所有位置的损失）。
    double t0 = now_sec();
    int pos = 0;
    for (; pos < n_prompt; pos++) {
        if (pos >= c->max_seq_len) break;
        forward(s, c, w, prompt_ids[pos], pos);
    }
    st.prefill_sec = now_sec() - t0;

    // ---------------- Decode ----------------
    t0 = now_sec();
    int token = sampler_pick(sp, s->logits, c->vocab_size);

    for (int i = 0; i < max_new && pos < c->max_seq_len; i++) {
        if (token == eos1 || token == eos2) { st.stopped_by_eos = 1; break; }

        int len = tokenizer_decode_one(tk, token, piece, (int)sizeof(piece), 1);
        st.n_generated++;
        if (cb && !cb(ctx, piece, len, token)) break;

        forward(s, c, w, token, pos);
        pos++;
        token = sampler_pick(sp, s->logits, c->vocab_size);
    }
    st.decode_sec = now_sec() - t0;

    if (stats) *stats = st;
    return st.n_generated;
}
