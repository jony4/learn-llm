// 从零实现 Qwen3-0.6B 推理 —— 纯 C，无任何深度学习框架
//
//   info    检查模型文件、打印结构
//   gen     单轮生成
//   chat    交互式多轮对话
//   serve   OpenAI 兼容的 HTTP 服务
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "chat.h"
#include "config.h"
#include "model.h"
#include "safetensors.h"
#include "sample.h"
#include "server.h"
#include "tokenizer.h"
#include "weights.h"

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void usage(const char *prog) {
    fprintf(stderr,
        "用法: %s <命令> [选项]\n\n"
        "命令:\n"
        "  info                     打印模型结构并自检\n"
        "  gen  \"提示词\"            单轮生成\n"
        "  chat                     交互式多轮对话\n"
        "  serve                    启动 OpenAI 兼容的 HTTP 服务\n\n"
        "选项:\n"
        "  -m <目录>      模型目录（默认 ../models/Qwen3-0.6B）\n"
        "  -n <数量>      最多生成多少 token（默认 256）\n"
        "  -t <温度>      采样温度，0 = 贪心（默认 0.7）\n"
        "  -p <top_p>     核采样阈值（默认 0.8）\n"
        "  -k <top_k>     只保留前 k 个候选（默认 20）\n"
        "  -c <长度>      上下文长度 / KV Cache 大小（默认 2048）\n"
        "  -s <种子>      随机种子\n"
        "  --think        开启思考模式\n"
        "  --host <ip>    服务监听地址（默认 127.0.0.1）\n"
        "  --port <端口>  服务端口（默认 8080）\n"
        "  -q             安静模式\n", prog);
}

typedef struct {
    Config     cfg;
    SafeTensors st;
    Weights    w;
    RunState   rs;
    Tokenizer  tk;
} Runtime;

static int runtime_load(Runtime *rt, const char *dir, int ctx_len, int verbose) {
    char err[256];
    double t0 = now_sec();

    if (!config_load(&rt->cfg, dir, err, sizeof(err))) {
        fprintf(stderr, "错误: %s\n", err);
        return 0;
    }
    if (ctx_len > 0) rt->cfg.max_seq_len = ctx_len;
    if (rt->cfg.max_seq_len > rt->cfg.max_position)
        rt->cfg.max_seq_len = rt->cfg.max_position;

    char path[1024];
    snprintf(path, sizeof(path), "%s/model.safetensors", dir);
    if (!st_open(&rt->st, path)) { fprintf(stderr, "错误: %s\n", rt->st.error); return 0; }

    if (!weights_load(&rt->w, &rt->cfg, &rt->st, err, sizeof(err))) {
        fprintf(stderr, "错误: %s\n", err);
        return 0;
    }
    if (!runstate_init(&rt->rs, &rt->cfg, err, sizeof(err))) {
        fprintf(stderr, "错误: %s\n", err);
        return 0;
    }
    if (!tokenizer_load(&rt->tk, dir, err, sizeof(err))) {
        fprintf(stderr, "错误: %s\n", err);
        return 0;
    }

    if (verbose) {
        double mb_w = (double)rt->w.n_floats * 4 / (1024 * 1024);
        double mb_s = (double)rt->rs.bytes / (1024 * 1024);
        printf("模型已就绪  %.1fs\n", now_sec() - t0);
        printf("  参数        %.0fM (fp32, %.0f MB)\n",
               (double)rt->w.n_floats / 1e6, mb_w);
        printf("  运行时      %.0f MB（KV Cache 占 %.0f MB, 上下文 %d）\n",
               mb_s,
               2.0 * rt->cfg.n_layers * rt->cfg.max_seq_len * rt->cfg.kv_dim * 4
                   / (1024 * 1024),
               rt->cfg.max_seq_len);
        printf("  词表        %d\n", rt->tk.vocab_size);
    }
    return 1;
}

static void runtime_free(Runtime *rt) {
    tokenizer_free(&rt->tk);
    runstate_free(&rt->rs);
    weights_free(&rt->w);
    st_close(&rt->st);
}

// 流式打印到终端
static int print_cb(void *ctx, const char *text, int len, int id) {
    (void)ctx; (void)id;
    fwrite(text, 1, (size_t)len, stdout);
    fflush(stdout);
    return 1;
}

// 边打印边收集（多轮对话要把回复追加进历史）
typedef struct { char *buf; int len, cap; } Collector;

static int collect_cb(void *ctx, const char *text, int len, int id) {
    (void)id;
    Collector *c = (Collector *)ctx;
    fwrite(text, 1, (size_t)len, stdout);
    fflush(stdout);
    if (c->len + len < c->cap) {
        memcpy(c->buf + c->len, text, (size_t)len);
        c->len += len;
        c->buf[c->len] = 0;
    }
    return 1;
}

static void report(const GenStats *st) {
    fprintf(stderr,
        "\n\n[ prefill %d tok / %.2fs = %.0f tok/s | decode %d tok / %.2fs = %.1f tok/s ]\n",
        st->n_prompt, st->prefill_sec, st->n_prompt / (st->prefill_sec + 1e-9),
        st->n_generated, st->decode_sec, st->n_generated / (st->decode_sec + 1e-9));
}

int main(int argc, char **argv) {
    // 行缓冲：输出重定向到文件时默认是块缓冲，日志要攒满 4KB 才落盘，
    // 后台跑服务时看不到实时请求日志。
    setvbuf(stdout, NULL, _IOLBF, 0);

    if (argc < 2) { usage(argv[0]); return 1; }

    const char *cmd = argv[1];
    const char *dir = "../models/Qwen3-0.6B";
    const char *host = "127.0.0.1";
    const char *prompt = NULL;
    int port = 8080, max_new = 256, ctx_len = 2048, top_k = 20, seed = 0;
    int thinking = 0, verbose = 1;
    float temp = 0.7f, top_p = 0.8f;

    for (int i = 2; i < argc; i++) {
        if      (!strcmp(argv[i], "-m") && i + 1 < argc) dir = argv[++i];
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) max_new = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "-p") && i + 1 < argc) top_p = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "-k") && i + 1 < argc) top_k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-c") && i + 1 < argc) ctx_len = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-s") && i + 1 < argc) seed = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--think"))            thinking = 1;
        else if (!strcmp(argv[i], "--host") && i + 1 < argc) host = argv[++i];
        else if (!strcmp(argv[i], "--port") && i + 1 < argc) port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-q"))                 verbose = 0;
        else if (argv[i][0] != '-')                      prompt = argv[i];
    }

    // ---------------- info ----------------
    if (!strcmp(cmd, "info")) {
        Runtime rt;
        if (!runtime_load(&rt, dir, ctx_len, 0)) return 1;
        config_print(&rt.cfg);
        printf("\n权重文件 %.2f GiB, %d 个张量\n",
               (double)rt.st.map_size / (1024.0 * 1024 * 1024), rt.st.count);
        printf("独立参数 %.3fM (fp32 占用 %.0f MB)%s\n",
               (double)rt.w.n_floats / 1e6, (double)rt.w.n_floats * 4 / (1024 * 1024),
               rt.w.lm_head_tied ? "，lm_head 与 embed 共享" : "");
        printf("词表 %d，特殊 token %d 个\n", rt.tk.vocab_size, rt.tk.n_special);
        printf("  <|im_start|> = %d\n", tokenizer_id_of(&rt.tk, "<|im_start|>"));
        printf("  <|im_end|>   = %d\n", tokenizer_id_of(&rt.tk, "<|im_end|>"));
        runtime_free(&rt);
        return 0;
    }

    // ---------------- gen ----------------
    if (!strcmp(cmd, "gen")) {
        if (!prompt) { fprintf(stderr, "gen 需要一个提示词参数\n"); return 1; }
        Runtime rt;
        if (!runtime_load(&rt, dir, ctx_len, verbose)) return 1;

        ChatMessage msg = { "user", prompt };
        static char rendered[512 * 1024];
        if (chat_render(rendered, sizeof(rendered), &msg, 1, 1, thinking) < 0) {
            fprintf(stderr, "提示词太长\n");
            return 1;
        }
        static int ids[8192];
        int n = tokenizer_encode(&rt.tk, rendered, 1, ids, 8192);
        if (verbose) fprintf(stderr, "\n提示词 %d tokens\n---\n", n);

        Sampler sp;
        sampler_init(&sp, temp, top_p, top_k, (unsigned long long)(seed ? seed : time(NULL)));
        GenStats st;
        generate(&rt.rs, &rt.cfg, &rt.w, &rt.tk, &sp, ids, n, max_new,
                 print_cb, NULL, &st);
        if (verbose) report(&st);
        else printf("\n");
        runtime_free(&rt);
        return 0;
    }

    // ---------------- chat ----------------
    if (!strcmp(cmd, "chat")) {
        Runtime rt;
        if (!runtime_load(&rt, dir, ctx_len, verbose)) return 1;

        printf("\n多轮对话已就绪（输入 /exit 退出，/reset 清空历史）\n");
        printf("思考模式: %s\n\n", thinking ? "开" : "关");

        // 每轮都要把【全部历史】重新编码 —— 模型没有记忆，
        // 所谓"多轮"就是把整段对话重新喂一遍。
        static char hist[256 * 1024];
        int hist_len = 0;
        static char line[16 * 1024];
        static char rendered[512 * 1024];
        static int ids[8192];
        Sampler sp;
        sampler_init(&sp, temp, top_p, top_k, (unsigned long long)(seed ? seed : time(NULL)));

        for (;;) {
            printf("\033[1m你 >\033[0m ");
            fflush(stdout);
            if (!fgets(line, sizeof(line), stdin)) break;
            line[strcspn(line, "\n")] = 0;
            if (!strcmp(line, "/exit")) break;
            if (!strcmp(line, "/reset")) { hist_len = 0; printf("（历史已清空）\n"); continue; }
            if (!line[0]) continue;

            hist_len += snprintf(hist + hist_len, sizeof(hist) - (size_t)hist_len,
                                 "<|im_start|>user\n%s<|im_end|>\n", line);
            int n2 = snprintf(rendered, sizeof(rendered),
                              "%s<|im_start|>assistant\n%s", hist,
                              thinking ? "<think>\n" : "<think>\n\n</think>\n\n");
            (void)n2;

            int n = tokenizer_encode(&rt.tk, rendered, 1, ids, 8192);
            if (n >= rt.cfg.max_seq_len - 64) {
                printf("（上下文满了，自动清空历史）\n");
                hist_len = 0;
                continue;
            }

            printf("\033[1m助手 >\033[0m ");
            fflush(stdout);

            // 一边打印一边收集：回复要追加进历史，下一轮才能带上下文
            static char replybuf[128 * 1024];
            Collector col = { replybuf, 0, (int)sizeof(replybuf) };

            GenStats st;
            generate(&rt.rs, &rt.cfg, &rt.w, &rt.tk, &sp, ids, n, max_new,
                     collect_cb, &col, &st);

            hist_len += snprintf(hist + hist_len, sizeof(hist) - (size_t)hist_len,
                                 "<|im_start|>assistant\n%.*s<|im_end|>\n",
                                 col.len, col.buf);

            printf("\n");
            fprintf(stderr, "[ %d tok, %.1f tok/s ]\n",
                    st.n_generated, st.n_generated / (st.decode_sec + 1e-9));
        }
        runtime_free(&rt);
        return 0;
    }

    // ---------------- serve ----------------
    if (!strcmp(cmd, "serve")) {
        Runtime rt;
        if (!runtime_load(&rt, dir, ctx_len, verbose)) return 1;

        ServerCtx sc = {
            .cfg = &rt.cfg, .w = &rt.w, .tk = &rt.tk, .rs = &rt.rs,
            .model_name = "qwen3-0.6b",
            .default_max_tokens = max_new,
            .enable_thinking = thinking,
            .verbose = verbose,
        };
        int rc = server_run(&sc, host, port);
        runtime_free(&rt);
        return rc;
    }

    usage(argv[0]);
    return 1;
}
