// 对话模板 + 生成循环
#ifndef CHAT_H
#define CHAT_H

#include "config.h"
#include "model.h"
#include "sample.h"
#include "tokenizer.h"
#include "weights.h"

#define MAX_MESSAGES 64

typedef struct {
    const char *role;      // "system" / "user" / "assistant"
    const char *content;
} ChatMessage;

// 把消息列表渲染成 Qwen3 的对话格式文本。
// 格式（与 tokenizer_config.json 里的 Jinja 模板一致）:
//   <|im_start|>system\n{sys}<|im_end|>\n
//   <|im_start|>user\n{msg}<|im_end|>\n
//   <|im_start|>assistant\n
//   [关闭思考时追加] <think>\n\n</think>\n\n
// 返回写入长度；缓冲不够返回 -1。
int chat_render(char *buf, int bufsz, const ChatMessage *msgs, int n,
                int add_generation_prompt, int enable_thinking);

// 生成回调：每产生一个 token 就调一次，用于流式输出。
// 返回 0 表示请求中止。
typedef int (*TokenCallback)(void *ctx, const char *text, int len, int token_id);

typedef struct {
    int   n_prompt;        // 提示词 token 数
    int   n_generated;     // 生成的 token 数
    double prefill_sec;
    double decode_sec;
    int   stopped_by_eos;
} GenStats;

// 完整生成。prompt_ids 是已经编码好的提示词。
int generate(RunState *s, const Config *c, const Weights *w, const Tokenizer *tk,
             Sampler *sp, const int *prompt_ids, int n_prompt, int max_new,
             TokenCallback cb, void *ctx, GenStats *stats);

#endif
