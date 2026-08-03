// OpenAI 兼容的 HTTP 服务
//
// 实现的端点：
//   POST /v1/chat/completions   对话补全（支持 stream=true 的 SSE 流式）
//   GET  /v1/models             模型列表
//   GET  /health
//
// 单线程、一次处理一个请求 —— 因为模型本身就只有一份 KV Cache，
// 并发要么加锁排队，要么每个连接一份 cache（448 MB 一份，撑不住几个）。
// 真实推理引擎靠 continuous batching 解决，那是另一个量级的工程。
#ifndef SERVER_H
#define SERVER_H

#include "chat.h"

typedef struct {
    const Config    *cfg;
    const Weights   *w;
    const Tokenizer *tk;
    RunState        *rs;
    const char      *model_name;
    int              default_max_tokens;
    int              enable_thinking;
    int              verbose;
} ServerCtx;

int server_run(ServerCtx *sc, const char *host, int port);

#endif
