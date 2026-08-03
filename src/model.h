// 运行时状态与前向计算
#ifndef MODEL_H
#define MODEL_H

#include "config.h"
#include "weights.h"

// 运行时缓冲区。所有临时空间在初始化时一次性分配好，
// 前向过程中反复复用 —— 生成每个 token 都不再 malloc。
typedef struct {
    // --- 前向临时缓冲 ---
    float *x;        // [hidden]      残差流，贯穿整个网络的主干
    float *xb;       // [hidden]      归一化/投影的临时结果
    float *xb2;      // [q_dim]       注意力输出（16 头拼起来 = 2048）
    float *q;        // [q_dim]
    float *k;        // [kv_dim]      当前 token 的 k，算完写进 cache
    float *v;        // [kv_dim]
    float *att;      // [n_heads * max_seq_len]   注意力分数
    float *hb;       // [intermediate]  MLP gate 分支
    float *hb2;      // [intermediate]  MLP up 分支
    float *logits;   // [vocab]

    // --- KV Cache ---
    // 布局 [layer][pos][kv_dim]：追加新 token 时写的是一段【连续】内存。
    // 换成 [layer][kv_head][pos][head_dim] 的话，追加要跳着写 8 个不连续的段。
    float *k_cache;
    float *v_cache;

    // --- 预计算 ---
    float *inv_freq; // [head_dim/2]  RoPE 的 64 个频率，只算一次

    size_t bytes;    // 总占用，用于报告
} RunState;

int  runstate_init(RunState *s, const Config *c, char *err, int errsz);
void runstate_free(RunState *s);

// 单层前向。读写 s->x（原地更新残差流），并把本 token 的 k/v 写进 cache。
//   layer_idx: 第几层（决定用 cache 的哪一段）
//   pos:       当前 token 在序列中的位置，从 0 开始
void layer_forward(RunState *s, const Config *c, const LayerWeights *w,
                   int layer_idx, int pos);

// 完整前向：token id + 位置 → s->logits（[vocab] 个分数）
// 会把本 token 的 k/v 写进 KV Cache，所以必须按 pos 递增顺序调用。
void forward(RunState *s, const Config *c, const Weights *w, int token, int pos);

#endif
