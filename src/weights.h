// 模型权重：从 safetensors 加载并转成 fp32
//
// 内存布局的核心决策：所有权重放在【一整块】连续内存 storage 里，
// 下面所有指针都只是指向它内部的偏移。
//
//   好处 1  只 malloc 一次、free 一次，不可能漏
//   好处 2  内存连续，对 CPU 缓存友好
//   好处 3  以后要改成 mmap 直读、或者做量化，只需改这一处
//
// 矩阵一律按 safetensors 里的原样存：行主序，形状 [out_features, in_features]。
// 不做任何转置 —— 计算 y = W @ x 时，y[i] = dot(W + i*in, x, in)，
// 每个输出对应一段连续内存，缓存友好，也能直接喂给 BLAS。
#ifndef WEIGHTS_H
#define WEIGHTS_H

#include <stddef.h>

#include "config.h"
#include "safetensors.h"

typedef struct {
    float *input_layernorm;          // [hidden]
    float *q_proj;                   // [q_dim,  hidden]
    float *k_proj;                   // [kv_dim, hidden]
    float *v_proj;                   // [kv_dim, hidden]
    float *q_norm;                   // [head_dim]   注意是 head_dim，不是 hidden
    float *k_norm;                   // [head_dim]
    float *o_proj;                   // [hidden, q_dim]
    float *post_attention_layernorm; // [hidden]
    float *gate_proj;                // [inter, hidden]
    float *up_proj;                  // [inter, hidden]
    float *down_proj;                // [hidden, inter]
} LayerWeights;

typedef struct {
    float        *embed_tokens;      // [vocab, hidden]
    LayerWeights *layers;            // [n_layers]
    float        *final_norm;        // [hidden]
    float        *lm_head;           // [vocab, hidden]，tie 时直接等于 embed_tokens

    float  *storage;                 // 唯一的大块内存
    size_t  n_floats;                // storage 里有多少个 float
    int     lm_head_tied;            // 1 表示 lm_head 复用了 embed_tokens
} Weights;

int  weights_load(Weights *w, const Config *c, const SafeTensors *st,
                  char *err, int errsz);
void weights_free(Weights *w);

// 打印若干张量的前几个数，用于和 PyTorch 对拍
void weights_print_sample(const Weights *w, const Config *c, int n);

#endif
