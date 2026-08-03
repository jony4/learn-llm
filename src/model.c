#include "model.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ops.h"

int runstate_init(RunState *s, const Config *c, char *err, int errsz) {
    memset(s, 0, sizeof(*s));

    size_t H  = (size_t)c->hidden_size;
    size_t I  = (size_t)c->intermediate_size;
    size_t Q  = (size_t)c->q_dim;
    size_t KV = (size_t)c->kv_dim;
    size_t V  = (size_t)c->vocab_size;
    size_t T  = (size_t)c->max_seq_len;
    size_t L  = (size_t)c->n_layers;

    size_t cache_floats = L * T * KV;      // 一份 K 或 V 的大小

    struct { float **p; size_t n; } bufs[] = {
        { &s->x,        H }, { &s->xb,  H }, { &s->xb2, Q },
        { &s->q,        Q }, { &s->k,   KV }, { &s->v,  KV },
        { &s->att,      (size_t)c->n_heads * T },
        { &s->hb,       I }, { &s->hb2, I },
        { &s->logits,   V },
        { &s->k_cache,  cache_floats },
        { &s->v_cache,  cache_floats },
        { &s->inv_freq, (size_t)c->head_dim / 2 },
    };

    for (int i = 0; i < (int)(sizeof(bufs) / sizeof(bufs[0])); i++) {
        *bufs[i].p = calloc(bufs[i].n, sizeof(float));
        if (!*bufs[i].p) {
            snprintf(err, errsz, "运行时缓冲分配失败（第 %d 块，%zu 个 float）", i, bufs[i].n);
            runstate_free(s);
            return 0;
        }
        s->bytes += bufs[i].n * sizeof(float);
    }

    rope_init(s->inv_freq, c->head_dim, c->rope_theta);
    return 1;
}

void runstate_free(RunState *s) {
    float *ps[] = { s->x, s->xb, s->xb2, s->q, s->k, s->v, s->att,
                    s->hb, s->hb2, s->logits, s->k_cache, s->v_cache, s->inv_freq };
    for (int i = 0; i < (int)(sizeof(ps) / sizeof(ps[0])); i++) free(ps[i]);
    memset(s, 0, sizeof(*s));
}

void layer_forward(RunState *s, const Config *c, const LayerWeights *w,
                   int layer_idx, int pos) {
    const int H  = c->hidden_size;
    const int I  = c->intermediate_size;
    const int D  = c->head_dim;
    const int Q  = c->q_dim;
    const int KV = c->kv_dim;
    const int NH = c->n_heads;
    const int NKV = c->n_kv_heads;

    // 本层的 KV Cache 起点
    float *kc = s->k_cache + (size_t)layer_idx * c->max_seq_len * KV;
    float *vc = s->v_cache + (size_t)layer_idx * c->max_seq_len * KV;

    // ===================== Attention 块 =====================

    // 1) 归一化（残差流本身不动，结果写到 xb）
    rmsnorm(s->xb, s->x, w->input_layernorm, H, c->rms_eps);

    // 2) 投影出 q / k / v
    matmul(s->q, w->q_proj, s->xb, H, Q);
    matmul(s->k, w->k_proj, s->xb, H, KV);
    matmul(s->v, w->v_proj, s->xb, H, KV);

    // 3) QK-Norm：对【每个头】单独做 RMSNorm，长度是 head_dim(128) 而不是 q_dim(2048)
    //    ⚠️ 顺序很关键：先 norm 再 rope。反了数值就错。
    for (int h = 0; h < NH; h++)
        rmsnorm(s->q + h * D, s->q + h * D, w->q_norm, D, c->rms_eps);
    for (int h = 0; h < NKV; h++)
        rmsnorm(s->k + h * D, s->k + h * D, w->k_norm, D, c->rms_eps);

    // 4) RoPE：注入位置信息。只作用于 q 和 k，v 不需要
    //    （v 是"内容"，内容本身和位置无关；位置信息只影响"谁该看谁"）
    for (int h = 0; h < NH; h++)
        rope_apply(s->q + h * D, s->inv_freq, D, pos);
    for (int h = 0; h < NKV; h++)
        rope_apply(s->k + h * D, s->inv_freq, D, pos);

    // 5) 把当前 token 的 k/v 追加进 cache
    memcpy(kc + (size_t)pos * KV, s->k, (size_t)KV * sizeof(float));
    memcpy(vc + (size_t)pos * KV, s->v, (size_t)KV * sizeof(float));

    // 6) 多头注意力
    for (int h = 0; h < NH; h++) {
        // ★ GQA 映射：q 头 → kv 头是【整除】，不是取模。
        //   kv_mul=2 时：q头 0,1 → kv头 0；q头 2,3 → kv头 1 ...
        //   写成 h % NKV 的话注意力会算到完全错误的头上，而且不会报错。
        const int kvh = h / c->kv_mul;
        const float *qh = s->q + h * D;
        float *att = s->att + (size_t)h * c->max_seq_len;

        // 6a) 和历史上每个位置算相关度
        //     只算到 pos 为止 —— 这就是【因果掩码】：不许看未来。
        //     不需要真的构造一个 mask 矩阵，循环边界就是掩码。
        for (int t = 0; t <= pos; t++)
            att[t] = dot_f32(qh, kc + (size_t)t * KV + kvh * D, D) * c->attn_scale;

        // 6b) 分数 → 概率
        softmax_inplace(att, pos + 1);

        // 6c) 按概率加权求和 v
        float *out = s->xb2 + h * D;
        memset(out, 0, (size_t)D * sizeof(float));
        for (int t = 0; t <= pos; t++) {
            const float *vt = vc + (size_t)t * KV + kvh * D;
            const float a = att[t];
            for (int i = 0; i < D; i++) out[i] += a * vt[i];
        }
    }

    // 7) 输出投影，从 q_dim(2048) 压回 hidden(1024)
    matmul(s->xb, w->o_proj, s->xb2, Q, H);

    // 8) 残差连接
    for (int i = 0; i < H; i++) s->x[i] += s->xb[i];

    // ===================== MLP 块 =====================

    rmsnorm(s->xb, s->x, w->post_attention_layernorm, H, c->rms_eps);

    matmul(s->hb,  w->gate_proj, s->xb, H, I);
    matmul(s->hb2, w->up_proj,   s->xb, H, I);
    swiglu(s->hb, s->hb, s->hb2, I);            // hb = silu(gate) * up

    matmul(s->xb, w->down_proj, s->hb, I, H);

    for (int i = 0; i < H; i++) s->x[i] += s->xb[i];
}

void forward(RunState *s, const Config *c, const Weights *w, int token, int pos) {
    const int H = c->hidden_size;

    // 1) 查表：token id → 词向量。这就是 embed_tokens 那 1.5 亿参数的全部工作 ——
    //    纯粹的查表，一次乘法都没有。
    memcpy(s->x, w->embed_tokens + (size_t)token * H, (size_t)H * sizeof(float));

    // 2) 过 28 层
    for (int l = 0; l < c->n_layers; l++)
        layer_forward(s, c, &w->layers[l], l, pos);

    // 3) 最后一次归一化
    rmsnorm(s->xb, s->x, w->final_norm, H, c->rms_eps);

    // 4) 映射到词表：[151936, 1024] @ [1024] —— 单个 token 计算量的 26% 都在这一步
    matmul(s->logits, w->lm_head, s->xb, H, c->vocab_size);
}
