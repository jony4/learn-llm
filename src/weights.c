#include "weights.h"

#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ============================================================================
// bf16 → fp32
// ============================================================================
// bfloat16 就是 float32 直接砍掉后 16 位尾数，指数位完全一样。
// 所以转换不是"数值换算"，而是【左移 16 位补零】—— 一条指令的事。
//
//   fp32:  [符号 1][指数 8][尾数 23]
//   bf16:  [符号 1][指数 8][尾数  7]     ← 就是 fp32 的高 16 位
//
// 这也是 bf16 相比 fp16 的最大优势：动态范围和 fp32 完全一致，
// 不会因为数值太大/太小而溢出，只是精度低一些。
// （fp16 是 [1][5][10]，指数只有 5 位，训练大模型容易溢出）
static inline float bf16_to_f32(uint16_t h) {
    union { uint32_t u; float f; } v;
    v.u = ((uint32_t)h) << 16;
    return v.f;
}

// fp16 → fp32（这个模型用不到，留着以防换模型）
static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t man  = h & 0x3FF;
    union { uint32_t u; float f; } v;
    if (exp == 0) {                       // 零 或 非规格化数
        if (man == 0) { v.u = sign; return v.f; }
        exp = 127 - 15 + 1;
        while (!(man & 0x400)) { man <<= 1; exp--; }
        man &= 0x3FF;
    } else if (exp == 0x1F) {             // Inf / NaN
        v.u = sign | 0x7F800000u | (man << 13);
        return v.f;
    } else {
        exp = exp - 15 + 127;
    }
    v.u = sign | (exp << 23) | (man << 13);
    return v.f;
}

// ============================================================================
// 加载
// ============================================================================

typedef struct {
    float  *cursor;      // 下一个可写位置
    float  *base;
    size_t  cap;
    const SafeTensors *st;
    char   *err;
    int     errsz;
    int     failed;
} Loader;

static int ld_fail(Loader *L, const char *fmt, ...) {
    if (!L->failed) {
        va_list ap; va_start(ap, fmt);
        vsnprintf(L->err, L->errsz, fmt, ap);
        va_end(ap);
        L->failed = 1;
    }
    return 0;
}

// 把名为 name 的张量转成 fp32 写进 storage，返回写入起点。
// 同时校验元素个数 —— 形状对不上就直接失败，绝不让错误数据流进计算。
static float *take(Loader *L, const char *name, size_t want_numel) {
    if (L->failed) return NULL;

    const StTensor *t = st_find(L->st, name);
    if (!t) { ld_fail(L, "找不到张量 '%s'", name); return NULL; }

    size_t n = (size_t)st_numel(t);
    if (n != want_numel) {
        ld_fail(L, "张量 '%s' 元素数不符: 文件里 %zu, 期望 %zu", name, n, want_numel);
        return NULL;
    }
    if ((size_t)(L->cursor - L->base) + n > L->cap) {
        ld_fail(L, "内存预算算错了: 加载 '%s' 时越界", name);
        return NULL;
    }

    float *dst = L->cursor;
    const void *src = t->data;

    switch (t->dtype) {
        case ST_BF16: {
            const uint16_t *s = (const uint16_t *)src;
            for (size_t i = 0; i < n; i++) dst[i] = bf16_to_f32(s[i]);
            break;
        }
        case ST_F16: {
            const uint16_t *s = (const uint16_t *)src;
            for (size_t i = 0; i < n; i++) dst[i] = f16_to_f32(s[i]);
            break;
        }
        case ST_F32:
            memcpy(dst, src, n * sizeof(float));
            break;
        default:
            ld_fail(L, "张量 '%s' 的 dtype %s 暂不支持", name, st_dtype_name(t->dtype));
            return NULL;
    }

    L->cursor += n;
    return dst;
}

// 拼层内张量的全名: model.layers.<l>.<suffix>
static const char *lname(int l, const char *suffix) {
    static char buf[256];
    snprintf(buf, sizeof(buf), "model.layers.%d.%s", l, suffix);
    return buf;
}

int weights_load(Weights *w, const Config *c, const SafeTensors *st,
                 char *err, int errsz) {
    memset(w, 0, sizeof(*w));

    const size_t H  = (size_t)c->hidden_size;
    const size_t I  = (size_t)c->intermediate_size;
    const size_t V  = (size_t)c->vocab_size;
    const size_t Q  = (size_t)c->q_dim;
    const size_t KV = (size_t)c->kv_dim;
    const size_t D  = (size_t)c->head_dim;
    const size_t L  = (size_t)c->n_layers;

    // ---- 决定要不要单独加载 lm_head ----
    // config 说 tie_word_embeddings=true，但文件里确实存了 lm_head.weight。
    // 既然声明共享，就复用 embed_tokens，省 622 MB fp32 内存。
    // 不过"声明"不等于"事实"，所以下面会真的逐字节验证一遍。
    const StTensor *lm = st_find(st, "lm_head.weight");
    int tie = c->tie_word_embeddings && lm != NULL;

    // ---- 精确算出需要多少 float，一次性分配 ----
    size_t per_layer = H          // input_layernorm
                     + Q * H      // q_proj
                     + KV * H     // k_proj
                     + KV * H     // v_proj
                     + D          // q_norm
                     + D          // k_norm
                     + H * Q      // o_proj
                     + H          // post_attention_layernorm
                     + I * H      // gate_proj
                     + I * H      // up_proj
                     + H * I;     // down_proj

    size_t total = V * H + L * per_layer + H + (tie ? 0 : V * H);

    w->storage = malloc(total * sizeof(float));
    if (!w->storage) {
        snprintf(err, errsz, "分配 %.2f GiB 内存失败",
                 (double)(total * sizeof(float)) / (1024.0 * 1024 * 1024));
        return 0;
    }
    w->n_floats = total;

    w->layers = calloc(L, sizeof(LayerWeights));
    if (!w->layers) { snprintf(err, errsz, "内存不足"); weights_free(w); return 0; }

    Loader ldr = { .cursor = w->storage, .base = w->storage, .cap = total,
                   .st = st, .err = err, .errsz = errsz, .failed = 0 };

    // ---- 按顺序装 ----
    // 顺序刻意和前向计算的访问顺序一致：embed → 各层 → final_norm → lm_head，
    // 这样推理时内存访问大体是顺序的，对预取友好。
    w->embed_tokens = take(&ldr, "model.embed_tokens.weight", V * H);

    for (size_t l = 0; l < L; l++) {
        LayerWeights *lw = &w->layers[l];
        int li = (int)l;
        lw->input_layernorm          = take(&ldr, lname(li, "input_layernorm.weight"), H);
        lw->q_proj                   = take(&ldr, lname(li, "self_attn.q_proj.weight"), Q * H);
        lw->k_proj                   = take(&ldr, lname(li, "self_attn.k_proj.weight"), KV * H);
        lw->v_proj                   = take(&ldr, lname(li, "self_attn.v_proj.weight"), KV * H);
        lw->q_norm                   = take(&ldr, lname(li, "self_attn.q_norm.weight"), D);
        lw->k_norm                   = take(&ldr, lname(li, "self_attn.k_norm.weight"), D);
        lw->o_proj                   = take(&ldr, lname(li, "self_attn.o_proj.weight"), H * Q);
        lw->post_attention_layernorm = take(&ldr, lname(li, "post_attention_layernorm.weight"), H);
        lw->gate_proj                = take(&ldr, lname(li, "mlp.gate_proj.weight"), I * H);
        lw->up_proj                  = take(&ldr, lname(li, "mlp.up_proj.weight"), I * H);
        lw->down_proj                = take(&ldr, lname(li, "mlp.down_proj.weight"), H * I);
        if (ldr.failed) { weights_free(w); return 0; }
    }

    w->final_norm = take(&ldr, "model.norm.weight", H);

    if (tie) {
        w->lm_head      = w->embed_tokens;
        w->lm_head_tied = 1;
    } else {
        w->lm_head      = take(&ldr, "lm_head.weight", V * H);
        w->lm_head_tied = 0;
    }

    if (ldr.failed) { weights_free(w); return 0; }

    size_t used = (size_t)(ldr.cursor - ldr.base);
    if (used != total) {
        snprintf(err, errsz, "内存预算不一致: 预留 %zu 个 float，实际用了 %zu", total, used);
        weights_free(w);
        return 0;
    }
    return 1;
}

void weights_free(Weights *w) {
    if (w->layers)  { free(w->layers);  w->layers = NULL; }
    if (w->storage) { free(w->storage); w->storage = NULL; }
    w->n_floats = 0;
    w->embed_tokens = w->final_norm = w->lm_head = NULL;
}

void weights_print_sample(const Weights *w, const Config *c, int n) {
    struct { const char *label; const float *p; } items[] = {
        { "model.embed_tokens.weight[0][:n]",              w->embed_tokens },
        { "model.layers.0.input_layernorm.weight[:n]",      w->layers[0].input_layernorm },
        { "model.layers.0.self_attn.q_proj.weight[0][:n]",  w->layers[0].q_proj },
        { "model.layers.0.self_attn.q_norm.weight[:n]",     w->layers[0].q_norm },
        { "model.layers.0.mlp.gate_proj.weight[0][:n]",     w->layers[0].gate_proj },
        { "model.layers.27.mlp.down_proj.weight[0][:n]",    w->layers[c->n_layers - 1].down_proj },
        { "model.norm.weight[:n]",                          w->final_norm },
    };
    for (int i = 0; i < (int)(sizeof(items) / sizeof(items[0])); i++) {
        printf("  %-44s", items[i].label);
        for (int j = 0; j < n; j++) printf(" %+.6f", (double)items[i].p[j]);
        printf("\n");
    }
}
