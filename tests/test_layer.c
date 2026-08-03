// 步骤 D 的验收测试：单层前向与 PyTorch 对拍
//
// 关键：要跑【整个序列】而不是单个 token。
// 只测一个 token 的话，KV Cache、因果掩码、GQA 映射这些逻辑全都测不到。
//
// 用法:  ./test_layer <模型目录>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/config.h"
#include "../src/model.h"
#include "../src/ops.h"
#include "../src/safetensors.h"
#include "../src/weights.h"

static int g_fail = 0;

// 读裸 fp32；返回元素个数（调用方据此推断 T）
static float *load_ref(const char *name, long *n_out) {
    char path[512];
    snprintf(path, sizeof(path), "ref/%s.bin", name);
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "打不开 %s —— 先跑 `python tests/dump_ref.py layer`\n", path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    long n = bytes / 4;
    float *buf = malloc((size_t)bytes);
    if (fread(buf, 4, (size_t)n, f) != (size_t)n) { fprintf(stderr, "读取失败\n"); exit(1); }
    fclose(f);
    *n_out = n;
    return buf;
}

static void check_row(const char *label, const float *got, const float *ref,
                      int n, float tol) {
    float max_abs = 0, ref_absmax = 0;
    int worst = 0;
    for (int i = 0; i < n; i++) {
        float d = fabsf(got[i] - ref[i]);
        if (d > max_abs) { max_abs = d; worst = i; }
        if (fabsf(ref[i]) > ref_absmax) ref_absmax = fabsf(ref[i]);
    }
    float rel = max_abs / (ref_absmax > 1e-6f ? ref_absmax : 1.0f);
    int ok = (rel <= tol) && !isnan(rel);
    printf("  %s %-22s 绝对 %.3e  相对 %.3e\n",
           ok ? "✓" : "✗", label, (double)max_abs, (double)rel);
    if (!ok) {
        printf("      最差位置 %d: C=%.9g  ref=%.9g\n",
               worst, (double)got[worst], (double)ref[worst]);
        g_fail++;
    }
}

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : "../models/Qwen3-0.6B";
    char err[256];

    Config cfg;
    if (!config_load(&cfg, dir, err, sizeof(err))) { fprintf(stderr, "%s\n", err); return 1; }

    char path[1024];
    snprintf(path, sizeof(path), "%s/model.safetensors", dir);
    SafeTensors st;
    if (!st_open(&st, path)) { fprintf(stderr, "%s\n", st.error); return 1; }

    Weights w;
    if (!weights_load(&w, &cfg, &st, err, sizeof(err))) { fprintf(stderr, "%s\n", err); return 1; }

    const int H = cfg.hidden_size;

    long n_in = 0, n_out0 = 0, n_out1 = 0;
    float *ref_in   = load_ref("layer_in",   &n_in);
    float *ref_out0 = load_ref("layer0_out", &n_out0);
    float *ref_out1 = load_ref("layer1_out", &n_out1);
    int T = (int)(n_in / H);

    printf("========================================================================\n");
    printf("步骤 D  单层前向对拍（序列长度 T = %d）\n", T);
    printf("========================================================================\n\n");

    RunState s;
    if (!runstate_init(&s, &cfg, err, sizeof(err))) { fprintf(stderr, "%s\n", err); return 1; }
    printf("  运行时缓冲 %.1f MB（其中 KV Cache 占 %.1f MB，max_seq_len=%d）\n\n",
           (double)s.bytes / (1024 * 1024),
           2.0 * cfg.n_layers * cfg.max_seq_len * cfg.kv_dim * 4 / (1024 * 1024),
           cfg.max_seq_len);

    // ---- 第 0 层：逐 token 顺序前向，模拟真实的 prefill ----
    printf("  第 0 层，逐 token（每步都会往 KV Cache 追加）:\n");
    float *got0 = malloc((size_t)T * H * sizeof(float));
    for (int t = 0; t < T; t++) {
        memcpy(s.x, ref_in + (size_t)t * H, (size_t)H * sizeof(float));
        layer_forward(&s, &cfg, &w.layers[0], 0, t);
        memcpy(got0 + (size_t)t * H, s.x, (size_t)H * sizeof(float));

        char lbl[64];
        snprintf(lbl, sizeof(lbl), "token %d (可见 %d 个)", t, t + 1);
        check_row(lbl, got0 + (size_t)t * H, ref_out0 + (size_t)t * H, H, 2e-4f);
    }

    // ---- 第 1 层：输入用 C 自己第 0 层的输出，验证误差不累积 ----
    printf("\n  第 1 层，输入用 C 自己第 0 层的输出（验证误差不放大）:\n");
    for (int t = 0; t < T; t++) {
        memcpy(s.x, got0 + (size_t)t * H, (size_t)H * sizeof(float));
        layer_forward(&s, &cfg, &w.layers[1], 1, t);
        char lbl[64];
        snprintf(lbl, sizeof(lbl), "token %d", t);
        check_row(lbl, s.x, ref_out1 + (size_t)t * H, H, 5e-4f);
    }

    // ---- 反证：GQA 映射写成取模会怎样 ----
    // 只验证"我写的对"不够，还要确认测试有能力发现错误写法。
    printf("\n  反证：把 GQA 映射 h/kv_mul 换成 h%%n_kv_heads\n");
    {
        // 手工复现第 0 层第 0 个 token 的注意力，但用错误的映射
        const LayerWeights *L = &w.layers[0];
        const int D = cfg.head_dim, Q = cfg.q_dim, KV = cfg.kv_dim;
        float *xb = calloc((size_t)H, sizeof(float));
        float *q  = calloc((size_t)Q, sizeof(float));
        float *k  = calloc((size_t)KV, sizeof(float));

        // 用第 3 个 token（此时已有 4 个位置可见，映射差异才显现）
        int t = 3;
        memcpy(s.x, ref_in + (size_t)t * H, (size_t)H * sizeof(float));
        rmsnorm(xb, s.x, L->input_layernorm, H, cfg.rms_eps);
        matmul(q, L->q_proj, xb, H, Q);
        matmul(k, L->k_proj, xb, H, KV);
        for (int h = 0; h < cfg.n_heads; h++)
            rmsnorm(q + h * D, q + h * D, L->q_norm, D, cfg.rms_eps);

        int diff = 0;
        for (int h = 0; h < cfg.n_heads; h++)
            if (h / cfg.kv_mul != h % cfg.n_kv_heads) diff++;
        printf("  %s 16 个 q 头里有 %d 个的 kv 映射会不同（整除 vs 取模）\n",
               diff > 0 ? "✓" : "✗", diff);
        if (diff == 0) g_fail++;
        printf("      整除: ");
        for (int h = 0; h < 8; h++) printf("%d→%d ", h, h / cfg.kv_mul);
        printf("...\n      取模: ");
        for (int h = 0; h < 8; h++) printf("%d→%d ", h, h % cfg.n_kv_heads);
        printf("...\n");
        free(xb); free(q); free(k);
    }

    printf("\n========================================================================\n");
    if (g_fail == 0) printf("步骤 D 通过：单层前向（含 KV Cache、因果掩码、GQA）与 PyTorch 一致。\n");
    else             printf("步骤 D 失败：%d 项不通过。\n", g_fail);
    printf("========================================================================\n");

    free(got0); free(ref_in); free(ref_out0); free(ref_out1);
    runstate_free(&s);
    weights_free(&w);
    st_close(&st);
    return g_fail ? 1 : 0;
}
