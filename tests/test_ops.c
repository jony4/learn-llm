// 步骤 C 的验收测试：五个算子逐个与 PyTorch 对拍
//
// 参考数值由 tests/dump_ref.py ops 生成到 ref/*.bin（裸 fp32）。
//
// 注意 matmul 那一项【不导出权重】—— C 端用自己从 safetensors 加载的那一份，
// 所以这个测试同时也在验证 weights.c 加载是否正确。
//
// 用法:  ./test_ops <模型目录>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/config.h"
#include "../src/ops.h"
#include "../src/safetensors.h"
#include "../src/weights.h"

static int g_fail = 0;

// 读裸 fp32 文件，校验元素个数
static float *load_ref(const char *name, int n) {
    char path[512];
    snprintf(path, sizeof(path), "ref/%s.bin", name);
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "打不开 %s —— 先跑 `python tests/dump_ref.py ops`\n", path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (bytes != (long)n * 4) {
        fprintf(stderr, "%s 大小不对: %ld 字节, 期望 %d 个 float\n", path, bytes, n);
        exit(1);
    }
    float *buf = malloc((size_t)n * sizeof(float));
    if (fread(buf, 4, (size_t)n, f) != (size_t)n) { fprintf(stderr, "读取失败\n"); exit(1); }
    fclose(f);
    return buf;
}

// 比较并打印。tol 是【相对误差】阈值：
//   rel = max|a-b| / max|ref|
// 用相对误差是因为不同算子的数值量级差很多（softmax 输出 0~1，matmul 输出 ±5）。
static void check(const char *label, const float *got, const float *ref, int n, float tol) {
    float max_abs = 0, ref_absmax = 0;
    int worst = 0;
    for (int i = 0; i < n; i++) {
        float d = fabsf(got[i] - ref[i]);
        if (d > max_abs) { max_abs = d; worst = i; }
        float r = fabsf(ref[i]);
        if (r > ref_absmax) ref_absmax = r;
    }
    float denom = ref_absmax > 1e-6f ? ref_absmax : 1.0f;
    float rel = max_abs / denom;
    int ok = (rel <= tol) && !isnan(rel);

    printf("  %s %-26s n=%-6d 最大绝对误差 %.3e  相对 %.3e  (阈值 %.0e)\n",
           ok ? "✓" : "✗", label, n, (double)max_abs, (double)rel, (double)tol);
    if (!ok) {
        printf("      最差位置 %d: C 端 %.9g, PyTorch %.9g\n",
               worst, (double)got[worst], (double)ref[worst]);
        for (int i = 0; i < 4 && i < n; i++)
            printf("      [%d] C=%+.6f  ref=%+.6f\n", i, (double)got[i], (double)ref[i]);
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

    const int H = cfg.hidden_size, D = cfg.head_dim, Q = cfg.q_dim;
    const int I = cfg.intermediate_size;
    const LayerWeights *L0 = &w.layers[0];

    printf("========================================================================\n");
    printf("步骤 C  算子对拍（标准答案 = PyTorch）\n");
    printf("========================================================================\n\n");

    float *out = malloc((size_t)(Q > I ? Q : I) * sizeof(float));
    float *tmp = malloc((size_t)(Q > I ? Q : I) * sizeof(float));

    // ---- 1. rmsnorm (1024 维) ----
    // 链条第 2 环：输入是真实词向量
    float *x = load_ref("ops_x", H);
    float *ref_rms = load_ref("ops_rmsnorm_out", H);
    rmsnorm(out, x, L0->input_layernorm, H, cfg.rms_eps);
    check("rmsnorm (hidden=1024)", out, ref_rms, H, 1e-5f);

    // ---- 2. matmul ----
    // 链条第 3 环：输入用【PyTorch 的】rmsnorm 结果，
    // 这样即使上一环有微小误差也不会累积进来，能独立判断 matmul 本身对不对。
    float *ref_mm = load_ref("ops_matmul_out", Q);
    matmul(out, L0->q_proj, ref_rms, H, Q);
    check("matmul q_proj[2048,1024]", out, ref_mm, Q, 1e-5f);

    // ---- 3. rmsnorm (128 维，单个头) ----
    // ⚠️ 这里最容易写错：q_norm 作用在 head_dim 上，要对 16 个头分别做，
    //    而不是对 2048 个数一起做。
    float *ref_qn_in  = load_ref("ops_qnorm_in", D);
    float *ref_qn_out = load_ref("ops_qnorm_out", D);
    rmsnorm(out, ref_qn_in, L0->q_norm, D, cfg.rms_eps);
    check("rmsnorm (head_dim=128)", out, ref_qn_out, D, 1e-5f);

    // 顺带验证：q_norm 的输入确实就是 matmul 输出的前 128 个数
    float head0_diff = 0;
    for (int i = 0; i < D; i++) {
        float d = fabsf(ref_mm[i] - ref_qn_in[i]);
        if (d > head0_diff) head0_diff = d;
    }
    printf("  %s %-26s 第 0 号头 = matmul 输出的 [0:128]，差异 %.3e\n",
           head0_diff < 1e-6f ? "✓" : "✗", "切头方式", (double)head0_diff);
    if (head0_diff >= 1e-6f) g_fail++;

    // ---- 4. rope ----
    // ⚠️ 全项目最容易写错的地方：rotate_half（对半分）而非交错配对
    float *inv_freq = malloc((size_t)(D / 2) * sizeof(float));
    rope_init(inv_freq, D, cfg.rope_theta);

    float *ref_rope = load_ref("ops_rope_out_pos5", D);
    memcpy(tmp, ref_qn_out, (size_t)D * sizeof(float));   // rope 是原地操作
    rope_apply(tmp, inv_freq, D, 5);
    check("rope (pos=5)", tmp, ref_rope, D, 1e-5f);

    // 反证：故意用错误的交错配对，确认它【确实不一样】。
    // 这一项如果"通过"了，反而说明测试没有区分能力。
    {
        float *wrong = malloc((size_t)D * sizeof(float));
        memcpy(wrong, ref_qn_out, (size_t)D * sizeof(float));
        for (int i = 0; i < D / 2; i++) {
            float ang = 5.0f * inv_freq[i];
            float c = cosf(ang), s = sinf(ang);
            float a = wrong[2 * i], b = wrong[2 * i + 1];
            wrong[2 * i]     = a * c - b * s;
            wrong[2 * i + 1] = b * c + a * s;
        }
        float mx = 0;
        for (int i = 0; i < D; i++) {
            float d = fabsf(wrong[i] - ref_rope[i]);
            if (d > mx) mx = d;
        }
        printf("  %s %-26s 交错式配对与正确结果最大差异 %.4f（应当明显不为 0）\n",
               mx > 0.1f ? "✓" : "✗", "反证: 交错式是错的", (double)mx);
        if (mx <= 0.1f) g_fail++;
        free(wrong);
    }

    // 相对距离不变性：RoPE 的核心数学性质，自证不需要参考值
    {
        float *a1 = malloc((size_t)D * sizeof(float));
        float *b1 = malloc((size_t)D * sizeof(float));
        float base = 0, mx = 0;
        for (int t = 0; t < 5; t++) {
            int pa = (int[]){0, 3, 10, 100, 1000}[t];
            memcpy(a1, ref_qn_out, (size_t)D * sizeof(float));
            memcpy(b1, ref_qn_in,  (size_t)D * sizeof(float));
            rope_apply(a1, inv_freq, D, pa);
            rope_apply(b1, inv_freq, D, pa + 2);
            float d = dot_f32(a1, b1, D);
            if (t == 0) base = d;
            else if (fabsf(d - base) > mx) mx = fabsf(d - base);
        }
        printf("  %s %-26s 距离恒为 2 时点积波动 %.3e（点积本身 %.4f）\n",
               mx / fabsf(base) < 1e-4f ? "✓" : "✗", "rope 相对距离不变性",
               (double)mx, (double)base);
        if (mx / fabsf(base) >= 1e-4f) g_fail++;
        free(a1); free(b1);
    }

    // ---- 5. softmax ----
    float *sm_in  = load_ref("ops_softmax_in", 10);
    float *sm_ref = load_ref("ops_softmax_out", 10);
    memcpy(tmp, sm_in, 10 * sizeof(float));
    softmax_inplace(tmp, 10);
    check("softmax", tmp, sm_ref, 10, 1e-6f);

    // 溢出防护：不减最大值的话 fp32 在这里必崩
    {
        float big[3] = { 102.0f, 101.0f, 100.0f };
        softmax_inplace(big, 3);
        int ok = !isnan(big[0]) && fabsf(big[0] + big[1] + big[2] - 1.0f) < 1e-5f;
        printf("  %s %-26s softmax([102,101,100]) = [%.4f %.4f %.4f]，和 = %.6f\n",
               ok ? "✓" : "✗", "softmax 溢出防护",
               (double)big[0], (double)big[1], (double)big[2],
               (double)(big[0] + big[1] + big[2]));
        if (!ok) g_fail++;
    }

    // ---- 6. silu / swiglu ----
    float *g_in    = load_ref("ops_silu_in", I);
    float *u_in    = load_ref("ops_up_in", I);
    float *ref_si  = load_ref("ops_silu_out", I);
    float *ref_sw  = load_ref("ops_swiglu_out", I);

    memcpy(tmp, g_in, (size_t)I * sizeof(float));
    silu_inplace(tmp, I);
    check("silu", tmp, ref_si, I, 1e-6f);

    swiglu(out, g_in, u_in, I);
    check("swiglu (silu(g)*u)", out, ref_sw, I, 1e-6f);

    // ---- 7. 端到端链条 ----
    // 全部用 C 自己的输出串起来，不借助任何 PyTorch 中间值。
    // 这一项验证的是【误差会不会累积失控】。
    printf("\n  端到端：x → rmsnorm → matmul → 切头 → q_norm → rope，全程用 C 自己的输出\n");
    {
        float *chain = malloc((size_t)Q * sizeof(float));
        rmsnorm(tmp, x, L0->input_layernorm, H, cfg.rms_eps);
        matmul(chain, L0->q_proj, tmp, H, Q);
        rmsnorm(tmp, chain, L0->q_norm, D, cfg.rms_eps);     // 只取第 0 号头
        rope_apply(tmp, inv_freq, D, 5);
        check("端到端链条", tmp, ref_rope, D, 1e-4f);
        free(chain);
    }

    printf("\n========================================================================\n");
    if (g_fail == 0) printf("步骤 C 通过：五个算子全部与 PyTorch 一致。\n");
    else             printf("步骤 C 失败：%d 项不通过。\n", g_fail);
    printf("========================================================================\n");

    free(out); free(tmp); free(inv_freq);
    weights_free(&w);
    st_close(&st);
    return g_fail ? 1 : 0;
}
