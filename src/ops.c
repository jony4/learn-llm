#include "ops.h"

#include <math.h>
#include <stddef.h>

#if defined(USE_ACCELERATE)
#include <Accelerate/Accelerate.h>
#elif defined(USE_GCD)
#include <dispatch/dispatch.h>
#endif

// ============================================================================
// dot / matmul
// ============================================================================

float dot_f32(const float *a, const float *b, int n) {
    // 用 4 个独立的累加器，而不是 1 个。
    // 原因：浮点加法不满足结合律，串行累加时后面的小数会被前面的大数"吃掉"，
    // 拆成 4 路能显著降低累加误差；同时也解开了循环依赖，让 CPU 能并行执行。
    // 代价：和 PyTorch 的累加顺序不同，结果会有 ~1e-6 的差异（这是正常的）。
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int i = 0;
    for (; i + 3 < n; i += 4) {
        s0 += a[i]     * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

void matmul(float *o, const float *W, const float *x, int in_dim, int out_dim) {
#if defined(USE_ACCELERATE)
    // Apple Accelerate 的 BLAS：手写汇编 + NEON SIMD + 多线程调度。
    // W 是 [out_dim, in_dim] 行主序，正好是 CblasRowMajor + NoTrans 的形状，
    // 不需要任何转置。
    cblas_sgemv(CblasRowMajor, CblasNoTrans, out_dim, in_dim,
                1.0f, W, in_dim, x, 1, 0.0f, o, 1);
#elif defined(USE_GCD)
    // 用 GCD 把行分块并行。每块独立，无需加锁 —— 输出位置互不重叠。
    const int CHUNK = 64;
    size_t nblk = (size_t)((out_dim + CHUNK - 1) / CHUNK);
    dispatch_apply(nblk, DISPATCH_APPLY_AUTO, ^(size_t b) {
        int lo = (int)b * CHUNK;
        int hi = lo + CHUNK < out_dim ? lo + CHUNK : out_dim;
        for (int i = lo; i < hi; i++)
            o[i] = dot_f32(W + (size_t)i * in_dim, x, in_dim);
    });
#else
    // W 是 [out_dim, in_dim] 行主序：第 i 行起点是 W + i*in_dim，长度 in_dim 且连续。
    // 所以每个输出就是一次点积，内存访问完全顺序 —— 对缓存和预取都友好。
    for (int i = 0; i < out_dim; i++)
        o[i] = dot_f32(W + (size_t)i * in_dim, x, in_dim);
#endif
}

// ============================================================================
// RMSNorm
// ============================================================================

void rmsnorm(float *o, const float *x, const float *w, int n, float eps) {
    // 第一步：平方和。这里用 double 累加。
    // n 最大 1024，fp32 累加其实也够，但 double 几乎不要钱，
    // 而归一化的分母算歪了会污染整层输出，不值得省。
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];

    // 第二步：1/sqrt(均方 + eps)
    float scale = (float)(1.0 / sqrt(ss / (double)n + (double)eps));

    // 第三步：缩放 + 乘上学出来的权重
    for (int i = 0; i < n; i++) o[i] = x[i] * scale * w[i];
}

// ============================================================================
// Softmax
// ============================================================================

void softmax_inplace(float *x, int n) {
    if (n <= 0) return;

    // ★ 先找最大值。不减最大值的话，fp32 在 e^89 左右就溢出成 inf，
    //   之后 inf/inf = nan，整个输出全废。
    //   减去常数 c 后：e^(xi-c) / Σe^(xj-c) —— 分子分母同乘 e^c，数学上完全等价。
    float mx = x[0];
    for (int i = 1; i < n; i++) if (x[i] > mx) mx = x[i];

    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        x[i] = expf(x[i] - mx);
        sum += x[i];
    }

    float inv = 1.0f / sum;
    for (int i = 0; i < n; i++) x[i] *= inv;
}

// ============================================================================
// SiLU / SwiGLU
// ============================================================================

static inline float silu1(float v) {
    return v / (1.0f + expf(-v));
}

void silu_inplace(float *x, int n) {
    for (int i = 0; i < n; i++) x[i] = silu1(x[i]);
}

void swiglu(float *o, const float *g, const float *u, int n) {
    for (int i = 0; i < n; i++) o[i] = silu1(g[i]) * u[i];
}

// ============================================================================
// RoPE
// ============================================================================

void rope_init(float *inv_freq, int head_dim, float theta) {
    // inv_freq[i] = 1 / theta^(2i / head_dim),  i = 0 .. head_dim/2-1
    // 这是 64 个"指针"各自的转速：i=0 最快（每个位置转 1 弧度），
    // i=63 最慢（走一千个 token 才转 0.001 圈）。
    int half = head_dim / 2;
    for (int i = 0; i < half; i++)
        inv_freq[i] = 1.0f / powf(theta, (float)(2 * i) / (float)head_dim);
}

void rope_apply(float *v, const float *inv_freq, int head_dim, int pos) {
    // rotate_half：把 128 维看成【前 64 / 后 64】两半，
    // 第 i 维和第 i+64 维组成一个二维点，一起旋转 angle[i] 弧度。
    //
    // ⚠️ 不是 (0,1)(2,3) 相邻配对！那是 GPT-J 风格，权重不通用。
    int half = head_dim / 2;
    for (int i = 0; i < half; i++) {
        float ang = (float)pos * inv_freq[i];
        float c = cosf(ang), s = sinf(ang);
        float x1 = v[i], x2 = v[i + half];
        v[i]        = x1 * c - x2 * s;
        v[i + half] = x2 * c + x1 * s;
    }
}
