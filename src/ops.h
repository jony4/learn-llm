// 五个算子
//
// 这一层是整个项目 bug 率最高的地方 —— 算力占比 99% 的 matmul 反而最不容易写错，
// 剩下四个只占 1% 的算力，却贡献了 90% 的 bug。所以每个都要单独对拍。
//
// 约定：
//   · 全部 fp32
//   · 矩阵一律 [out, in] 行主序（safetensors 原样），不转置
//   · 带 _inplace 后缀的会修改输入
#ifndef OPS_H
#define OPS_H

// ---------------------------------------------------------------------------
// 点积：a·b。matmul 的内核。
// ---------------------------------------------------------------------------
float dot_f32(const float *a, const float *b, int n);

// ---------------------------------------------------------------------------
// 矩阵乘向量：o = W @ x
//   W: [out_dim, in_dim] 行主序 —— 第 i 行是连续的 in_dim 个 float
//   x: [in_dim]
//   o: [out_dim]
//
// 第一版故意写成最朴素的循环，先保证正确。步骤 H 再换 BLAS 对比速度。
// ---------------------------------------------------------------------------
void matmul(float *o, const float *W, const float *x, int in_dim, int out_dim);

// ---------------------------------------------------------------------------
// RMSNorm:  o[i] = x[i] / sqrt(mean(x^2) + eps) * w[i]
//
// ⚠️ 本模型有两种长度：
//      n = hidden_size(1024)  —— input_layernorm / post_attention_layernorm / final_norm
//      n = head_dim(128)      —— q_norm / k_norm，要对每个头【分别】调用
// ---------------------------------------------------------------------------
void rmsnorm(float *o, const float *x, const float *w, int n, float eps);

// ---------------------------------------------------------------------------
// Softmax（原地）。
// ⚠️ 内部必须先减去最大值再取 exp，否则 fp32 下 e^89 就溢出成 inf 了。
// ---------------------------------------------------------------------------
void softmax_inplace(float *x, int n);

// ---------------------------------------------------------------------------
// SiLU:  silu(x) = x / (1 + e^-x)
// ---------------------------------------------------------------------------
void silu_inplace(float *x, int n);

// SwiGLU 门控：o[i] = silu(g[i]) * u[i]
// MLP 里 gate 分支和 up 分支合流的地方。
void swiglu(float *o, const float *g, const float *u, int n);

// ---------------------------------------------------------------------------
// RoPE
//
// 先用 rope_init 算好 head_dim/2 个频率（只需一次），
// 之后每个头调用 rope_apply。
//
// ⚠️ 本模型用 rotate_half（前后对半分），不是相邻交错配对：
//      out[i]      = x[i]*cos - x[i+half]*sin
//      out[i+half] = x[i+half]*cos + x[i]*sin
//    写成交错式的话，模型输出依然通顺，但内容与问题无关 —— 极难查。
// ---------------------------------------------------------------------------
void rope_init(float *inv_freq, int head_dim, float theta);
void rope_apply(float *v, const float *inv_freq, int head_dim, int pos);

#endif
