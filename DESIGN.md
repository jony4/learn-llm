# 设计说明

Qwen3-0.6B 的推理规格与实现取舍。
所有公式均从 [transformers 的 `modeling_qwen3.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py)
源码核实，并在 `tests/` 里逐项对拍验证。

## 1. 模型规格

| 字段 | 值 | |
|---|---|---|
| `hidden_size` | 1024 | 残差流宽度 |
| `num_hidden_layers` | 28 | |
| `num_attention_heads` | 16 | q_dim = 16×128 = **2048** |
| `num_key_value_heads` | 8 | kv_dim = 8×128 = 1024，GQA 2:1 |
| `head_dim` | 128 | |
| `intermediate_size` | 3072 | |
| `vocab_size` | 151936 | |
| `rope_theta` | 1e6 | |
| `rms_norm_eps` | 1e-6 | |

每层 11 个张量，全 bf16，无 bias：

```
input_layernorm[1024]                    post_attention_layernorm[1024]
q_proj[2048,1024]  k_proj[1024,1024]     gate_proj[3072,1024]
v_proj[1024,1024]  o_proj[1024,2048]     up_proj[3072,1024]
q_norm[128]        k_norm[128]           down_proj[1024,3072]
```

层外：`embed_tokens[151936,1024]`、`norm[1024]`、`lm_head`（与 embed 内容相同，
已逐字节验证，只加载一份，省 622 MB）。

## 2. 前向计算

```
# Attention
residual = x
h = rmsnorm(x, input_layernorm)
q, k, v = W_q@h, W_k@h, W_v@h

for each q head:  rmsnorm(head, q_norm)      # 长度 128，非 2048
for each k head:  rmsnorm(head, k_norm)
rope(q, pos); rope(k, pos)                   # v 不做：内容与位置无关
append k, v → KV Cache[pos]

for h in 0..15:
    kvh = h / 2                              # GQA 映射
    score[t] = dot(q[h], K[t][kvh]) / sqrt(128)   for t in 0..pos
    softmax(score)
    out[h] = Σ score[t] · V[t][kvh]

x = residual + W_o @ out

# MLP
residual = x
h = rmsnorm(x, post_attention_layernorm)
x = residual + W_down @ (silu(W_gate@h) * W_up@h)
```

× 28 层，最后 `rmsnorm(x, norm)` → `lm_head @ x` → 151936 个 logits。

**RMSNorm**：`y[i] = x[i] / sqrt(mean(x²) + eps) * w[i]`，在 fp32 下计算。
**SiLU**：`x / (1 + e^-x)`。

**RoPE**（`rotate_half`，GPT-NeoX 风格）：

```
inv_freq[i] = 1 / theta^(2i/128),  i = 0..63
angle[i]    = pos * inv_freq[i]

out[i]    = x[i]    * cos(angle[i]) - x[i+64] * sin(angle[i])
out[i+64] = x[i+64] * cos(angle[i]) + x[i]    * sin(angle[i])
```

第 i 维与第 i+64 维配对——**不是**相邻的 (0,1)(2,3)。

## 3. 十个坑

写错以下任何一条，模型**都不会崩溃或报错**，只会输出通顺但内容错乱的文本。
这是本项目坚持逐层对拍的原因。

| # | 坑 | 症状 |
|---|---|---|
| 1 | `n_heads×head_dim(2048) ≠ hidden_size(1024)` | 越界或维度对不上 |
| 2 | RoPE 写成相邻配对而非对半分 | 输出通顺但与问题无关（余弦相似度仍有 0.89） |
| 3 | QK-Norm 长度用 2048 而非 128 | 数值偏差 |
| 4 | QK-Norm 放在 RoPE 之后 | 顺序错，数值错 |
| 5 | RMSNorm 用低精度累加 | 长序列数值不稳 |
| 6 | softmax 不减最大值 | fp32 下 `e^89` 溢出成 inf → NaN |
| 7 | GQA 映射写成 `h % n_kv` 而非 `h / kv_mul` | 16 个头里 14 个读错 KV |
| 8 | 信了 `tie_word_embeddings` 却没验证 | 若实际不同则输出错乱 |
| 9 | bf16→fp32 做数值转换而非左移 16 位 | 权重全是垃圾值 |
| 10 | safetensors 头长度按大端读 | 解析失败 |

坑 2、6、7 在 `tests/` 里有**反证用例**：故意用错误实现，断言其结果必须不同。

## 4. 分词器

三层流水线，与 HuggingFace `tokenizers` 对齐：

**预切分**（正则，摘自 `tokenizer.json`）：

```
(?i:'s|'t|'re|'ve|'m|'ll|'d)      英文缩写
| [^\r\n\p{L}\p{N}]?\p{L}+        可选前导符号 + 一串字母
| \p{N}                           单个数字（所以 "2024" 拆成 4 个 token）
| ?[^\s\p{L}\p{N}]+[\r\n]*        可选空格 + 一串标点
| \s*[\r\n]+  |  \s+(?!\S)  |  \s+
```

C 里没有支持 `\p{L}` 的正则库，因此手写扫描器 + Unicode 范围表
（覆盖拉丁/希腊/西里尔/CJK/假名/韩文等主流文字）。

**字节级编码**：每个字节映射到一个可打印码点（空格 0x20 → `Ġ`），
于是任何字节序列都可表示，不存在未知字符。

**BPE**：反复合并 rank 最小的相邻对。

⚠️ **特殊 token 必须先在全文切分，再对中间文本做预切分**。
反过来的话 `helpful.<|im_end|>` 里的 `.<|` 会被当作一段标点整个吞掉。

## 5. 实现取舍

**权重加载时 bf16 → fp32**，占 2.2 GB。
bf16 是 fp32 砍掉低 16 位尾数，转换即左移 16 位（精确无损）。
选 fp32 是因为 Accelerate 的 BLAS 只吃 fp32，且 C 无原生 bf16 类型。

**所有权重放在一整块连续内存**，各字段只是内部偏移。
只 malloc/free 一次，不可能泄漏；加载后断言用量与预算完全吻合——
任何张量形状理解错误在此立即暴露，而不是几百行后算出 NaN。

**矩阵按 safetensors 原样 `[out, in]` 行主序存储，不转置**。
`y[i] = dot(W + i*in, x, in)`，每个输出对应一段连续内存，
既缓存友好，又能直接喂给 `cblas_sgemv`。

**KV Cache 布局 `[layer][pos][kv_dim]`**，追加新 token 时写入的是连续内存。
换成 `[layer][kv_head][pos][head_dim]` 则要跳着写 8 段。

**逐 token 处理，不做批量 prefill**。代价是 prefill 慢（矩阵退化成向量），
收益是代码只有一条路径，且**因果掩码退化成循环边界**（`for t in 0..pos`），
一行 mask 都不用写。

**KV Cache 是内存大头**：28 层 × fp32 × 8 个 kv 头 = **224 KB/token**。
`-c 2048` 时占 448 MB，是其余所有运行时缓冲的 500 倍。
（对比：Qwen3.5-2B 用混合线性注意力 + 激进 GQA + bf16，只要 12 KB/token。）

## 6. 数值一致性

与 PyTorch 的差异应在 **1e-6 量级**，来源是浮点加法不满足结合律——
`dot_f32` 用 4 路累加器（降低误差且解开循环依赖），
累加顺序必然与 PyTorch 的 SIMD 实现不同。

唯一要求**逐位相等**的是 bf16→fp32：它是补零而非换算，
不存在"误差范围"，751,632,384 个数已全量验证。

最终判据是 **argmax 相同**：完整前向预测出的 token id 与 PyTorch 完全一致。
