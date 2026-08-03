# 从零用 C 实现 Qwen3-0.6B 推理 —— 设计文档

目标模型：[Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
运行环境：Apple M4 / macOS / Apple Clang + Accelerate.framework

---

## 一、目标与非目标

### 要做到

- 不依赖任何深度学习框架，纯 C + Accelerate（BLAS）
- 完整链路：读 safetensors → BPE 分词 → 28 层前向 → 采样 → 输出文本
- 支持 KV Cache 的增量解码
- **数值上和 PyTorch 对齐**（贪心解码结果逐 token 一致）

### 不做（至少第一版）

- 训练、反向传播
- batch > 1（只做单请求）
- GPU / Metal（先 CPU 跑通，理解优先）
- 量化（跑通之后再做，作为独立阶段）
- Jinja 模板引擎（对话格式直接硬编码拼字符串）

### 性能预期

**第一版大概率比 PyTorch MPS 慢**（PyTorch 用 GPU，我们用 CPU）。
这是正常的。从零写的价值是理解，不是速度。
跑通后再谈优化，那时候的优化才是有的放矢的。

---

## 二、模型规格（已从源码 + 数值双重核实）

### 2.1 超参数（来自 config.json）

| 字段 | 值 | 含义 |
|---|---|---|
| `hidden_size` | 1024 | 残差流宽度 |
| `num_hidden_layers` | 28 | 层数 |
| `num_attention_heads` | 16 | Q 的头数 |
| `num_key_value_heads` | 8 | K/V 的头数（GQA 2:1） |
| `head_dim` | 128 | 每个头的维度 |
| `intermediate_size` | 3072 | MLP 中间层宽度 |
| `vocab_size` | 151936 | 词表大小 |
| `rope_theta` | 1000000 | RoPE 基频 |
| `rms_norm_eps` | 1e-6 | RMSNorm 的 epsilon |
| `max_position_embeddings` | 40960 | 最大上下文 |
| `tie_word_embeddings` | true | 但权重文件里两张表都存了 |

**⚠️ 第一个坑：`num_heads × head_dim = 16 × 128 = 2048 ≠ hidden_size = 1024`**

很多简化实现假设 `n_heads * head_dim == hidden_size`，这里不成立。
所以：
- `q_proj`: `[2048, 1024]` —— 从 1024 升到 2048
- `k_proj`/`v_proj`: `[1024, 1024]` —— 8 × 128 = 1024
- `o_proj`: `[1024, 2048]` —— 从 2048 降回 1024

设计时必须把 `q_dim = n_heads*head_dim` 和 `kv_dim = n_kv_heads*head_dim`
当成两个独立的量，不能想当然。

### 2.2 每层的 11 个张量

```
input_layernorm.weight           [1024]
self_attn.q_proj.weight          [2048, 1024]
self_attn.k_proj.weight          [1024, 1024]
self_attn.v_proj.weight          [1024, 1024]
self_attn.q_norm.weight          [128]        ← 注意是 head_dim 长度
self_attn.k_norm.weight          [128]
self_attn.o_proj.weight          [1024, 2048]
post_attention_layernorm.weight  [1024]
mlp.gate_proj.weight             [3072, 1024]
mlp.up_proj.weight               [3072, 1024]
mlp.down_proj.weight             [1024, 3072]
```

全部 `BF16`，无 bias（`attention_bias: false`）。

层外还有三个：
```
model.embed_tokens.weight        [151936, 1024]
model.norm.weight                [1024]
lm_head.weight                   [151936, 1024]
```

### 2.3 前向计算的精确公式

以下全部从 `transformers/models/qwen3/modeling_qwen3.py` 源码核实。

**RMSNorm**（注意：在 fp32 下计算，与输入精度无关）
```
rms  = sqrt( mean(x[i]^2) + eps )
y[i] = x[i] / rms * weight[i]
```

**单层 forward**
```
# --- Attention 块 ---
residual = x
h = rmsnorm(x, input_layernorm)

q = W_q @ h                    # [2048]
k = W_k @ h                    # [1024]
v = W_v @ h                    # [1024]

# ★ 关键顺序：先按头切分，对【每个头】单独做 RMSNorm，然后才 RoPE
for each head in q:  q_head = rmsnorm(q_head, q_norm)   # 长度 128
for each head in k:  k_head = rmsnorm(k_head, k_norm)

apply_rope(q, pos)             # 只对 q、k，不对 v
apply_rope(k, pos)

append k, v to KV cache at position pos

for each of 16 q heads:
    kvh = head / 2                                  # GQA: 每 2 个 q 头共用 1 个 kv 头
    for t in 0..pos:
        score[t] = dot(q_head, k_cache[t][kvh]) / sqrt(128)
    score = softmax(score)                          # fp32
    out_head = sum_t score[t] * v_cache[t][kvh]

x = residual + W_o @ out        # out 是 [2048]

# --- MLP 块 ---
residual = x
h = rmsnorm(x, post_attention_layernorm)
g = W_gate @ h                  # [3072]
u = W_up   @ h                  # [3072]
x = residual + W_down @ (silu(g) * u)
```

**SiLU**：`silu(x) = x / (1 + exp(-x))`

**最后**
```
x = rmsnorm(x, model.norm)
logits = lm_head @ x            # [151936]
```

### 2.4 RoPE 的精确定义（最容易写错的地方）

**频率**（已数值验证与 `Qwen3RotaryEmbedding.inv_freq` 完全一致）：
```
inv_freq[i] = 1 / theta^(2i / head_dim),   i = 0 .. 63     (共 head_dim/2 = 64 个)
angle[i] = pos * inv_freq[i]
```

**旋转方式：`rotate_half`，不是交错式！**

transformers 的实现是把向量**前后对半分**（GPT-NeoX 风格），
不是相邻两两配对（GPT-J 风格）。这两种写法结果完全不同，权重不通用。

```
设 d = 128, half = 64
x1 = x[0  .. 63]     前半
x2 = x[64 .. 127]    后半

out[i]      = x1[i] * cos(angle[i]) - x2[i] * sin(angle[i])       i = 0..63
out[i+64]   = x2[i] * cos(angle[i]) + x1[i] * sin(angle[i])
```

对应源码里的 `emb = cat(freqs, freqs)` + `q*cos + rotate_half(q)*sin`。
第 i 维和第 i+64 维共用同一个角度 `angle[i]`。

**⚠️ 如果写成相邻配对（i 和 i+1），模型会输出通顺但完全不相关的内容 ——
这是最难查的一类 bug，因为它不崩溃、不报错。**

### 2.5 特殊 token（来自 tokenizer_config.json / generation_config.json）

```
<|im_start|>   151644
<|im_end|>     151645     ← eos，生成到它就停
<|endoftext|>  151643     ← 也算 eos，pad 也用它
```

官方推荐采样参数（generation_config.json）：
`temperature=0.6, top_p=0.95, top_k=20`

### 2.6 对话格式（硬编码，不实现 Jinja）

```
<|im_start|>system\n{system}<|im_end|>\n
<|im_start|>user\n{user}<|im_end|>\n
<|im_start|>assistant\n
```

Qwen3 也支持 thinking：`add_generation_prompt` 后若要关闭思考，
追加 `<think>\n\n</think>\n\n`。第一版先做关闭思考的版本。

---

## 三、文件组织

```
infer-qwen3-06/
├── DESIGN.md              ← 本文档
├── Makefile
├── README.md
│
├── src/
│   ├── main.c             CLI 入口：解析参数、串起整个流程
│   │
│   ├── json.h/.c          极简 JSON 解析器（只够读 config.json 和 tokenizer.json）
│   ├── config.h/.c        Config 结构体 + 从 config.json 加载
│   │
│   ├── safetensors.h/.c   mmap 权重文件、解析头部、bf16→fp32 转换
│   ├── weights.h/.c       Weights 结构体 + 按名字把指针挂上去
│   │
│   ├── tokenizer.h/.c     BPE 编码/解码、字节级映射、特殊 token
│   │
│   ├── ops.h/.c           算子：rmsnorm / matmul / rope / softmax / silu
│   ├── model.h/.c         RunState + forward()
│   ├── sample.h/.c        argmax / temperature / top-p / top-k
│   └── chat.h/.c          对话格式拼装
│
├── tests/
│   ├── dump_ref.py        用 PyTorch 导出各层参考数值到 ref/
│   ├── test_ops.c         算子单测（对拍 ref/）
│   ├── test_tokenizer.c   分词对拍
│   └── test_layer.c       单层前向对拍
│
└── ref/                   PyTorch 导出的参考数值（.bin，二进制 fp32）
```

**为什么这样拆分**

- `ops.c` 独立出来是因为它最容易写错，也最容易单独测试
- `safetensors.c` 和 `weights.c` 分开：前者只管"文件里有什么张量"，
  后者管"这些张量对应模型的哪个部分"。职责清晰，也方便以后换模型
- `tests/` 里每个测试都能单独跑、单独定位问题

---

## 四、数据结构设计

### 4.1 Config —— 只读的超参数

```c
typedef struct {
    int   hidden_size;        // 1024
    int   n_layers;           // 28
    int   n_heads;            // 16
    int   n_kv_heads;         // 8
    int   head_dim;           // 128
    int   intermediate_size;  // 3072
    int   vocab_size;         // 151936
    int   max_seq_len;        // 实际分配的上下文长度（可小于 40960 省内存）
    float rope_theta;         // 1e6
    float rms_eps;            // 1e-6

    // 派生量，加载时算好，避免到处重复计算
    int   q_dim;              // n_heads * head_dim     = 2048
    int   kv_dim;             // n_kv_heads * head_dim  = 1024
    int   kv_mul;             // n_heads / n_kv_heads   = 2  (GQA 分组大小)
    float attn_scale;         // 1/sqrt(head_dim)
} Config;
```

`q_dim`/`kv_dim`/`kv_mul` 是特意提出来的派生量 —— 前面说的
"n_heads*head_dim != hidden_size" 那个坑，靠这几个字段避免。

### 4.2 Weights —— 模型权重（只读，加载后不变）

```c
typedef struct {
    float *input_layernorm;         // [hidden]
    float *q_proj;                  // [q_dim,  hidden]   行主序
    float *k_proj;                  // [kv_dim, hidden]
    float *v_proj;                  // [kv_dim, hidden]
    float *q_norm;                  // [head_dim]
    float *k_norm;                  // [head_dim]
    float *o_proj;                  // [hidden, q_dim]
    float *post_attention_layernorm;// [hidden]
    float *gate_proj;               // [inter, hidden]
    float *up_proj;                 // [inter, hidden]
    float *down_proj;               // [hidden, inter]
} LayerWeights;

typedef struct {
    float        *embed_tokens;     // [vocab, hidden]
    LayerWeights *layers;           // [n_layers]
    float        *final_norm;       // [hidden]
    float        *lm_head;          // [vocab, hidden]

    float  *storage;                // 一整块 fp32 大内存，上面所有指针都指向它内部
    size_t  storage_bytes;
} Weights;
```

**关键决策：所有权重放在一整块连续内存 `storage` 里，
各个字段只是指向其中的偏移。**

好处：
- 只 malloc 一次，释放也只 free 一次，不会内存泄漏
- 内存连续，对 CPU 缓存友好
- 想换成 mmap 或者做量化时，只需要改这一处

### 4.3 RunState —— 运行时缓冲区

```c
typedef struct {
    // 前向过程中的临时缓冲（每个 token 复用，不重新分配）
    float *x;        // [hidden]     残差流，贯穿始终的主干
    float *xb;       // [hidden]     归一化后的临时值
    float *xb2;      // [q_dim]      attention 输出
    float *q;        // [q_dim]
    float *k;        // [kv_dim]     当前 token 的 k（会写进 cache）
    float *v;        // [kv_dim]
    float *att;      // [n_heads * max_seq_len]  注意力分数
    float *hb;       // [intermediate]  MLP gate 分支
    float *hb2;      // [intermediate]  MLP up 分支
    float *logits;   // [vocab]

    // KV Cache —— 内存大头
    float *k_cache;  // [n_layers, max_seq_len, kv_dim]
    float *v_cache;  // [n_layers, max_seq_len, kv_dim]

    int pos;         // 当前已缓存到第几个 token
} RunState;
```

**KV Cache 的内存布局：`[layer][pos][kv_dim]`**

选这个顺序的理由：
- 追加新 token 时，写入的是 `k_cache[l][pos][0..kv_dim)` —— **一段连续内存**
- 计算注意力时按 t 遍历，每次读一整个 `kv_dim` 段，也是连续的
- 如果换成 `[layer][kv_head][pos][head_dim]`，追加时就要跳着写 8 个不连续的段

**内存占用预估**（`max_seq_len = 4096`）：
```
K cache: 28 层 × 4096 × 1024 × 4 字节 = 448 MB
V cache: 同上                        = 448 MB
合计                                  = 896 MB
```
换算成每 token：`28 × 1024 × 2 × 4 = 224 KB/token`

⚠️ 对比 Qwen3.5-2B 的 12 KB/token —— **这个"简单"模型贵了 18 倍！**
原因：28 层全是 full attention（vs 6 层）、fp32 存储（vs bf16）、
kv_heads 8 个（vs 2 个）。

这正好从反面印证了混合架构 + GQA + 低精度 KV 的价值。
`max_seq_len` 因此设成可配置项，默认给 2048 就够玩了。

---

## 五、关键设计决策

### 决策 1：加载时把 bf16 全部转成 fp32

**选择**：读权重时逐个转换，内存里只存 fp32。

**代价**：1.4 GB → 2.8 GB 内存。

**理由**：
- Accelerate 的 BLAS 只吃 fp32/fp64，用 bf16 就用不上高度优化的 `cblas_sgemv`
- C 没有原生 bf16 类型，到处手工转换既啰嗦又容易错
- 简单，先跑通再说

**转换方法**（bf16 就是 fp32 砍掉后 16 位尾数）：
```c
static inline float bf16_to_f32(uint16_t h) {
    union { uint32_t u; float f; } v;
    v.u = ((uint32_t)h) << 16;
    return v.f;
}
```

**后续可优化**：这正是"量化"那一步要回来改的地方 —— 改成 int8 后
内存降到 700 MB，decode 速度接近翻倍（因为瓶颈是带宽）。

### 决策 2：矩阵按"行主序，形状 [out, in]"存储

safetensors 里权重就是 `[out_features, in_features]` 行主序。
**直接用，不做任何转置。**

计算 `y = W @ x` 时：
```c
y[i] = dot(W + i*in, x, in)      // 第 i 行是连续的 in 个 float
```
每个输出对应一段连续内存 → 缓存友好，也能直接喂给 `cblas_sgemv`。

### 决策 3：先写朴素实现，再换 BLAS

第一版 `matmul` 就是最朴素的三重循环，**目的是先保证正确**。
跑通后再换成 `cblas_sgemv`，对比速度差异（预计 5~10 倍）。

这样你能亲眼看到"手写 C" 和 "工业级 BLAS"的差距有多大，
比直接用 BLAS 更有教育意义。

### 决策 4：Prefill 阶段也逐 token 处理

标准做法是把提示词的 N 个 token 打包成矩阵一次算完（GEMM）。
第一版**不这么做**，就一个个 token 顺序过，代码路径和 decode 完全一样。

代价：prefill 慢（矩阵退化成向量，浪费算力）。
收益：代码只有一条路径，调试简单，不用处理 causal mask。

跑通后可以把它作为一个独立的优化练习：改成批量 prefill，
亲身体会前面测出的"Prefill 521 tok/s vs Decode 18.9 tok/s"是怎么来的。

### 决策 5：分词器只实现必需的部分

完整 BPE 分词器很复杂。第一版只实现：
- 从 `vocab.json` 建 token→id 哈希表
- 从 `merges.txt` 建 pair→rank 哈希表
- 字节级映射表（第 1 步脚本里那个 `ä½ł` 的还原逻辑，反过来用）
- 贪心合并循环
- 特殊 token 直接查表匹配

**不实现**：正则预分词（pre-tokenizer）的完整规则。
先用简化版，用测试对拍，发现不一致再补。

### 决策 6：一切以 PyTorch 为准绳

每一步都用 `tests/dump_ref.py` 从 PyTorch 导出中间结果到 `ref/*.bin`，
C 端读进来逐元素对比。

**这不是可选项，是唯一现实的调试方法。**
没有对拍，一个转置写反你能查一整天。

---

## 六、分步实施计划

每一步都可独立运行、独立验证。

### 步骤 A：读懂权重文件

- 实现极简 JSON 解析器
- mmap 打开 `model.safetensors`，解析头部
- 打印所有 311 个张量的名字、形状、dtype、偏移

**验收**：输出和 `learn/inspect_weights.py` 完全一致。

### 步骤 B：加载权重到内存

- bf16 → fp32 转换
- 分配 `storage`，按名字把 `Weights` 各字段的指针挂上去

**验收**：随机抽查几个张量的前 10 个数，和 PyTorch 打印的一致。

### 步骤 C：算子层

实现并单测：`rmsnorm` / `matmul` / `rope` / `softmax` / `silu`

**验收**：每个算子喂固定输入，输出与 `ref/` 对拍，误差 < 1e-5。

### 步骤 D：单层前向

串起一层的完整计算。

**验收**：给定 `hidden_states` 输入，输出与 PyTorch 第 0 层输出对拍，
误差 < 1e-3（fp32 累加顺序不同会有微小差异，正常）。

### 步骤 E：完整前向 + 采样

28 层 + final norm + lm_head + argmax。

**验收**：给一句提示词，预测的第一个 token id 与 PyTorch 完全一致。

### 步骤 F：分词器

**验收**：编码「你好，世界！」得到的 id 序列与 Python tokenizer 完全一致；
解码能还原原文。

### 步骤 G：KV Cache + 生成循环

**验收**：贪心解码 50 个 token，与 PyTorch 逐 token 完全一致。
输出 tok/s。

### 步骤 H（可选）：优化

BLAS、批量 prefill、多线程、量化 —— 每一项都单独测速对比。

---

## 七、已知的坑（写之前先记住）

| # | 坑 | 后果 |
|---|---|---|
| 1 | `n_heads * head_dim ≠ hidden_size` | 数组越界或维度对不上 |
| 2 | RoPE 用 rotate_half 而非交错配对 | 输出通顺但内容完全不相关，极难查 |
| 3 | q_norm/k_norm 作用在 head_dim 上，且在 RoPE **之前** | 数值偏差 |
| 4 | RMSNorm 必须在 fp32 下算 | 长序列数值不稳 |
| 5 | softmax 要减最大值防溢出 | NaN |
| 6 | `tie_word_embeddings` 为 true 但文件里有两张表 | 参数量算重、内存浪费 |
| 7 | GQA 的 kv 头映射是 `kvh = h / kv_mul`，不是取模 | 注意力算到错误的头上 |
| 8 | eos 有两个（151645 和 151643） | 生成停不下来 |
| 9 | bf16 转 fp32 是左移 16 位，不是数值转换 | 权重全是垃圾值 |
| 10 | safetensors 头部长度是 **小端 u64** | 解析失败 |

---

## 八、参考

- `transformers/models/qwen3/modeling_qwen3.py` —— 唯一的真理来源
- Karpathy `llama2.c` —— 单文件 C 推理的经典范本（架构不同，思路可借鉴）
