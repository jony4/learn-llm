# learn-llm — 用纯 C 从零实现 Qwen3-0.6B 推理

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Language: C11](https://img.shields.io/badge/Language-C11-blue.svg)](#)
[![Platform: macOS / Linux](https://img.shields.io/badge/Platform-macOS%20%7C%20Linux-lightgrey.svg)](#)

不依赖 PyTorch，不依赖任何深度学习框架，**约 3000 行 C** 实现完整的大模型推理链路，
并提供 **OpenAI 兼容的 HTTP 服务**。在 Apple M4 上跑到 **~24 tok/s**，比同机 PyTorch + MPS(GPU) 还快一点。

这是一个**学习性质**的项目：目标是彻底搞懂一次 LLM 推理里到底发生了什么，
所以代码优先追求可读和可验证，而不是极致性能。
每一步都以 PyTorch 为标准答案做数值对拍——**预测出的 token id 与 PyTorch 完全一致**。

```
文本 → BPE 分词 → 词向量 → 28 层 Transformer → lm_head → 采样 → 文本
       全部手写，包括分词器、注意力、KV Cache、RoPE、采样、HTTP 服务
```

## 目录

- [快速开始](#快速开始)
- [接入 Cherry Studio / 任意 OpenAI 客户端](#接入-cherry-studio--任意-openai-客户端)
- [性能](#性能)
- [它是怎么工作的](#它是怎么工作的)
- [验证方法](#验证方法)
- [项目结构](#项目结构)
- [已知限制](#已知限制)

## 快速开始

### 1. 准备模型

```bash
pip install huggingface_hub
hf download Qwen/Qwen3-0.6B --local-dir ../models/Qwen3-0.6B
```

约 1.4 GB。**默认路径是仓库同级的 `../models/Qwen3-0.6B`**，
放别处的话用 `-m <目录>` 指定；Python 测试脚本读环境变量 `QWEN3_MODEL`。

### 2. 编译

```bash
make
```

macOS 默认使用 Accelerate（Apple 的 BLAS）。Linux 或想看朴素实现：

```bash
make BACKEND=gcd        # 多线程（仅 macOS，用 GCD）
make BACKEND=naive      # 朴素三重循环，可移植，慢 6 倍
```

无外部依赖，只需要 C 编译器。

### 3. 跑起来

```bash
./qwen3 info                             # 打印模型结构并自检
./qwen3 gen "用一句话解释什么是KV Cache"    # 单轮生成
./qwen3 chat                             # 交互式多轮对话
./qwen3 serve                            # HTTP 服务，默认 127.0.0.1:8080
```

## 接入 Cherry Studio / 任意 OpenAI 客户端

启动服务后，任何兼容 OpenAI 的客户端都能直接连。

**Cherry Studio / ChatBox / LobeChat 等**：添加一个 OpenAI 类型的提供商，

| 字段 | 值 |
|---|---|
| API 地址 | `http://127.0.0.1:8080`（填 `.../v1` 也行） |
| API 密钥 | 任意非空值，如 `sk-local` |
| 模型 ID | `qwen3-0.6b` |

**官方 Python 客户端**：

```python
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = c.chat.completions.create(
    model="qwen3-0.6b",
    messages=[{"role": "user", "content": "你好"}])
print(r.choices[0].message.content)
```

**curl**：

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-0.6b","messages":[{"role":"user","content":"你好"}],"stream":true}'
```

### API

| 端点 | 说明 |
|---|---|
| `POST /v1/chat/completions` | 对话补全，支持 `stream=true` 的 SSE 流式 |
| `GET /v1/models` | 模型列表 |
| `GET /health` | 健康检查 |

支持 `messages` `temperature` `top_p` `top_k` `max_tokens` `stream` `seed`，
返回 `usage` 统计与 `finish_reason`，带 CORS 头。

### 命令行选项

```
-m <目录>      模型目录（默认 ../models/Qwen3-0.6B）
-n <数量>      最多生成多少 token（默认 256）
-t <温度>      采样温度，0 = 贪心（默认 0.7）
-p <top_p>     核采样阈值（默认 0.8）
-k <top_k>     只保留前 k 个候选（默认 20）
-c <长度>      上下文长度 / KV Cache 大小（默认 2048）
-s <种子>      随机种子
--think        开启思考模式
--host/--port  服务监听地址与端口
-q             安静模式
```

## 性能

Apple M4 / 16 GB，Qwen3-0.6B，fp32：

| matmul 后端 | Prefill | Decode |
|---|---|---|
| `naive` 朴素三重循环 | 7 tok/s | 4.1 tok/s |
| `gcd` GCD 多线程 | 16 tok/s | 14.6 tok/s |
| `accelerate` Apple BLAS（默认） | 17~25 tok/s | **16~24 tok/s** |
| *参照：PyTorch + MPS (GPU)* | *521 tok/s* | *~20 tok/s* |

两个值得注意的现象：

- **纯 CPU 的 C 实现在 decode 上打平甚至略胜 GPU。**
  因为 decode 每生成一个 token 都要把全部 2.2 GB 权重读一遍，
  瓶颈是**内存带宽**而非算力，GPU 的算力优势用不上。
- **Prefill 差 20 倍。** 因为本实现逐 token 处理，矩阵退化成向量；
  PyTorch 把整个提示词打包成大矩阵，GPU 吃得饱。

内存占用：权重 2.2 GB（fp32）+ KV Cache（`-c 2048` 时 448 MB）。

## 它是怎么工作的

完整设计说明见 [DESIGN.md](DESIGN.md)，包括从 transformers 源码核实过的精确公式。

一层的计算：

```
x → rmsnorm → q/k/v 投影 → 每个头单独 QK-Norm → RoPE
  → 注意力（GQA 2:1 映射 + 因果掩码 + KV Cache）→ o_proj → 残差
  → rmsnorm → gate/up 投影 → SwiGLU 门控 → down_proj → 残差
```

× 28 层，最后 rmsnorm + lm_head 得到 151936 个分数，采样出下一个 token。

### 几个容易写错的点

这个模型有一些不符合"教科书 Transformer"直觉的地方，都在 [DESIGN.md](DESIGN.md) 里列了：

| 坑 | 说明 |
|---|---|
| `n_heads × head_dim ≠ hidden_size` | 16×128=2048 但 hidden=1024，q_proj 是升维 |
| RoPE 用 `rotate_half` | 前后对半分 `(i, i+64)`，不是相邻配对 `(0,1)` |
| QK-Norm 在 RoPE **之前** | 且作用在 head_dim(128) 上，要对每个头分别做 |
| GQA 映射是**整除** | `kvh = h / kv_mul`，不是取模 |
| softmax 必须减最大值 | fp32 下 `e^89` 就溢出成 inf |
| bf16→fp32 是**左移 16 位** | 不是数值转换 |

写错这些当中的任何一个，模型**都不会崩溃或报错**——只会输出通顺但内容错乱的文本。
这也是为什么下面的对拍测试是必需的。

## 验证方法

```bash
make ref     # 用 PyTorch 导出参考数值（需要 pip install torch transformers）
make test    # 跑四组对拍测试
```

| 测试 | 内容 | 标准 |
|---|---|---|
| `test_ops` | 五个算子 | 与 PyTorch 误差 ≤ 3e-6 |
| `test_layer` | 单层前向（KV Cache / 因果掩码 / GQA） | 2 层 × 10 token，误差 ≤ 1.1e-5 |
| `test_forward` | 完整 28 层 + lm_head | **预测的 token id 与 PyTorch 完全相同** |
| `test_tokenizer` | 字节级 BPE | 76 条用例编码/解码全部一致 |

测试里还包含**反证**——故意用错误的实现（交错式 RoPE、取模的 GQA 映射、
不减最大值的 softmax），断言它们必须产生不同的结果。
只验证"我写的是对的"不够，还要确认测试本身有区分能力。

`tests/demo_ops.py` 是一个讲解用的脚本，用真实权重演示五个算子的行为
（包括模型内部真实的指代消解注意力分布）。

## 项目结构

```
src/
  json.h/.c          极简 JSON 解析器（arena 分配 + 转义还原）
  config.h/.c        超参数加载与派生量计算
  safetensors.h/.c   mmap 权重文件、解析张量目录
  weights.h/.c       bf16 → fp32 加载到单块连续内存
  ops.h/.c           rmsnorm / matmul / rope / softmax / silu
  model.h/.c         RunState + 单层前向 + 完整前向
  tokenizer.h/.c     字节级 BPE（预切分 + 字节映射 + 合并）
  sample.h/.c        贪心 / temperature / top-k / top-p
  chat.h/.c          对话模板 + 生成循环
  server.h/.c        OpenAI 兼容 HTTP 服务
  main.c             CLI

tests/
  dump_ref.py        从 PyTorch 导出参考数值
  demo_ops.py        五个算子的真实数据演示（讲解用）
  test_*.c           四组对拍测试
```

全程 `-Wall -Wextra -Wshadow -Wconversion` 零警告编译。

## 已知限制

- **单请求串行**：一次只处理一个请求。真实推理引擎靠 continuous batching 解决，
  需要多份 KV Cache 和动态调度，是另一个量级的工程。
- **权重按 fp32 存**：2.2 GB。量化到 int8 能降到 ~600 MB，
  且因为 decode 是带宽瓶颈，速度还会明显提升。
- **Prefill 逐 token**：没做批量矩阵乘法，所以 prefill 没比 decode 快多少。
- **未实现 NFC 归一化**：分词器跳过了这一步，对中英文和代码无影响。
- **不支持工具调用、多模态、批量推理**。
- 模型只有 0.6B，专业细节容易出错、多轮指代有时会乱——这是模型能力边界，
  不是推理实现的问题（输出与官方 PyTorch 逐 token 一致）。

## 后续方向

1. **int8 量化** —— 内存降到 1/4，decode 速度大概率再翻倍
2. **批量 prefill** —— 把 prefill 从 25 tok/s 拉到几百
3. **挑战混合架构** —— 如 Qwen3.5 的 Gated DeltaNet 线性注意力

## 致谢

- [Qwen3](https://github.com/QwenLM/Qwen3) — 模型
- [llama2.c](https://github.com/karpathy/llama2.c) — 单文件 C 推理的思路启发
- HuggingFace `transformers` — 唯一的真理来源与对拍标准

## 许可

[MIT](LICENSE)
