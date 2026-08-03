#!/usr/bin/env python3
"""五个算子的实物演示 —— 全部用 Qwen3-0.6B 的真实权重和真实数据

不是玩具例子，每个数字都是模型里真实流动的值。
看完这个再去写 C 版本，心里就有底了。

运行:  python tests/demo_ops.py
"""
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = os.environ.get(
    "QWEN3_MODEL",
    os.path.join(os.path.dirname(__file__), "..", "..", "models", "Qwen3-0.6B"))
np.set_printoptions(precision=4, suppress=True, linewidth=150)


def title(n, s):
    print(f"\n{'=' * 76}\n【{n}】{s}\n{'=' * 76}")


print("加载模型（fp32，CPU）...")
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.float32, attn_implementation="eager"
).eval()
cfg = model.config
H, D = cfg.hidden_size, cfg.head_dim
NH, NKV = cfg.num_attention_heads, cfg.num_key_value_heads
THETA = cfg.rope_parameters["rope_theta"]
print(f"hidden={H} head_dim={D} heads={NH} kv_heads={NKV} theta={THETA:.0f}")

SENT = "小明把书给了小红，她很开心"
ids = tok(SENT, return_tensors="pt").input_ids
toks = [tok.decode([i]) for i in ids[0].tolist()]
print(f"\n句子: {SENT}")
print(f"切成 {len(toks)} 个 token: {toks}")

L0 = model.model.layers[0]

# 真实的词向量（embedding 查表结果）
with torch.no_grad():
    emb = model.model.embed_tokens(ids)[0].numpy()      # [T, 1024]
T = emb.shape[0]


# ============================================================================
# 1. MATMUL
# ============================================================================
title(1, "matmul —— 唯一真正在计算的算子")

x = emb[0]                                              # 第一个 token 的向量
W = L0.self_attn.q_proj.weight.detach().numpy()         # [2048, 1024]

print(f"输入 x     : {x.shape}  第一个 token 「{toks[0]}」的词向量")
print(f"权重 W     : {W.shape}  q_proj")
print(f"输出 y = Wx: ({W.shape[0]},)\n")

y = W @ x
print("手工验证第 0 个输出（点积的定义）:")
manual = sum(W[0, i] * x[i] for i in range(H))
print(f"  y[0] = W[0,0]*x[0] + W[0,1]*x[1] + ... + W[0,{H-1}]*x[{H-1}]")
print(f"       = {W[0,0]:+.6f}*{x[0]:+.6f} + {W[0,1]:+.6f}*{x[1]:+.6f} + ...")
print(f"  手工累加  = {manual:+.6f}")
print(f"  numpy @   = {y[0]:+.6f}")
print(f"  一致: {abs(manual - y[0]) < 1e-3}")

print(f"\n输出前 8 个: {y[:8]}")
print(f"""
计算量: 每个输出要 {H} 次乘法 + {H} 次加法，共 {W.shape[0]} 个输出
      = {W.shape[0] * H * 2 / 1e6:.1f} MFLOP   ——【仅仅这一个 matmul】

整个模型每生成一个字要跑 197 个这样的 matmul，
总计约 {2 * 596_050_000 / 1e9:.2f} GFLOP。这就是 99% 的计算量所在。
""")


# ============================================================================
# 2. RMSNORM
# ============================================================================
title(2, "rmsnorm —— 把数值拉回合理范围")

w_norm = L0.input_layernorm.weight.detach().numpy()
eps = cfg.rms_norm_eps

rms = np.sqrt(np.mean(x**2) + eps)
x_normed = x / rms
x_out = x_normed * w_norm

print(f"输入 x      前6: {x[:6]}")
print(f"            范围 [{x.min():+.4f}, {x.max():+.4f}]  均方根 = {np.sqrt(np.mean(x**2)):.6f}")
print(f"\n第一步 除以均方根 (rms={rms:.6f}):")
print(f"            前6: {x_normed[:6]}")
print(f"            范围 [{x_normed.min():+.4f}, {x_normed.max():+.4f}]  "
      f"均方根 = {np.sqrt(np.mean(x_normed**2)):.6f}  ← 变成 1 了")
print(f"\n第二步 乘学出来的权重:")
print(f"  weight    前6: {w_norm[:6]}")
print(f"            范围 [{w_norm.min():+.4f}, {w_norm.max():+.4f}]  "
      f"← 差 {w_norm.max()/abs(w_norm[np.argmin(abs(w_norm))]):.0f} 倍，模型在挑维度")
print(f"  输出      前6: {x_out[:6]}")

ref = L0.input_layernorm(torch.tensor(x)).detach().numpy()
print(f"\n和 PyTorch 对拍: 最大误差 {np.abs(ref - x_out).max():.3e}")

print("""
⚠️ 这个模型有【两种不同长度】的 rmsnorm，写 C 时最容易混：
""")
q_norm_w = L0.self_attn.q_norm.weight.detach().numpy()
print(f"  input_layernorm.weight  长度 {len(w_norm):>4}  ← 作用在整个残差流上")
print(f"  q_norm.weight           长度 {len(q_norm_w):>4}  ← 作用在【单个头】上，要循环 16 次")
print(f"  k_norm.weight           长度 {len(q_norm_w):>4}  ← 循环 8 次")


# ============================================================================
# 3. SILU
# ============================================================================
title(3, "silu —— 软开关，让 28 层不塌缩成 1 层")

def silu(v):
    return v / (1.0 + np.exp(-v))

print("函数形状:")
for v in [-6, -3, -1, -0.5, 0, 0.5, 1, 3, 6]:
    s = silu(v)
    bar_pos = int(max(s, 0) * 6)
    print(f"  silu({v:+5.1f}) = {s:+8.4f}  {'│' + '█' * bar_pos if s > 0 else '│'}")

print("""
  x 很大 → 原样通过      x 很小 → 掐掉归零      0 附近 → 平滑过渡（还允许一点负值）

为什么必须有它：矩阵乘法可以合并（先乘A再乘B = 乘AB），
28 层线性变换数学上等于 1 层。插入一个"弯的"函数，层与层才无法合并。
""")

# 真实数据上的门控效果
h = L0.input_layernorm(torch.tensor(emb[0]))
with torch.no_grad():
    g = L0.mlp.gate_proj(h).numpy()
    u = L0.mlp.up_proj(h).numpy()
sg = silu(g)
out = sg * u

print("真实数据上的 SwiGLU 门控（取前 8 个通道）:")
print(f"  {'通道':<6}{'gate':>10}{'silu(gate)':>12}{'up':>10}{'最终输出':>12}   效果")
print(f"  {'-' * 66}")
for i in range(8):
    if sg[i] < 0.05:
        note = "门几乎关闭 ✗"
    elif sg[i] > 1.0:
        note = "门放大 ↑"
    else:
        note = "部分通过"
    print(f"  {i:<6}{g[i]:>10.4f}{sg[i]:>12.4f}{u[i]:>10.4f}{out[i]:>12.4f}   {note}")

closed = (sg < 0.05).sum()
print(f"\n  {len(sg)} 个通道里有 {closed} 个门几乎关闭（{closed/len(sg)*100:.0f}%）")
print("  → 门控让模型对每个输入【动态选择】用哪些通道，而不是全部一视同仁")


# ============================================================================
# 4. SOFTMAX
# ============================================================================
title(4, "softmax —— 分数变概率")

def softmax(v):
    v = v - v.max()          # ★ 必须先减最大值，否则 exp 溢出
    e = np.exp(v)
    return e / e.sum()

print("基本行为:")
scores = np.array([2.0, 1.0, 0.1])
p = softmax(scores)
print(f"  分数  {scores}")
print(f"  e^x   {np.exp(scores - scores.max())}")
print(f"  概率  {p}   总和={p.sum():.6f}")
print(f"  → 分数差 1.0，概率却差 {p[0]/p[1]:.2f} 倍：指数函数放大了差距")

print("\n为什么必须减最大值（用 float32 演示，因为 C 里就是 float）:")
big = np.array([102.0, 101.0, 100.0], dtype=np.float32)
with np.errstate(over="ignore"):
    naive = np.exp(big)
print(f"  float32 能表示的最大值 ≈ {np.finfo(np.float32).max:.3e}")
print(f"  直接 exp([102,101,100]) = {naive}  ← 溢出成 inf，后面全是 nan")
print(f"  减去最大值后            = {softmax(big)}  ← 正常，且数学上完全等价")
print(f"  （注：float64 下 e^102={np.exp(102.0):.3e} 还撑得住，"
      f"所以这个 bug 在 Python 里不容易暴露，到了 C 里必崩）")

# --- 真实注意力 ---
print("\n" + "-" * 76)
print("真实注意力：模型读到「她」时，在看哪个字？\n")

with torch.no_grad():
    out_all = model(ids, output_attentions=True)

pos_she = next(i for i, t in enumerate(toks) if t == "她")
# 注意：「小红」被切成了「小」「红」两个 token，所以要找的是「红」的位置。
# 这正是分词带来的现实问题 —— 语义单元和 token 边界经常对不齐。
pos_xh = next(i for i, t in enumerate(toks) if t == "红")
best = max(
    ((l, h, out_all.attentions[l][0, h, pos_she, pos_xh].item())
     for l in range(cfg.num_hidden_layers) for h in range(NH)),
    key=lambda z: z[2],
)
l, hd, val = best
attn = out_all.attentions[l][0, hd, pos_she].numpy()

print(f"（在 28 层 × 16 头 = 448 个头里搜索，第 {l} 层第 {hd} 号头最关注「小红」）\n")
print(f"  {'位置':<5}{'token':<8}{'注意力概率':>12}")
print(f"  {'-' * 50}")
for i in range(pos_she + 1):
    bar = "█" * int(attn[i] * 40)
    mark = " ←「她」自己" if i == pos_she else (" ← 指代对象" if i == pos_xh else "")
    print(f"  {i:<5}{toks[i]:<8}{attn[i]:>12.4f}  {bar}{mark}")
print(f"\n  概率总和 = {attn[:pos_she+1].sum():.6f}")
print("  注意「她」之后的位置全是 0 —— 因果掩码，不许看未来")

# --- 输出层 softmax ---
print("\n" + "-" * 76)
print("最后一层 softmax：下一个字是什么？\n")
logits = out_all.logits[0, -1].numpy()
probs = softmax(logits)
top = np.argsort(-probs)[:8]
print(f"  输入「{SENT}」，模型预测下一个 token:")
print(f"  {'排名':<5}{'概率':<10}{'id':<9}{'文本'}")
print(f"  {'-' * 50}")
for r, i in enumerate(top):
    print(f"  {r+1:<5}{probs[i]:<10.4f}{i:<9}{tok.decode([i])!r:<10}{'█' * int(probs[i]*40)}")
print(f"\n  一共 {len(probs):,} 个候选，前 8 名占了 {probs[top].sum():.1%}")


# ============================================================================
# 5. ROPE
# ============================================================================
title(5, "rope —— 用旋转注入位置信息")

inv_freq = 1.0 / (THETA ** (np.arange(0, D, 2) / D))    # 64 个频率
print(f"64 个频率（inv_freq），决定 64 个二维点各自转多快:")
for i in [0, 1, 2, 16, 32, 48, 63]:
    turns = inv_freq[i] * 1000 / (2 * np.pi)
    print(f"  第 {i:>2} 个: {inv_freq[i]:.3e}   走 1000 个 token 转 {turns:>10.2f} 圈")
print("""
  像钟表的秒针/分针/时针 —— 快针分辨"隔壁那个字"，慢针分辨"三千字之前"。
  这就是 rope_theta 从常见的 10000 提到 1000000 的原因：
  转得更慢，4 万个位置内才不会绕圈重复。
""")

def rope(vec, pos):
    """Qwen3 的 RoPE：前后对半分（rotate_half），不是相邻配对！"""
    ang = pos * inv_freq                      # [64]
    c, s = np.cos(ang), np.sin(ang)
    x1, x2 = vec[:D // 2], vec[D // 2:]       # 前 64 / 后 64
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s])

# 用真实的 q 向量
with torch.no_grad():
    q_all = L0.self_attn.q_proj(L0.input_layernorm(torch.tensor(emb)))
    q_all = L0.self_attn.q_norm(q_all.view(T, NH, D)).numpy()
q0 = q_all[0, 0]                              # 第 0 个 token 的第 0 号头

print("同一个向量放在不同位置，被转成了不同的样子:")
print(f"  {'位置':<6}{'前 4 个分量':<44}{'与原向量夹角'}")
print(f"  {'-' * 76}")
for pos in [0, 1, 2, 5, 20, 100]:
    r = rope(q0, pos)
    cos_sim = r @ q0 / (np.linalg.norm(r) * np.linalg.norm(q0))
    ang = np.degrees(np.arccos(np.clip(cos_sim, -1, 1)))
    print(f"  {pos:<6}{str(r[:4]):<44}{ang:>8.2f}°")

print("""
⭐ RoPE 最精妙的地方：点积只取决于【相对距离】
""")
qa = q_all[0, 0]
qb = q_all[1, 0]
print(f"  {'位置对':<16}{'距离':<8}{'点积'}")
print(f"  {'-' * 46}")
for pa, pb in [(0, 2), (3, 5), (10, 12), (100, 102), (1000, 1002)]:
    d = rope(qa, pa) @ rope(qb, pb)
    print(f"  ({pa:>4},{pb:>4}){'':4}{pb-pa:<8}{d:+.6f}")
print("""  ↑ 绝对位置从 0 变到 1000，只要距离都是 2，点积【完全一样】

  这正是语言需要的：「她」指代前面第 2 个词，
  和这句话出现在文章第 100 行还是第 10000 行没有关系。
""")

# --- 两种配对方式的对比 ---
print("-" * 76)
print("⚠️ 最容易写错的地方：哪两个维度配成一对？\n")

def rope_wrong(vec, pos):
    """交错式（GPT-J 风格）：相邻两个配对。Qwen3【不是】这个！"""
    ang = pos * inv_freq
    c, s = np.cos(ang), np.sin(ang)
    out = vec.copy()
    out[0::2] = vec[0::2] * c - vec[1::2] * s
    out[1::2] = vec[1::2] * c + vec[0::2] * s
    return out

right = rope(q0, 5)
wrong = rope_wrong(q0, 5)
print(f"  对半分 (0,64)(1,65)... 正确: {right[:5]}")
print(f"  交错式 (0,1)(2,3)...   错误: {wrong[:5]}")
print(f"\n  两者最大差异 {np.abs(right-wrong).max():.4f}，"
      f"余弦相似度 {right@wrong/(np.linalg.norm(right)*np.linalg.norm(wrong)):.4f}")

# 验证我们的实现和 PyTorch 一致
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
pos_ids = torch.arange(T)[None]
cos, sin = model.model.rotary_emb(torch.tensor(emb)[None], pos_ids)
qt = torch.tensor(q_all).permute(1, 0, 2)[None]          # [1, NH, T, D]
q_rot, _ = apply_rotary_pos_emb(qt, qt, cos, sin)
ref5 = q_rot[0, 0, 5].numpy()
mine5 = rope(q_all[5, 0], 5)
print(f"\n  和 PyTorch 对拍（token 5，头 0）: 最大误差 {np.abs(ref5 - mine5).max():.3e}")
print("  ✓ 说明 rotate_half（对半分）才是 Qwen3 真正用的方式")

print(f"\n{'=' * 76}")
print("五个算子演示完毕。接下来用 C 把它们一个个实现，并逐个对拍。")
print(f"{'=' * 76}")
