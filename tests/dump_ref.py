#!/usr/bin/env python3
"""从 PyTorch 导出参考数值，用于和 C 实现对拍。

PyTorch 是我们唯一的"标准答案"。每一步都必须和它对上，
否则一个转置写反能查一整天。

用法:
    python tests/dump_ref.py sample          # 打印抽样权重值（对应步骤 B-3）
    python tests/dump_ref.py verify          # 全量验证 C 的 bf16→fp32 转换
    python tests/dump_ref.py ops             # 导出算子参考数值到 ref/（步骤 C）
"""
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

# 模型目录：优先读环境变量 QWEN3_MODEL，否则用相对路径
MODEL = os.environ.get(
    "QWEN3_MODEL",
    os.path.join(os.path.dirname(__file__), "..", "..", "models", "Qwen3-0.6B"))
ST = f"{MODEL}/model.safetensors"
REF = os.path.join(os.path.dirname(__file__), "..", "ref")


def cmd_sample():
    """打印和 C 端 weights_print_sample 完全对应的数值。"""
    items = [
        ("model.embed_tokens.weight[0][:n]",              "model.embed_tokens.weight", True),
        ("model.layers.0.input_layernorm.weight[:n]",     "model.layers.0.input_layernorm.weight", False),
        ("model.layers.0.self_attn.q_proj.weight[0][:n]", "model.layers.0.self_attn.q_proj.weight", True),
        ("model.layers.0.self_attn.q_norm.weight[:n]",    "model.layers.0.self_attn.q_norm.weight", False),
        ("model.layers.0.mlp.gate_proj.weight[0][:n]",    "model.layers.0.mlp.gate_proj.weight", True),
        ("model.layers.27.mlp.down_proj.weight[0][:n]",   "model.layers.27.mlp.down_proj.weight", True),
        ("model.norm.weight[:n]",                         "model.norm.weight", False),
    ]
    with safe_open(ST, framework="pt") as f:
        for label, name, is_2d in items:
            t = f.get_tensor(name).float()
            row = t[0] if is_2d else t
            vals = " ".join(f"{v:+.6f}" for v in row[:6].tolist())
            print(f"  {label:<44} {vals}")


def cmd_verify():
    """全量验证：把整个文件的每一个 bf16 转成 fp32，确认与 PyTorch 逐位相同。

    bf16→fp32 是【补零】，不是数值换算，所以必须【完全相等】，
    不存在"误差范围"。有一个不等就是实现有 bug。
    """
    import numpy as np

    total = 0
    bad = 0
    with safe_open(ST, framework="pt") as f:
        for name in f.keys():
            t = f.get_tensor(name)
            ref = t.float().numpy()                       # PyTorch 的转换结果
            raw = t.view(torch.uint16).numpy()            # 原始 bf16 位模式
            mine = (raw.astype(np.uint32) << 16).view(np.float32)   # 我们的算法
            n = ref.size
            diff = int((ref != mine).sum())
            total += n
            bad += diff
            if diff:
                print(f"  ✗ {name}: {diff}/{n} 个不一致")
    print(f"  全量验证 {total:,} 个数，不一致 {bad} 个")
    print("  ✓ bf16→fp32 左移 16 位的算法与 PyTorch 完全等价" if bad == 0 else "  ✗ 算法有误")


def save(name, arr):
    """存成裸 fp32 二进制，C 端直接 fread 即可。"""
    a = np.ascontiguousarray(np.asarray(arr, dtype=np.float32))
    path = os.path.join(REF, name + ".bin")
    a.tofile(path)
    print(f"  {name + '.bin':<26} {str(a.shape):<12} "
          f"[{a.min():+.4f}, {a.max():+.4f}]")
    return a


def cmd_ops():
    """导出五个算子的输入/输出参考值。

    刻意做成【一条链】：x → rmsnorm → matmul → 切头 → q_norm → rope
    每一步的输出就是下一步的输入。这样如果某一步错了，
    后面全错，能立刻定位到是哪一环断的。
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.makedirs(REF, exist_ok=True)
    print("加载模型（fp32 / CPU）...")
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
    cfg = model.config
    H, D, NH = cfg.hidden_size, cfg.head_dim, cfg.num_attention_heads
    L0 = model.model.layers[0]
    POS = 5                                   # RoPE 用的位置，写死方便对拍

    ids = tok("小明把书给了小红，她很开心", return_tensors="pt").input_ids
    with torch.no_grad():
        emb = model.model.embed_tokens(ids)[0]         # [T, 1024]

    print("\n导出参考数值:")

    # --- 链条第 1 环：真实词向量 ---
    x = emb[0]
    save("ops_x", x.numpy())

    # --- 第 2 环：rmsnorm(1024 维) ---
    with torch.no_grad():
        h = L0.input_layernorm(x)
    save("ops_rmsnorm_out", h.numpy())

    # --- 第 3 环：matmul（q_proj）---
    # 权重不导出 —— C 端用自己加载的那份，
    # 这样这个测试同时验证了 weights.c 加载正确。
    with torch.no_grad():
        q = L0.self_attn.q_proj(h)                     # [2048]
    save("ops_matmul_out", q.numpy())

    # --- 第 4 环：rmsnorm(128 维，单个头) ---
    q_heads = q.view(NH, D)
    save("ops_qnorm_in", q_heads[0].numpy())           # 第 0 号头
    with torch.no_grad():
        qn = L0.self_attn.q_norm(q_heads)              # 对每个头分别归一化
    save("ops_qnorm_out", qn[0].numpy())

    # --- 第 5 环：rope ---
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
    pos_ids = torch.arange(emb.shape[0])[None]
    cos, sin = model.model.rotary_emb(emb[None], pos_ids)
    # 造一个 [1, NH, T, D]，把第 0 号头的向量放到位置 POS 上
    qq = torch.zeros(1, NH, emb.shape[0], D)
    qq[0, 0, POS] = qn[0]
    with torch.no_grad():
        qr, _ = apply_rotary_pos_emb(qq, qq, cos, sin)
    save("ops_rope_out_pos5", qr[0, 0, POS].numpy())
    print(f"  （rope 输入 = ops_qnorm_out，位置 pos={POS}）")

    # --- softmax ---
    # 用真实的注意力分数：q·k / sqrt(d)，长度 = token 数
    with torch.no_grad():
        k = L0.self_attn.k_proj(h).view(cfg.num_key_value_heads, D)
        kn = L0.self_attn.k_norm(k)
    T = emb.shape[0]
    with torch.no_grad():
        hs = L0.input_layernorm(emb)                   # [T, 1024]
        ks = L0.self_attn.k_norm(L0.self_attn.k_proj(hs).view(T, -1, D))[:, 0]
    scores = (qn[0][None] @ ks.T)[0] / (D ** 0.5)      # [T]
    sm_in = save("ops_softmax_in", scores.detach().numpy())
    save("ops_softmax_out", torch.softmax(torch.tensor(sm_in), -1).numpy())

    # --- silu / swiglu ---
    with torch.no_grad():
        g = L0.mlp.gate_proj(h)                        # [3072]
        u = L0.mlp.up_proj(h)
    save("ops_silu_in", g.numpy())
    save("ops_up_in", u.numpy())
    with torch.no_grad():
        save("ops_silu_out", torch.nn.functional.silu(g).numpy())
        save("ops_swiglu_out", (torch.nn.functional.silu(g) * u).numpy())

    print(f"\n全部写入 {os.path.abspath(REF)}")


def cmd_layer():
    """导出单层前向的参考值（步骤 D）。

    关键点：必须导出【整个序列】T 个 token 的结果，而不是单个。
    因为注意力天生是跨 token 的 —— 只测一个 token 的话，
    KV Cache、因果掩码、GQA 映射这些逻辑全都测不到。
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.makedirs(REF, exist_ok=True)
    print("加载模型（fp32 / CPU）...")
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()

    ids = tok("小明把书给了小红，她很开心", return_tensors="pt").input_ids
    T = ids.shape[1]
    print(f"\n序列长度 T = {T}")

    with torch.no_grad():
        emb = model.model.embed_tokens(ids)               # [1, T, 1024]

        # 位置编码：整个序列一次算好
        pos_ids = torch.arange(T)[None]
        pos_emb = model.model.rotary_emb(emb, pos_ids)

        # 因果掩码：第 t 个位置只能看 0..t
        # PyTorch 用加性掩码：能看的地方加 0，不能看的地方加 -inf
        mask = torch.full((T, T), float("-inf")).triu(1)[None, None]

        print("\n导出参考数值:")
        save("layer_in", emb[0].numpy())

        h = emb
        for li in (0, 1):                                  # 第 0 层和第 1 层都存
            h_next = model.model.layers[li](
                h, attention_mask=mask, position_embeddings=pos_emb
            )
            if isinstance(h_next, tuple):
                h_next = h_next[0]
            save(f"layer{li}_out", h_next[0].numpy())
            h = h_next

    print(f"\n全部写入 {os.path.abspath(REF)}")


def cmd_tok():
    """生成分词器对拍用例（步骤 F）。

    刻意覆盖各种边界：空格、换行、数字、标点、emoji、代码、
    中英混排、特殊 token —— 预切分规则最容易在这些地方出偏差。
    """
    from transformers import AutoTokenizer

    os.makedirs(REF, exist_ok=True)
    tk = AutoTokenizer.from_pretrained(MODEL)

    cases = [
        # 基础
        "你好", "Hello", "Hello, world!", "你好，世界！",
        # 空格的各种情况（预切分规则里最绕的部分）
        " ", "  ", "   x", "x ", "x  y", "a b c", " leading", "trailing ",
        "\n", "\n\n", "a\nb", "a\n\nb", "  \n  ", "\t", "a\tb",
        # 数字：\p{N} 是【单个】数字，所以会逐位拆开
        "1", "12", "123", "2024", "3.14159", "1,000,000", "007", "0x1F",
        # 标点与符号
        "...", "!!!", "?!", "——", "「引用」", "（括号）", "@#$%^&*",
        "a.b.c", "e.g.", "U.S.A.",
        # 英文缩写（正则第一条分支）
        "it's", "don't", "we're", "I've", "I'm", "we'll", "he'd",
        "IT'S", "Don'T",
        # 中英混排
        "AI基础设施", "用C语言实现Transformer", "GPT-4 和 Claude 都很强",
        "深度学习(Deep Learning)是ML的分支",
        # 代码
        "def f(x):\n    return x + 1",
        "for (int i = 0; i < n; i++) {}",
        "printf(\"%d\\n\", x);",
        "a[i] = b->c.d;",
        "#include <stdio.h>",
        # emoji 与生僻字
        "🚀", "今天心情不错 🎉", "饕餮", "𠮷野家",
        # 其他语言
        "こんにちは", "안녕하세요", "Привет", "مرحبا", "Γειά σου",
        # 特殊 token
        "<|im_start|>", "<|im_end|>",
        "<|im_start|>user\n你好<|im_end|>\n",
        "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n",
        # 长文本
        "人工智能基础设施的核心问题是显存管理。当并发用户数增加时，"
        "键值缓存往往先于模型权重耗尽显存，成为服务吞吐量的真正瓶颈。",
        "The quick brown fox jumps over the lazy dog. " * 3,
        # 边界
        "", "a", "  a  b  ",
    ]

    # 再加上完整的对话模板渲染结果 —— 这是实际推理时真正要编码的东西
    for msgs in (
        [{"role": "user", "content": "你好"}],
        [{"role": "system", "content": "你是助手"}, {"role": "user", "content": "1+1=?"}],
    ):
        for think in (False, True):
            cases.append(tk.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=think))

    path = os.path.join(REF, "tok_cases.txt")
    n_ok = 0
    with open(path, "w", encoding="utf-8") as f:
        for text in cases:
            if text == "":
                continue
            ids = tk(text, add_special_tokens=False).input_ids
            esc = (text.replace("\\", "\\\\").replace("\n", "\\n")
                       .replace("\t", "\\t").replace("\r", "\\r"))
            f.write(f"{len(ids)} " + " ".join(map(str, ids)) + "\t" + esc + "\n")
            n_ok += 1
    print(f"写入 {n_ok} 条用例 → {os.path.abspath(path)}")


def cmd_forward():
    """导出完整前向的参考值（步骤 E）：给定提示词，下一个 token 应该是什么。"""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.makedirs(REF, exist_ok=True)
    print("加载模型（fp32 / CPU）...")
    tk = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()

    prompts = [
        "中国的首都是",
        "1+1=",
        "The capital of France is",
        "人工智能",
    ]
    path = os.path.join(REF, "forward_cases.txt")
    with open(path, "w", encoding="utf-8") as f:
        for p in prompts:
            ids = tk(p, add_special_tokens=False).input_ids
            with torch.no_grad():
                logits = model(torch.tensor([ids])).logits[0, -1]
            top = torch.topk(logits, 5)
            # 格式: <n> <id...> <TAB> <top1 id> <top1 logit> <TAB> <前5个id>
            f.write(f"{len(ids)} " + " ".join(map(str, ids)) + "\t"
                    + f"{top.indices[0].item()} {logits[top.indices[0]].item():.6f}\t"
                    + " ".join(str(i) for i in top.indices.tolist()) + "\n")
            print(f"  {p!r:<32} → {tk.decode([top.indices[0]])!r} "
                  f"(id={top.indices[0].item()}, logit={top.values[0].item():.4f})")
    print(f"\n写入 {os.path.abspath(path)}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "sample"
    {"sample": cmd_sample, "verify": cmd_verify, "ops": cmd_ops,
     "layer": cmd_layer, "tok": cmd_tok, "forward": cmd_forward}[cmd]()
