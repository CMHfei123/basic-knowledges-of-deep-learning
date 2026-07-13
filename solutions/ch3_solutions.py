"""
第3章 练习题参考答案
====================
Transformer 与注意力机制 — 练习题解答

包含三道练习题：
1. 修改 head 数量实验：保持 d_model=128，对比 1/2/4/8 头的生成质量
2. BPE Tokenizer：实现简单 BPE 分词器替换 CharTokenizer
3. Top-p (nucleus) 采样：实现 top-p 并与 top-k 对比生成效果

每个函数均可独立运行，包含详细中文注释和可视化。
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib.pyplot as plt


# ===========================================================================
# 练习 1：修改 head 数量实验
# ===========================================================================
def exercise_1_head_count_experiment(
    epochs: int = 3,
    d_model: int = 128,
):
    """
    练习 1：修改 head 数量实验

    保持 d_model=128 不变，分别使用 1、2、4、8 个注意力头：
    - 1 头: head_dim=128, 单头注意力
    - 2 头: head_dim=64
    - 4 头: head_dim=32  (常用配置)
    - 8 头: head_dim=16  (小 head_dim)

    观察要点：
    - 多头允许在不同子空间捕捉不同类型的关系
    - head 过多 → head_dim 过小，每个头的表达能力不足
    - head 过少 → 子空间单一，可能遗漏某些模式
    - 参数量不变（总 d_model 不变），但训练动态不同
    """
    print("=" * 60)
    print("练习 1：修改 head 数量实验")
    print("=" * 60)

    try:
        import torch
    except ImportError:
        print("此练习需要 PyTorch，请先安装: pip install torch")
        return None

    from chapter3.nano_transformer import TorchNanoGPT, train_nano_gpt, evaluate_generation
    from utils.data_utils import load_shakespeare, CharTokenizer

    # 加载数据和分词器
    text = load_shakespeare()
    tokenizer = CharTokenizer(text)
    print(f"词汇表大小: {tokenizer.vocab_size}")

    head_configs = [1, 2, 4, 8]
    results = {}

    for n_heads in head_configs:
        assert d_model % n_heads == 0, f"d_model={d_model} 不能被 n_heads={n_heads} 整除"
        head_dim = d_model // n_heads
        print(f"\n--- n_heads={n_heads}, head_dim={head_dim} ---")

        model = TorchNanoGPT(
            vocab_size=tokenizer.vocab_size,
            d_model=d_model,
            num_heads=n_heads,
            num_layers=4,
            d_ff=512,
            max_seq_len=128,
        )
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  参数量: {n_params:,}")

        # 训练
        history = train_nano_gpt(
            model, tokenizer, text,
            epochs=epochs, batch_size=32, seq_len=64,
            lr=3e-4, device="cpu",
        )

        # 生成测试
        gen_result = evaluate_generation(
            model, tokenizer,
            prompt="ROMEO:",
            max_tokens=100,
            temperature=0.8,
        )
        generated = gen_result["generated_text"]
        print(f"  生成: {generated[:100]}...")

        results[n_heads] = {
            "history": history,
            "generated": generated,
            "params": n_params,
            "head_dim": head_dim,
        }

    # --- 可视化 ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for n_heads, res in results.items():
        label = f"{n_heads}头 (d_k={res['head_dim']})"
        axes[0].plot(res["history"]["losses"], label=label)

    axes[0].set_title("不同头数的训练损失")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    # 生成文本对比表
    axes[1].axis("off")
    table_data = []
    for n_heads, res in results.items():
        gen_preview = res["generated"][:60].replace("\n", "\\n")
        table_data.append([f"{n_heads}头", f"d_k={res['head_dim']}", gen_preview])

    table = axes[1].table(
        cellText=table_data,
        colLabels=["头数", "head_dim", "生成文本预览"],
        loc="center",
        cellLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 2)
    axes[1].set_title("生成文本对比", fontsize=12)

    plt.tight_layout()
    plt.savefig(ROOT / "solutions" / "ch3_ex1_heads.png", dpi=120)
    plt.show()

    # --- 汇总 ---
    print("\n" + "=" * 60)
    print(f"{'头数':>6} {'head_dim':>10} {'参数量':>12} {'最终Loss':>10}")
    print("-" * 42)
    for n_heads, res in results.items():
        final_loss = res["history"]["losses"][-1]
        print(f"{n_heads:>6} {res['head_dim']:>10} {res['params']:>12,} {final_loss:>10.4f}")
    print("=" * 60)

    return results


# ===========================================================================
# 练习 2：BPE Tokenizer
# ===========================================================================
def exercise_2_bpe_tokenizer():
    """
    练习 2：实现简单的 BPE (Byte Pair Encoding) Tokenizer

    BPE 算法流程：
    1. 将文本拆分为字符序列（初始词汇表 = 所有单字符）
    2. 统计所有相邻 token 对的出现频率
    3. 找到出现最频繁的 token 对，合并为一个新 token
    4. 重复步骤 2-3，直到词汇表达到目标大小

    BPE 优势：
    - 平衡了词汇表大小和 token 粒度
    - 常见词作为整体 token，罕见词拆分为子词
    - 避免了 OOV (Out-of-Vocabulary) 问题

    参考：karpathy/minbpe — https://github.com/karpathy/minbpe
    """
    print("=" * 60)
    print("练习 2：BPE Tokenizer")
    print("=" * 60)

    class SimpleBPETokenizer:
        """
        简单 BPE Tokenizer 实现。

        核心方法：
        - train(text, vocab_size): 从文本训练 BPE 合并规则
        - encode(text): 文本 → token ID 列表
        - decode(ids): token ID 列表 → 文本
        """

        def __init__(self):
            self.merges = {}  # (token_a, token_b) → merged_token
            self.vocab = {}   # token_str → token_id
            self.inv_vocab = {}  # token_id → token_str

        def train(self, text: str, target_vocab_size: int) -> None:
            """
            训练 BPE 合并规则。

            步骤：
            1. 初始化：每个字符是一个 token
            2. 统计相邻 token 对频率
            3. 合并最高频的 token 对
            4. 重复直到达到目标词汇表大小
            """
            # 步骤 1：初始化为字符级 token
            tokens = list(text)
            self.vocab = {ch: i for i, ch in enumerate(sorted(set(tokens)))}
            self.inv_vocab = {i: ch for ch, i in self.vocab.items()}

            # 将文本转换为 token ID 列表
            token_ids = [self.vocab[ch] for ch in tokens]

            n_merges = target_vocab_size - len(self.vocab)
            print(f"  初始词汇表大小: {len(self.vocab)}")
            print(f"  目标词汇表大小: {target_vocab_size}")
            print(f"  需要合并次数: {n_merges}")

            for i in range(n_merges):
                # 步骤 2：统计相邻 token 对频率
                pair_counts = {}
                for j in range(len(token_ids) - 1):
                    pair = (token_ids[j], token_ids[j + 1])
                    pair_counts[pair] = pair_counts.get(pair, 0) + 1

                if not pair_counts:
                    print(f"  在第 {i} 步停止：没有更多可合并的 token 对")
                    break

                # 步骤 3：找到最高频的 token 对
                best_pair = max(pair_counts, key=pair_counts.get)
                freq = pair_counts[best_pair]

                # 创建新 token
                new_token_id = len(self.vocab)
                token_a_str = self.inv_vocab[best_pair[0]]
                token_b_str = self.inv_vocab[best_pair[1]]
                merged_str = token_a_str + token_b_str

                self.merges[best_pair] = new_token_id
                self.vocab[merged_str] = new_token_id
                self.inv_vocab[new_token_id] = merged_str

                # 步骤 4：替换所有出现的 best_pair
                new_ids = []
                j = 0
                while j < len(token_ids):
                    if j < len(token_ids) - 1 and (token_ids[j], token_ids[j + 1]) == best_pair:
                        new_ids.append(new_token_id)
                        j += 2
                    else:
                        new_ids.append(token_ids[j])
                        j += 1
                token_ids = new_ids

                if (i + 1) % max(1, n_merges // 5) == 0 or i == 0:
                    print(f"  合并 {i+1}/{n_merges}: "
                          f"'{token_a_str}' + '{token_b_str}' → '{merged_str}' "
                          f"(频率={freq})")

            print(f"  最终词汇表大小: {len(self.vocab)}")

        def encode(self, text: str) -> list:
            """
            编码：文本 → token ID 列表。

            贪心合并：从左到右，尽可能合并已知的高优先级 token 对。
            """
            # 初始化为字符级 token
            token_ids = [self.vocab[ch] for ch in text if ch in self.vocab]

            # 按合并优先级（合并顺序）贪心应用合并规则
            changed = True
            while changed:
                changed = False
                new_ids = []
                j = 0
                while j < len(token_ids):
                    if j < len(token_ids) - 1:
                        pair = (token_ids[j], token_ids[j + 1])
                        if pair in self.merges:
                            new_ids.append(self.merges[pair])
                            j += 2
                            changed = True
                            continue
                    new_ids.append(token_ids[j])
                    j += 1
                token_ids = new_ids

            return token_ids

        def decode(self, ids: list) -> str:
            """解码：token ID 列表 → 文本。"""
            return "".join(self.inv_vocab.get(i, "?") for i in ids)

    # --- 训练 BPE Tokenizer ---
    from utils.data_utils import load_shakespeare, CharTokenizer

    text = load_shakespeare()
    # 使用文本子集加速训练
    sample_text = text[:50000]

    print("\n--- 训练 BPE Tokenizer ---")
    bpe = SimpleBPETokenizer()
    bpe.train(sample_text, target_vocab_size=500)

    # --- 对比 CharTokenizer 和 BPE ---
    char_tok = CharTokenizer(sample_text)

    test_sentence = "ROMEO: But soft, what light through yonder window breaks?"
    print(f"\n--- 编码对比 ---")
    print(f"原文: {test_sentence}")

    char_ids = char_tok.encode(test_sentence)
    bpe_ids = bpe.encode(test_sentence)

    print(f"\nCharTokenizer: {len(char_ids)} 个 token")
    print(f"  IDs: {char_ids[:20]}...")
    print(f"  解码: {char_tok.decode(char_ids)}")

    print(f"\nBPE Tokenizer: {len(bpe_ids)} 个 token")
    print(f"  IDs: {bpe_ids[:20]}...")
    print(f"  解码: {bpe.decode(bpe_ids)}")

    # --- 词汇表和压缩率统计 ---
    compression = len(char_ids) / max(len(bpe_ids), 1)
    print(f"\n压缩比: {compression:.2f}x (BPE 比字符级少用 {compression:.1f} 倍 token)")

    # --- 展示 BPE 学到的常见子词 ---
    print("\n--- BPE 学到的部分 token 示例 ---")
    sorted_tokens = sorted(bpe.vocab.items(), key=lambda x: len(x[0]), reverse=True)
    for token_str, token_id in sorted_tokens[:20]:
        print(f"  [{token_id:>4}] '{token_str}' (长度 {len(token_str)})")

    # --- 可视化：token 长度分布 ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # 词汇表中 token 长度分布
    token_lengths = [len(t) for t in bpe.vocab.keys()]
    axes[0].hist(token_lengths, bins=range(1, max(token_lengths) + 2),
                 edgecolor="black", alpha=0.7, color="steelblue")
    axes[0].set_title("BPE 词汇表中 token 长度分布")
    axes[0].set_xlabel("Token 长度（字符数）")
    axes[0].set_ylabel("数量")

    # 编码效率对比
    sample_lengths = [100, 500, 1000, 5000]
    char_lens = []
    bpe_lens = []
    for length in sample_lengths:
        sample = text[:length]
        char_lens.append(len(char_tok.encode(sample)))
        bpe_lens.append(len(bpe.encode(sample)))

    axes[1].plot(sample_lengths, char_lens, "b-o", label="CharTokenizer")
    axes[1].plot(sample_lengths, bpe_lens, "r-s", label="BPE Tokenizer")
    axes[1].set_title("不同文本长度的 token 数量对比")
    axes[1].set_xlabel("文本长度（字符）")
    axes[1].set_ylabel("Token 数量")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(ROOT / "solutions" / "ch3_ex2_bpe.png", dpi=120)
    plt.show()

    return bpe


# ===========================================================================
# 练习 3：Top-p (nucleus) 采样
# ===========================================================================
def exercise_3_top_p_sampling():
    """
    练习 3：Top-p (nucleus) 采样

    对比两种采样策略：
    - Temperature + Top-k: 保留概率最高的 k 个 token
    - Temperature + Top-p: 保留累计概率达到 p 的最小 token 集合

    Top-p 优势：
    - 动态调整候选集大小（分布集中时候选少，分布平坦时候选多）
    - 比固定 top-k 更灵活：
      * 当模型很确定时，top-p 只保留少数 token
      * 当模型不确定时，top-p 自动扩大候选集

    采样流程：
    1. 计算 logits → 除以 temperature
    2. 可选：top-k 过滤（保留 top-k）
    3. 可选：top-p 过滤（保留累计概率 ≤ p 的最小集合）
    4. softmax → 采样
    """
    print("=" * 60)
    print("练习 3：Top-p (nucleus) 采样")
    print("=" * 60)

    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        print("此练习需要 PyTorch，请先安装: pip install torch")
        return None

    # --- 实现 top-p 采样函数 ---
    def sample_top_p(logits, top_p=0.9, temperature=1.0):
        """
        Top-p (nucleus) 采样。

        参数:
            logits: 模型输出的 logits，形状 (vocab_size,)
            top_p: 累计概率阈值（通常 0.8~0.95）
            temperature: 温度参数

        返回:
            采样的 token ID

        算法：
        1. 应用 temperature: logits / T
        2. 计算 softmax 概率
        3. 降序排列概率
        4. 找到累计概率首次超过 top_p 的位置，截断
        5. 重新归一化后采样
        """
        # 应用 temperature
        if temperature != 1.0:
            logits = logits / temperature

        # 计算概率
        probs = F.softmax(logits, dim=-1)

        # 降序排列
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)

        # 计算累计概率
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # 找到累计概率超过 top_p 的位置，将其后的 token 移除
        # shift right: 保留累计概率首次超过 p 的那个 token
        sorted_mask = cumulative_probs - sorted_probs > top_p

        # 将需要移除的位置概率设为 0
        sorted_probs[sorted_mask] = 0.0

        # 重新归一化
        sorted_probs = sorted_probs / sorted_probs.sum()

        # 采样
        sampled_idx = torch.multinomial(sorted_probs, 1).item()
        token_id = sorted_indices[sampled_idx].item()

        return token_id

    def sample_top_k(logits, top_k=40, temperature=1.0):
        """标准 top-k 采样（作为对比基准）。"""
        if temperature != 1.0:
            logits = logits / temperature

        # 只保留 top-k
        if top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[-1]] = float("-inf")

        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, 1).item()

    # --- 演示 top-p 的自适应特性 ---
    print("\n--- Top-p 自适应特性演示 ---")

    # 场景 1：模型很确定（分布集中）
    logits_sharp = torch.zeros(100)
    logits_sharp[5] = 10.0
    logits_sharp[12] = 7.0
    logits_sharp[23] = 5.0

    # 场景 2：模型不确定（分布平坦）
    logits_flat = torch.randn(100) * 2.0

    for name, logits in [("确定分布", logits_sharp), ("不确定分布", logits_flat)]:
        probs = torch.softmax(logits, dim=-1)
        sorted_probs, _ = torch.sort(probs, descending=True)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)

        # 计算 top-p=0.9 时保留多少个 token
        n_kept = (cum_probs <= 0.9).sum().item() + 1
        print(f"  {name}: top-p=0.9 保留 {n_kept} 个 token (总 {len(probs)})")

    # --- 用真实模型对比生成效果 ---
    from chapter3.nano_transformer import TorchNanoGPT, train_nano_gpt, evaluate_generation
    from utils.data_utils import load_shakespeare, CharTokenizer

    text = load_shakespeare()
    tokenizer = CharTokenizer(text)

    print("\n--- 训练 NanoGPT 用于对比 ---")
    model = TorchNanoGPT(
        vocab_size=tokenizer.vocab_size,
        d_model=128,
        num_heads=4,
        num_layers=4,
        d_ff=512,
        max_seq_len=128,
    )

    history = train_nano_gpt(
        model, tokenizer, text[:50000],
        epochs=3, batch_size=32, seq_len=64,
        lr=3e-4, device="cpu",
    )

    # --- 对比生成 ---
    prompt = "ROMEO:"
    prompt_ids = np.array(tokenizer.encode(prompt))

    print(f"\n--- 生成对比 (prompt: '{prompt}') ---")

    # 方法 1: 原始 top-k 生成
    result_topk = evaluate_generation(
        model, tokenizer, prompt=prompt,
        max_tokens=80, temperature=0.8, top_k=40,
    )
    print(f"\nTop-k (k=40, T=0.8):")
    print(f"  {result_topk['generated_text']}")

    # 方法 2: 使用模型的 generate 方法（内置 top-k）
    generated_topk = model.generate(prompt_ids, max_new_tokens=80, temperature=0.8, top_k=40)
    text_topk = tokenizer.decode(generated_topk)
    print(f"\nTop-k 直接调用:")
    print(f"  {prompt}{text_topk}")

    # 方法 3: 自定义 top-p 生成
    model.eval()
    generated_ids = list(prompt_ids)
    with torch.no_grad():
        for _ in range(80):
            input_ids = torch.LongTensor([generated_ids[-128:]])  # 截断到 max_seq_len
            logits = model(input_ids)
            next_logits = logits[0, -1, :]

            next_token = sample_top_p(next_logits, top_p=0.9, temperature=0.8)
            generated_ids.append(next_token)

    text_topp = tokenizer.decode(generated_ids[len(prompt_ids):])
    print(f"\nTop-p (p=0.9, T=0.8):")
    print(f"  {prompt}{text_topp}")

    # --- 可视化：概率分布对比 ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 展示 top-k 和 top-p 截断的区别
    sample_logits = torch.randn(100) * 3.0
    probs = torch.softmax(sample_logits / 0.8, dim=-1)
    sorted_probs, _ = torch.sort(probs, descending=True)
    cum_probs = torch.cumsum(sorted_probs, dim=-1)

    # Top-k 截断 (k=10)
    top_k_mask = torch.zeros_like(sorted_probs)
    top_k_mask[:10] = 1.0

    # Top-p 截断 (p=0.9)
    top_p_idx = (cum_probs <= 0.9).sum().item() + 1
    top_p_mask = torch.zeros_like(sorted_probs)
    top_p_mask[:top_p_idx] = 1.0

    axes[0].bar(range(len(sorted_probs)), sorted_probs.numpy(), alpha=0.5, label="所有 token")
    axes[0].bar(range(10), sorted_probs[:10].numpy(), color="red", alpha=0.7, label="Top-k=10")
    axes[0].set_title(f"Top-k 采样 (固定保留 10 个)")
    axes[0].set_xlabel("Token 排名")
    axes[0].set_ylabel("概率")
    axes[0].legend()

    axes[1].bar(range(len(sorted_probs)), sorted_probs.numpy(), alpha=0.5, label="所有 token")
    axes[1].bar(range(top_p_idx), sorted_probs[:top_p_idx].numpy(),
                color="blue", alpha=0.7, label=f"Top-p=0.9 ({top_p_idx}个)")
    axes[1].axhline(y=0.9 / top_p_idx, color="green", linestyle="--", alpha=0.5)
    axes[1].set_title(f"Top-p 采样 (自适应保留 {top_p_idx} 个)")
    axes[1].set_xlabel("Token 排名")
    axes[1].set_ylabel("概率")
    axes[1].legend()

    plt.suptitle("Top-k vs Top-p 截断策略对比", fontsize=13)
    plt.tight_layout()
    plt.savefig(ROOT / "solutions" / "ch3_ex3_top_p.png", dpi=120)
    plt.show()

    print("\n总结：")
    print("- Top-k 固定保留 k 个 token，不论分布形状")
    print("- Top-p 动态保留累计概率达到 p 的最小集合")
    print("- Top-p 更灵活：确定时候选少，不确定时候选多")

    return sample_top_p


# ===========================================================================
# 主函数
# ===========================================================================
if __name__ == "__main__":
    print("第3章练习题参考答案\n")

    # 练习 1：需要 PyTorch + 训练时间
    exercise_1_head_count_experiment(epochs=3)

    # 练习 2：纯 Python，无需 GPU
    exercise_2_bpe_tokenizer()

    # 练习 3：需要 PyTorch
    exercise_3_top_p_sampling()

    print("\n所有练习完成！")
