"""
第2章 练习题参考答案
====================
基本模块 DNN/CNN/RNN/LSTM — 练习题解答

包含三道练习题：
1. Padding 计算：验证 same padding 公式
2. LSTM Peephole 连接：给 NumpyLSTMCell 添加 peephole 权重
3. CNN+GRU 混合模型：将 CNN+LSTM 中的 LSTM 替换为 GRU 并对比

每个函数均可独立运行，包含详细中文注释和可视化。
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib.pyplot as plt

from chapter2.numpy_conv2d import NumpyConv2D
from chapter2.numpy_lstm import NumpyLSTMCell


# ===========================================================================
# 练习 1：Padding 计算
# ===========================================================================
def exercise_1_padding_calculation():
    """
    练习 1：Padding 计算 — Same Padding

    问题：
        给定输入尺寸 H_in = 32，卷积核 K = 5，步长 S = 1，
        要使输出尺寸 H_out = 32（same padding），需要多少 padding？

    公式：
        H_out = (H_in - K + 2P) / S + 1
        令 H_out = H_in，解 P:
        32 = (32 - 5 + 2P) / 1 + 1
        31 = 27 + 2P
        P = 2

    验证：用 NumpyConv2D 实际计算，确认输出尺寸正确。
    """
    print("=" * 60)
    print("练习 1：Padding 计算")
    print("=" * 60)

    H_in, K, S = 32, 5, 1

    # --- 公式推导 ---
    # H_out = (H_in - K + 2P) / S + 1
    # 令 H_out = H_in:
    # H_in = (H_in - K + 2P) / S + 1
    # (H_in - 1) * S = H_in - K + 2P
    # 2P = (H_in - 1) * S - H_in + K
    # P = ((H_in - 1) * S - H_in + K) / 2
    P = ((H_in - 1) * S - H_in + K) / 2
    print(f"\n输入 H_in={H_in}, K={K}, S={S}")
    print(f"计算 P = (({H_in}-1)*{S} - {H_in} + {K}) / 2 = {P}")
    P = int(P)
    print(f"取整 P = {P}")

    # --- 验证 ---
    test_configs = [
        (1, 1, 32, 32),
        (4, 3, 32, 32),
        (2, 16, 32, 32),
    ]
    print(f"\n{'输入形状':<25} {'输出形状':<25} {'H_out==H_in':>12}")
    print("-" * 62)

    for batch, channels, H, W in test_configs:
        conv = NumpyConv2D(
            in_channels=channels,
            out_channels=channels,
            kernel_size=K,
            stride=S,
            padding=P,
        )
        x = np.zeros((batch, channels, H, W), dtype=np.float32)
        out = conv.forward(x)
        match = "✓" if out.shape[2] == H and out.shape[3] == W else "✗"
        print(f"{str(x.shape):<25} {str(out.shape):<25} {match:>12}")

    # --- 更一般化的验证：多组参数 ---
    print("\n--- 通用公式验证 ---")
    test_params = [
        (28, 3, 1),  # MNIST 常用
        (32, 5, 1),  # 本题
        (64, 7, 2),  # 大步长
        (128, 3, 1), # 大尺寸
    ]
    for h_in, k, s in test_params:
        # 通用公式: P = ((H_in - 1) * S - H_in + K) / 2
        p_exact = ((h_in - 1) * s - h_in + k) / 2
        p_int = int(np.ceil(p_exact))
        h_out = (h_in + 2 * p_int - k) // s + 1
        same = "✓" if h_out == h_in else f"(H_out={h_out})"
        print(f"  H_in={h_in}, K={k}, S={s} → P={p_int}, H_out={h_out} {same}")

    # --- 可视化：展示 padding 效果 ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for idx, pad_val in enumerate([0, 1, 2]):
        conv = NumpyConv2D(1, 1, kernel_size=5, stride=1, padding=pad_val)
        x = np.random.randn(1, 1, 32, 32).astype(np.float32)
        out = conv.forward(x)
        axes[idx].imshow(out[0, 0], cmap="viridis")
        axes[idx].set_title(f"Padding={pad_val}\n输出: {out.shape[2]}×{out.shape[3]}")
        axes[idx].axis("off")

    plt.suptitle("不同 Padding 对输出尺寸的影响 (K=5, S=1, H_in=32)", fontsize=13)
    plt.tight_layout()
    plt.savefig(ROOT / "solutions" / "ch2_ex1_padding.png", dpi=120)
    plt.show()

    print(f"\n答案: P = {P}")
    return P


# ===========================================================================
# 练习 2：LSTM Peephole 连接
# ===========================================================================
def exercise_2_lstm_peephole():
    """
    练习 2：LSTM Peephole 连接

    标准 LSTM 的门只依赖 x_t 和 h_{t-1}：
        f_t = σ(Wf @ x_t + Uf @ h_{t-1} + bf)

    Peephole LSTM 让门可以直接"看到"细胞状态 C_{t-1}：
        f_t = σ(Wf @ x_t + Uf @ h_{t-1} + V_f ⊙ C_{t-1} + bf)
        i_t = σ(Wi @ x_t + Ui @ h_{t-1} + V_i ⊙ C_{t-1} + bi)
        o_t = σ(Wo @ x_t + Uo @ h_{t-1} + V_o ⊙ C_t     + bo)
        （注意：输出门看到的是更新后的 C_t）

    其中 V_f, V_i, V_o 是 peephole 权重向量（维度 hidden_dim），
    ⊙ 表示逐元素乘法（Hadamard 积）。

    思路：
    - 继承 NumpyLSTMCell，添加 peephole 权重
    - 修改 forward 方法加入 peephole 项
    - 对比标准 LSTM 和 Peephole LSTM 的门激活值差异
    """
    print("=" * 60)
    print("练习 2：LSTM Peephole 连接")
    print("=" * 60)

    class PeepholeLSTMCell(NumpyLSTMCell):
        """
        Peephole LSTM 单元。

        新增三个权重向量:
        - V_f: 遗忘门的 peephole 权重，乘以 C_{t-1}
        - V_i: 输入门的 peephole 权重，乘以 C_{t-1}
        - V_o: 输出门的 peephole 权重，乘以 C_t
        """

        def __init__(self, input_dim: int, hidden_dim: int) -> None:
            super().__init__(input_dim, hidden_dim)
            # Peephole 权重向量（每个维度一个标量权重）
            # 初始化为小随机值
            self.V_f = np.random.randn(hidden_dim) * 0.1
            self.V_i = np.random.randn(hidden_dim) * 0.1
            self.V_o = np.random.randn(hidden_dim) * 0.1

        def forward(self, x, h_prev, c_prev):
            """
            Peephole LSTM 前向传播。

            与标准 LSTM 的区别：
            - 遗忘门和输入门额外加入 V ⊙ C_{t-1} 项
            - 输出门额外加入 V_o ⊙ C_t 项
            """
            # sigmoid 和 tanh 辅助函数
            sigmoid = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

            # 遗忘门（加入 peephole: V_f ⊙ C_{t-1}）
            f = sigmoid(
                x @ self.Wf.T
                + h_prev @ self.Uf.T
                + self.V_f * c_prev  # ← peephole 连接
                + self.bf
            )

            # 输入门（加入 peephole: V_i ⊙ C_{t-1}）
            i = sigmoid(
                x @ self.Wi.T
                + h_prev @ self.Ui.T
                + self.V_i * c_prev  # ← peephole 连接
                + self.bi
            )

            # 候选细胞状态
            c_tilde = np.tanh(
                x @ self.Wc.T
                + h_prev @ self.Uc.T
                + self.bc
            )

            # 细胞状态更新
            c = f * c_prev + i * c_tilde

            # 输出门（加入 peephole: V_o ⊙ C_t，注意是更新后的 C_t）
            o = sigmoid(
                x @ self.Wo.T
                + h_prev @ self.Uo.T
                + self.V_o * c  # ← peephole 连接，使用 C_t
                + self.bo
            )

            # 隐藏状态
            h = o * np.tanh(c)

            # 缓存（用于反向传播）
            self._cache = {
                "x": x, "h_prev": h_prev, "c_prev": c_prev,
                "f": f, "i": i, "o": o, "c_tilde": c_tilde,
                "c": c, "h": h,
            }

            return h, c

    # --- 对比实验 ---
    input_dim, hidden_dim = 10, 20
    batch_size, seq_len = 4, 10

    # 创建标准 LSTM 和 Peephole LSTM
    std_cell = NumpyLSTMCell(input_dim, hidden_dim)
    pep_cell = PeepholeLSTMCell(input_dim, hidden_dim)

    # 将标准 LSTM 的权重复制到 peephole LSTM（确保公平对比）
    for attr in ["Wf", "Wi", "Wc", "Wo", "Uf", "Ui", "Uc", "Uo", "bf", "bi", "bc", "bo"]:
        setattr(pep_cell, attr, getattr(std_cell, attr).copy())

    # 生成随机输入序列
    np.random.seed(42)
    X_seq = np.random.randn(seq_len, batch_size, input_dim)

    # 前向传播对比
    h_std = np.zeros((batch_size, hidden_dim))
    c_std = np.zeros((batch_size, hidden_dim))
    h_pep = np.zeros((batch_size, hidden_dim))
    c_pep = np.zeros((batch_size, hidden_dim))

    gate_values_std = {"f": [], "i": [], "o": []}
    gate_values_pep = {"f": [], "i": [], "o": []}

    for t in range(seq_len):
        h_std, c_std = std_cell.forward(X_seq[t], h_std, c_std)
        h_pep, c_pep = pep_cell.forward(X_seq[t], h_pep, c_pep)

        # 收集门激活值（取第一个样本的平均值）
        for gate in ["f", "i", "o"]:
            cache_std = std_cell._cache
            cache_pep = pep_cell._cache
            gate_values_std[gate].append(cache_std[gate][0].mean())
            gate_values_pep[gate].append(cache_pep[gate][0].mean())

    # --- 可视化 ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 门激活值对比
    gate_names = {"f": "遗忘门 f_t", "i": "输入门 i_t", "o": "输出门 o_t"}
    for idx, (gate, title) in enumerate(gate_names.items()):
        ax = axes[idx // 2][idx % 2]
        ax.plot(gate_values_std[gate], "b-o", label="标准 LSTM", markersize=4)
        ax.plot(gate_values_pep[gate], "r-s", label="Peephole LSTM", markersize=4)
        ax.set_title(title)
        ax.set_xlabel("时间步 t")
        ax.set_ylabel("门激活均值")
        ax.legend()
        ax.grid(True, alpha=0.3)

    # 隐藏状态差异
    ax = axes[1][1]
    h_diff = [np.abs(h_std - h_pep).mean()]  # 最终差异
    ax.bar(["隐藏状态差异", "细胞状态差异"],
           [np.abs(h_std - h_pep).mean(), np.abs(c_std - c_pep).mean()],
           color=["steelblue", "coral"])
    ax.set_title("最终状态差异 (Peephole 效应)")
    ax.set_ylabel("平均绝对差异")

    plt.suptitle("标准 LSTM vs Peephole LSTM 对比", fontsize=14)
    plt.tight_layout()
    plt.savefig(ROOT / "solutions" / "ch2_ex2_peephole.png", dpi=120)
    plt.show()

    print(f"\n隐藏状态平均差异: {np.abs(h_std - h_pep).mean():.6f}")
    print(f"细胞状态平均差异: {np.abs(c_std - c_pep).mean():.6f}")
    print("\nPeephole 连接使门能够直接访问细胞状态，")
    print("理论上可以帮助 LSTM 更精确地学习时间步计数等任务。")

    return PeepholeLSTMCell


# ===========================================================================
# 练习 3：CNN+GRU 混合模型
# ===========================================================================
def exercise_3_cnn_gru_hybrid(
    epochs: int = 5,
    lr: float = 0.001,
    batch_size: int = 64,
):
    """
    练习 3：CNN+GRU 混合模型

    将 TorchCNNLSTMClassifier 中的 LSTM 替换为 GRU，
    在 CIFAR-10 子集上对比：
    - CNN+LSTM 混合模型
    - CNN+GRU 混合模型

    GRU vs LSTM:
    - GRU 只有两个门（重置门 r 和更新门 z），参数更少
    - GRU 没有独立的细胞状态，隐藏状态直接承载信息
    - 在很多任务上 GRU 和 LSTM 性能接近，但 GRU 训练更快

    思路：
    - 实现 TorchCNNGRUClassifier（结构与 TorchCNNLSTMClassifier 相同，仅替换 LSTM→GRU）
    - 在相同数据上训练两个模型，对比准确率和参数量
    """
    print("=" * 60)
    print("练习 3：CNN+GRU 混合模型")
    print("=" * 60)

    try:
        import torch
        import torch.nn as nn
    except ImportError:
        print("此练习需要 PyTorch，请先安装: pip install torch")
        return None

    from utils.data_utils import load_cifar10
    from utils.training import train_loop, evaluate
    from chapter2.pytorch_models import TorchCNNLSTMClassifier, print_model_summary

    # --- 定义 CNN+GRU 混合模型 ---
    class TorchCNNGRUClassifier(nn.Module):
        """
        CNN-GRU 混合分类器。

        结构与 TorchCNNLSTMClassifier 相同，仅将 LSTM 替换为 GRU。
        GRU 参数更少（无独立的细胞状态和输出门），训练速度更快。
        """

        def __init__(self, in_channels=3, num_classes=10, gru_hidden=64):
            super().__init__()
            self.gru_hidden = gru_hidden

            # CNN 特征提取器（与 CNN+LSTM 相同）
            self.cnn = nn.Sequential(
                nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),
            )

            # GRU 替代 LSTM
            self.gru = nn.GRU(
                input_size=64,
                hidden_size=gru_hidden,
                num_layers=1,
                batch_first=True,
            )

            # 分类器
            self.classifier = nn.Sequential(
                nn.Linear(gru_hidden, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(128, num_classes),
            )

        def forward(self, x):
            features = self.cnn(x)  # (B, 64, H', W')
            B, C, H, W = features.shape
            seq = features.permute(0, 2, 3, 1).reshape(B, H * W, C)  # (B, H*W, 64)
            gru_out, h_n = self.gru(seq)
            last_hidden = gru_out[:, -1, :]
            return self.classifier(last_hidden)

    # --- 加载 CIFAR-10 数据 ---
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")

    X_train, y_train = load_cifar10(train=True)
    X_test, y_test = load_cifar10(train=False)

    # 归一化
    X_train = X_train.astype(np.float32) / 255.0
    X_test = X_test.astype(np.float32) / 255.0

    results = {}

    # --- 训练 CNN+LSTM ---
    print("\n--- CNN+LSTM 混合模型 ---")
    lstm_model = TorchCNNLSTMClassifier(in_channels=3, num_classes=10, lstm_hidden=64)
    n_params_lstm = sum(p.numel() for p in lstm_model.parameters())
    print(f"参数量: {n_params_lstm:,}")

    h_lstm = train_loop(
        lstm_model, (X_train, y_train),
        epochs=epochs, lr=lr, batch_size=batch_size,
        optimizer="adam", device=device, verbose=True,
    )
    r_lstm = evaluate(lstm_model, (X_test, y_test), device=device)
    results["CNN+LSTM"] = {"history": h_lstm, "test_acc": r_lstm["accuracy"], "params": n_params_lstm}
    print(f"  测试准确率: {r_lstm['accuracy']:.4f}")

    # --- 训练 CNN+GRU ---
    print("\n--- CNN+GRU 混合模型 ---")
    gru_model = TorchCNNGRUClassifier(in_channels=3, num_classes=10, gru_hidden=64)
    n_params_gru = sum(p.numel() for p in gru_model.parameters())
    print(f"参数量: {n_params_gru:,}")

    h_gru = train_loop(
        gru_model, (X_train, y_train),
        epochs=epochs, lr=lr, batch_size=batch_size,
        optimizer="adam", device=device, verbose=True,
    )
    r_gru = evaluate(gru_model, (X_test, y_test), device=device)
    results["CNN+GRU"] = {"history": h_gru, "test_acc": r_gru["accuracy"], "params": n_params_gru}
    print(f"  测试准确率: {r_gru['accuracy']:.4f}")

    # --- 可视化 ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # 损失对比
    axes[0].plot(h_lstm["losses"], "b-o", label="CNN+LSTM", markersize=4)
    axes[0].plot(h_gru["losses"], "r-s", label="CNN+GRU", markersize=4)
    axes[0].set_title("训练损失对比")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    # 准确率对比
    axes[1].plot(h_lstm["accuracies"], "b-o", label="CNN+LSTM", markersize=4)
    axes[1].plot(h_gru["accuracies"], "r-s", label="CNN+GRU", markersize=4)
    axes[1].set_title("训练准确率对比")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    # 参数量对比
    axes[2].bar(
        ["CNN+LSTM", "CNN+GRU"],
        [n_params_lstm, n_params_gru],
        color=["steelblue", "coral"],
    )
    axes[2].set_title("参数量对比")
    axes[2].set_ylabel("参数量")
    for i, v in enumerate([n_params_lstm, n_params_gru]):
        axes[2].text(i, v + 5000, f"{v:,}", ha="center", fontsize=10)

    plt.tight_layout()
    plt.savefig(ROOT / "solutions" / "ch2_ex3_cnn_gru.png", dpi=120)
    plt.show()

    # --- 汇总 ---
    print("\n" + "=" * 60)
    print(f"{'模型':<15} {'参数量':>12} {'测试准确率':>12}")
    print("-" * 41)
    for name, res in results.items():
        print(f"{name:<15} {res['params']:>12,} {res['test_acc']:>12.4f}")
    print("=" * 60)
    print(f"\nGRU 比 LSTM 少 {(n_params_lstm - n_params_gru):,} 个参数")
    print(f"参数减少比例: {(n_params_lstm - n_params_gru) / n_params_lstm * 100:.1f}%")

    return results


# ===========================================================================
# 主函数
# ===========================================================================
if __name__ == "__main__":
    print("第2章练习题参考答案\n")

    # 练习 1 不需要 GPU 和大数据，可快速运行
    exercise_1_padding_calculation()

    # 练习 2 仅需 CPU，小规模实验
    exercise_2_lstm_peephole()

    # 练习 3 需要 PyTorch 和 CIFAR-10 数据
    exercise_3_cnn_gru_hybrid(epochs=5)

    print("\n所有练习完成！")
