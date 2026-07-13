"""
第1章 练习题参考答案
====================
神经网络与反向传播 — 练习题解答

包含三道练习题：
1. 网络结构探索：对比不同网络深度/宽度对 MNIST 准确率的影响
2. 自定义激活函数：实现 Mish 激活函数并与 ReLU 对比
3. 学习率搜索：网格搜索最佳学习率

每个函数均可独立运行，包含详细中文注释和可视化。
"""

import sys
from pathlib import Path

# 将项目根目录加入 sys.path，以便直接 import
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib.pyplot as plt

from chapter1.numpy_nn import NumpyNetwork, NumpyActivation
from utils.data_utils import load_mnist
from utils.training import train_loop, evaluate
from utils.visualization import plot_loss_curve, plot_accuracy


# ---------------------------------------------------------------------------
# 辅助：加载 MNIST 数据（带缓存，避免重复下载）
# ---------------------------------------------------------------------------
def _load_data():
    """加载 MNIST 数据集，返回 (X_train, y_train, X_test, y_test)。"""
    X_train, y_train = load_mnist(train=True)
    X_test, y_test = load_mnist(train=False)
    # 归一化到 [0, 1]，展平为 (N, 784)
    X_train = X_train.reshape(X_train.shape[0], -1).astype(np.float64) / 255.0
    X_test = X_test.reshape(X_test.shape[0], -1).astype(np.float64) / 255.0
    return X_train, y_train, X_test, y_test


# ===========================================================================
# 练习 1：网络结构探索
# ===========================================================================
def exercise_1_compare_layers(
    epochs: int = 5,
    lr: float = 0.01,
    batch_size: int = 64,
):
    """
    练习 1：网络结构探索

    修改 MNIST 网络结构，观察对准确率的影响：
    - 深网络: [784, 256, 128, 64, 10]  — 4 层，逐层递减
    - 浅网络: [784, 64, 10]            — 仅 1 个隐藏层
    - 宽网络: [784, 256, 10]           — 1 个宽隐藏层

    思路：
    - 保持其他超参数（lr、epochs、batch_size、优化器）不变
    - 仅改变网络层数和宽度
    - 对比训练曲线和最终测试准确率，体会容量 (capacity) 对性能的影响
    """
    print("=" * 60)
    print("练习 1：网络结构探索")
    print("=" * 60)

    X_train, y_train, X_test, y_test = _load_data()

    # 定义三组网络结构
    configs = [
        {
            "name": "深网络 [784,256,128,64,10]",
            "dims": [784, 256, 128, 64, 10],
            "acts": ["relu", "relu", "relu", "none"],
        },
        {
            "name": "浅网络 [784,64,10]",
            "dims": [784, 64, 10],
            "acts": ["relu", "none"],
        },
        {
            "name": "宽网络 [784,256,10]",
            "dims": [784, 256, 10],
            "acts": ["relu", "none"],
        },
    ]

    results = {}

    for cfg in configs:
        print(f"\n--- 训练: {cfg['name']} ---")
        model = NumpyNetwork(
            layer_dims=cfg["dims"],
            activations=cfg["acts"],
            use_batchnorm=True,
            dropout_p=0.1,
        )
        history = train_loop(
            model,
            (X_train, y_train),
            epochs=epochs,
            lr=lr,
            batch_size=batch_size,
            verbose=True,
        )
        test_result = evaluate(model, (X_test, y_test))
        results[cfg["name"]] = {
            "history": history,
            "test_acc": test_result["accuracy"],
        }
        print(f"  测试准确率: {test_result['accuracy']:.4f}")

    # ---------- 可视化：训练曲线对比 ----------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for name, res in results.items():
        axes[0].plot(res["history"]["losses"], label=name)
        axes[1].plot(res["history"]["accuracies"], label=name)

    axes[0].set_title("训练损失对比")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].set_title("训练准确率对比")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(ROOT / "solutions" / "ch1_ex1_compare_layers.png", dpi=120)
    plt.show()

    # ---------- 汇总表格 ----------
    print("\n" + "=" * 60)
    print(f"{'网络结构':<30} {'测试准确率':>10}")
    print("-" * 42)
    for name, res in results.items():
        print(f"{name:<30} {res['test_acc']:>10.4f}")
    print("=" * 60)

    return results


# ===========================================================================
# 练习 2：自定义激活函数 — Mish
# ===========================================================================
def exercise_2_custom_activation(
    epochs: int = 5,
    lr: float = 0.01,
    batch_size: int = 64,
):
    """
    练习 2：自定义 Mish 激活函数

    Mish 激活函数公式:
        f(x) = x * tanh(ln(1 + e^x))

    思路：
    1. 实现 Mish 及其导数
    2. 将 Mish 注册到 NumpyActivation 工厂中（monkey-patch）
    3. 分别用 ReLU 和 Mish 训练相同结构的网络，对比效果

    Mish 特点：
    - 平滑且非单调（在 x ≈ -0.3 处有最小值）
    - 无上界，有下界（≈ -0.278）
    - 在某些任务上比 ReLU/GELU 表现更好
    """
    print("=" * 60)
    print("练习 2：自定义 Mish 激活函数")
    print("=" * 60)

    # --- 步骤 1：实现 Mish 激活函数和导数 ---
    def mish(x: np.ndarray) -> np.ndarray:
        """
        Mish: f(x) = x * tanh(softplus(x)) = x * tanh(ln(1 + e^x))

        数值稳定技巧：当 x 很大时，softplus(x) ≈ x，
        所以 tanh(softplus(x)) ≈ tanh(x) ≈ 1，f(x) ≈ x。
        """
        # softplus(x) = ln(1 + e^x)，数值稳定版本
        sp = np.where(x > 20, x, np.log1p(np.exp(np.clip(x, -20, 20))))
        return x * np.tanh(sp)

    def mish_derivative(x: np.ndarray) -> np.ndarray:
        """
        Mish 导数推导：
        令 sp = softplus(x) = ln(1+e^x), t = tanh(sp)
        f(x) = x * t
        f'(x) = t + x * (1 - t^2) * sigmoid(x)
        其中 d(sp)/dx = sigmoid(x), d(tanh(sp))/dx = (1-t^2)*sigmoid(x)
        """
        sp = np.where(x > 20, x, np.log1p(np.exp(np.clip(x, -20, 20))))
        t = np.tanh(sp)
        sig = NumpyActivation.sigmoid(x)
        return t + x * (1.0 - t ** 2) * sig

    # --- 步骤 2：注册到 NumpyActivation（monkey-patch）---
    _original_get = NumpyActivation.get.__func__

    @staticmethod
    def patched_get(name: str):
        name_lower = name.lower().strip()
        if name_lower == "mish":
            return (mish, mish_derivative)
        return _original_get(name_lower)

    NumpyActivation.get = patched_get

    # --- 步骤 3：绘制 Mish 函数图像 ---
    x_range = np.linspace(-5, 5, 500)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(x_range, mish(x_range), label="Mish", linewidth=2)
    axes[0].plot(x_range, NumpyActivation.relu(x_range), label="ReLU", linestyle="--")
    axes[0].set_title("Mish vs ReLU 激活函数")
    axes[0].set_xlabel("x")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(x_range, mish_derivative(x_range), label="Mish'", linewidth=2)
    axes[1].plot(x_range, NumpyActivation.relu_derivative(x_range), label="ReLU'", linestyle="--")
    axes[1].set_title("Mish vs ReLU 导数")
    axes[1].set_xlabel("x")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(ROOT / "solutions" / "ch1_ex2_mish_function.png", dpi=120)
    plt.show()

    # --- 步骤 4：训练对比 ---
    X_train, y_train, X_test, y_test = _load_data()

    results = {}
    for act_name in ["relu", "mish"]:
        print(f"\n--- 训练: 激活函数 = {act_name.upper()} ---")
        model = NumpyNetwork(
            layer_dims=[784, 128, 64, 10],
            activations=[act_name, act_name, "none"],
            use_batchnorm=True,
            dropout_p=0.1,
        )
        history = train_loop(
            model,
            (X_train, y_train),
            epochs=epochs,
            lr=lr,
            batch_size=batch_size,
            verbose=True,
        )
        test_result = evaluate(model, (X_test, y_test))
        results[act_name] = {
            "history": history,
            "test_acc": test_result["accuracy"],
        }
        print(f"  测试准确率: {test_result['accuracy']:.4f}")

    # --- 训练曲线对比 ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for name, res in results.items():
        axes[0].plot(res["history"]["losses"], label=f"{name.upper()}")
        axes[1].plot(res["history"]["accuracies"], label=f"{name.upper()}")
    axes[0].set_title("损失对比: ReLU vs Mish")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[1].set_title("准确率对比: ReLU vs Mish")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(ROOT / "solutions" / "ch1_ex2_training_compare.png", dpi=120)
    plt.show()

    # 恢复原始 get 方法
    NumpyActivation.get = staticmethod(_original_get)

    return results


# ===========================================================================
# 练习 3：学习率搜索
# ===========================================================================
def exercise_3_lr_search(
    epochs: int = 5,
    batch_size: int = 64,
):
    """
    练习 3：学习率搜索

    用不同学习率 (0.1, 0.01, 0.001, 0.0001) 训练同一网络，找到最佳学习率。

    思路：
    - 学习率过大 → 损失震荡甚至发散
    - 学习率过小 → 收敛极慢
    - 合适学习率 → 损失平稳下降且收敛最快
    - 绘制损失和准确率对比曲线，直观观察学习率的影响
    """
    print("=" * 60)
    print("练习 3：学习率搜索")
    print("=" * 60)

    X_train, y_train, X_test, y_test = _load_data()

    lr_candidates = [0.1, 0.01, 0.001, 0.0001]
    results = {}
    best_lr = None
    best_acc = 0.0

    for lr in lr_candidates:
        print(f"\n--- 训练: lr = {lr} ---")
        # 每个学习率使用相同网络结构，确保公平对比
        model = NumpyNetwork(
            layer_dims=[784, 128, 64, 10],
            activations=["relu", "relu", "none"],
            use_batchnorm=True,
            dropout_p=0.1,
        )
        try:
            history = train_loop(
                model,
                (X_train, y_train),
                epochs=epochs,
                lr=lr,
                batch_size=batch_size,
                verbose=True,
            )
            test_result = evaluate(model, (X_test, y_test))
            results[lr] = {
                "history": history,
                "test_acc": test_result["accuracy"],
            }
            print(f"  测试准确率: {test_result['accuracy']:.4f}")

            if test_result["accuracy"] > best_acc:
                best_acc = test_result["accuracy"]
                best_lr = lr
        except Exception as e:
            # lr=0.1 可能导致 NaN，记录失败
            print(f"  训练失败（可能学习率过大）: {e}")
            results[lr] = {"history": None, "test_acc": 0.0}

    # ---------- 可视化 ----------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for lr, res in results.items():
        if res["history"] is None:
            continue
        axes[0].plot(res["history"]["losses"], label=f"lr={lr}")
        axes[1].plot(res["history"]["accuracies"], label=f"lr={lr}")

    axes[0].set_title("不同学习率的训练损失")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].set_title("不同学习率的训练准确率")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(ROOT / "solutions" / "ch1_ex3_lr_search.png", dpi=120)
    plt.show()

    # ---------- 汇总 ----------
    print("\n" + "=" * 60)
    print(f"{'学习率':<12} {'测试准确率':>10}")
    print("-" * 24)
    for lr, res in results.items():
        acc_str = f"{res['test_acc']:.4f}" if res["test_acc"] > 0 else "失败"
        print(f"{lr:<12} {acc_str:>10}")
    print(f"\n最佳学习率: {best_lr}（测试准确率 {best_acc:.4f}）")
    print("=" * 60)

    return results


# ===========================================================================
# 主函数：运行所有练习
# ===========================================================================
if __name__ == "__main__":
    print("第1章练习题参考答案\n")

    # 可以注释掉不需要的练习以节省时间
    exercise_1_compare_layers(epochs=5)
    exercise_2_custom_activation(epochs=5)
    exercise_3_lr_search(epochs=5)

    print("\n所有练习完成！")
