"""
通用可视化函数模块
==================
所有图表使用中文标签，支持 matplotlib 中文字体设置。
"""

from typing import Optional, List, Dict, Tuple, Union, Callable
import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")  # 非交互后端，适用于 Notebook 和脚本
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
except ImportError:
    raise ImportError("请安装 matplotlib: pip install matplotlib")


def _setup_chinese_font() -> None:
    """配置 matplotlib 中文字体，解决中文和负号显示问题。"""
    # 优先尝试 Microsoft YaHei，其次 SimHei
    for font_name in ["Microsoft YaHei", "SimHei", "STSong"]:
        try:
            plt.rcParams["font.sans-serif"] = [font_name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题
            # 测试字体是否可用
            fig, ax = plt.subplots(figsize=(0.1, 0.1))
            ax.set_title("测试")
            plt.close(fig)
            return
        except Exception:
            continue
    # 如果都不行，使用默认字体并警告
    import warnings
    warnings.warn("未找到可用的中文字体，图表中的中文可能无法正常显示。")


def plot_loss_curve(
    losses_list: Union[List[float], List[List[float]]],
    labels: Optional[List[str]] = None,
    title: str = "训练损失曲线",
) -> "plt.Figure":
    """
    绘制一条或多条训练损失曲线。

    参数:
        losses_list: 单条损失列表，或多条损失列表的列表。
        labels: 每条曲线的标签名（可选）。
        title: 图表标题。

    返回:
        matplotlib Figure 对象。
    """
    _setup_chinese_font()
    fig, ax = plt.subplots(figsize=(10, 6))

    # 统一为二维列表
    if losses_list and not isinstance(losses_list[0], (list, tuple)):
        losses_list = [losses_list]

    for i, losses in enumerate(losses_list):
        label = labels[i] if labels and i < len(labels) else f"曲线 {i + 1}"
        ax.plot(losses, label=label, linewidth=2)

    ax.set_xlabel("Epoch / 迭代次数")
    ax.set_ylabel("损失值")
    ax.set_title(title)
    if labels or len(losses_list) > 1:
        ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_accuracy(
    acc_list: Union[List[float], List[List[float]]],
    labels: Optional[List[str]] = None,
    title: str = "准确率曲线",
) -> "plt.Figure":
    """
    绘制一条或多条准确率曲线。

    参数:
        acc_list: 单条准确率列表，或多条准确率列表的列表。
        labels: 每条曲线的标签名（可选）。
        title: 图表标题。

    返回:
        matplotlib Figure 对象。
    """
    _setup_chinese_font()
    fig, ax = plt.subplots(figsize=(10, 6))

    if acc_list and not isinstance(acc_list[0], (list, tuple)):
        acc_list = [acc_list]

    for i, acc in enumerate(acc_list):
        label = labels[i] if labels and i < len(labels) else f"曲线 {i + 1}"
        ax.plot(acc, label=label, linewidth=2)

    ax.set_xlabel("Epoch / 迭代次数")
    ax.set_ylabel("准确率")
    ax.set_title(title)
    if labels or len(acc_list) > 1:
        ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    return fig


def plot_activation_comparison(
    activations_dict: Dict[str, Tuple[np.ndarray, np.ndarray]],
) -> "plt.Figure":
    """
    绘制多种激活函数及其导数的对比图（2行N列子图）。

    参数:
        activations_dict: 字典，键为激活函数名称，值为 (函数值, 导数值) 的元组。
            例: {"ReLU": (relu_values, relu_derivatives), "Sigmoid": (...)}

    返回:
        matplotlib Figure 对象。
    """
    _setup_chinese_font()
    n_funcs = len(activations_dict)
    fig, axes = plt.subplots(2, n_funcs, figsize=(5 * n_funcs, 8))

    if n_funcs == 1:
        axes = axes.reshape(2, 1)

    x = np.linspace(-5, 5, 500)

    for col, (name, (func_vals, deriv_vals)) in enumerate(activations_dict.items()):
        # 第一行：激活函数
        axes[0, col].plot(x, func_vals, "b-", linewidth=2)
        axes[0, col].set_title(f"{name} 激活函数")
        axes[0, col].set_xlabel("x")
        axes[0, col].set_ylabel("f(x)")
        axes[0, col].grid(True, alpha=0.3)
        axes[0, col].axhline(y=0, color="k", linewidth=0.5)
        axes[0, col].axvline(x=0, color="k", linewidth=0.5)

        # 第二行：导数
        axes[1, col].plot(x, deriv_vals, "r-", linewidth=2)
        axes[1, col].set_title(f"{name} 导数")
        axes[1, col].set_xlabel("x")
        axes[1, col].set_ylabel("f'(x)")
        axes[1, col].grid(True, alpha=0.3)
        axes[1, col].axhline(y=0, color="k", linewidth=0.5)
        axes[1, col].axvline(x=0, color="k", linewidth=0.5)

    plt.tight_layout()
    return fig


def plot_attention_heatmap(
    attention_weights: np.ndarray,
    title: str = "注意力热力图",
    labels: Optional[List[str]] = None,
) -> "plt.Figure":
    """
    绘制注意力权重热力图。

    参数:
        attention_weights: 形状为 (seq_len, seq_len) 的注意力权重矩阵。
        title: 图表标题。
        labels: 行列标签（可选）。

    返回:
        matplotlib Figure 对象。
    """
    _setup_chinese_font()
    fig, ax = plt.subplots(figsize=(8, 7))

    im = ax.imshow(attention_weights, cmap="viridis", aspect="auto")
    fig.colorbar(im, ax=ax, label="注意力权重")

    if labels is not None:
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_yticklabels(labels)

    ax.set_xlabel("Key 位置")
    ax.set_ylabel("Query 位置")
    ax.set_title(title)
    plt.tight_layout()
    return fig


def compare_models(
    results_dict: Dict[str, Dict[str, float]],
    metric: str = "accuracy",
) -> "plt.Figure":
    """
    柱状图对比不同模型的性能。

    参数:
        results_dict: 字典，键为模型名称，值为包含各指标的字典。
            例: {"ResNet": {"accuracy": 0.95, "loss": 0.12}, "VGG": {...}}
        metric: 要对比的指标名称（默认 'accuracy'）。

    返回:
        matplotlib Figure 对象。
    """
    _setup_chinese_font()
    fig, ax = plt.subplots(figsize=(10, 6))

    model_names = list(results_dict.keys())
    metric_values = [results_dict[name].get(metric, 0.0) for name in model_names]

    colors = plt.cm.Set2(np.linspace(0, 1, len(model_names)))
    bars = ax.bar(model_names, metric_values, color=colors, edgecolor="gray", linewidth=0.8)

    # 在柱状图上方添加数值标签
    for bar, val in zip(bars, metric_values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.01,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=11,
        )

    ax.set_xlabel("模型")
    ax.set_ylabel(metric.capitalize())
    ax.set_title(f"模型 {metric.capitalize()} 对比")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    return fig


def plot_optimizer_landscape(
    trajectories_dict: Dict[str, List[Tuple[float, float]]],
    loss_fn: Callable[[float, float], float],
) -> "plt.Figure":
    """
    在 2D 损失曲面上绘制优化器轨迹（用于第1章优化器可视化）。

    参数:
        trajectories_dict: 字典，键为优化器名称，值为 (x, y) 坐标列表。
        loss_fn: 二元损失函数 f(x, y)，用于绘制等高线图。

    返回:
        matplotlib Figure 对象。
    """
    _setup_chinese_font()
    fig, ax = plt.subplots(figsize=(10, 8))

    # 生成等高线背景
    x_range = np.linspace(-5, 5, 200)
    y_range = np.linspace(-5, 5, 200)
    X, Y = np.meshgrid(x_range, y_range)
    Z = np.vectorize(loss_fn)(X, Y)

    contour = ax.contourf(X, Y, Z, levels=30, cmap="coolwarm", alpha=0.7)
    fig.colorbar(contour, ax=ax, label="损失值")
    ax.contour(X, Y, Z, levels=15, colors="gray", linewidths=0.5, alpha=0.5)

    # 绘制各优化器轨迹
    colors = list(mcolors.TABLEAU_COLORS.values())
    for i, (name, trajectory) in enumerate(trajectories_dict.items()):
        trajectory = np.array(trajectory)
        color = colors[i % len(colors)]
        ax.plot(
            trajectory[:, 0],
            trajectory[:, 1],
            "-o",
            markersize=3,
            linewidth=1.5,
            label=name,
            color=color,
            alpha=0.9,
        )
        # 标记起点和终点
        ax.plot(
            trajectory[0, 0], trajectory[0, 1],
            "s", markersize=10, color=color, markeredgecolor="white",
        )
        ax.plot(
            trajectory[-1, 0], trajectory[-1, 1],
            "*", markersize=15, color=color, markeredgecolor="white",
        )

    ax.set_xlabel("参数 θ₁")
    ax.set_ylabel("参数 θ₂")
    ax.set_title("优化器在损失曲面上的轨迹")
    ax.legend(loc="best")
    plt.tight_layout()
    return fig


def plot_decision_boundary(
    model,
    X: np.ndarray,
    y: np.ndarray,
    title: str = "决策边界",
) -> "plt.Figure":
    """
    绘制 2D 决策边界（用于第2章 DNN 部分）。

    参数:
        model: 模型对象。若为 PyTorch 模型需有 forward 方法；
               若为手写模型需有 predict 方法。
        X: 形状为 (n_samples, 2) 的输入数据。
        y: 形状为 (n_samples,) 的标签。
        title: 图表标题。

    返回:
        matplotlib Figure 对象。
    """
    _setup_chinese_font()
    fig, ax = plt.subplots(figsize=(8, 7))

    # 确定边界范围
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 200),
        np.linspace(y_min, y_max, 200),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]

    # 预测网格点的类别
    try:
        import torch
        if isinstance(model, torch.nn.Module):
            model.eval()
            with torch.no_grad():
                grid_tensor = torch.FloatTensor(grid).to(next(model.parameters()).device)
                preds = model(grid_tensor).cpu().numpy()
                if preds.ndim > 1 and preds.shape[1] > 1:
                    preds = preds.argmax(axis=1)
        elif hasattr(model, "predict"):
            preds = model.predict(grid)
        elif hasattr(model, "forward"):
            preds = model.forward(grid)
            if isinstance(preds, np.ndarray) and preds.ndim > 1:
                preds = preds.argmax(axis=1)
        else:
            raise ValueError("模型需要具有 forward 或 predict 方法")
    except ImportError:
        preds = model.predict(grid) if hasattr(model, "predict") else model.forward(grid)
        if isinstance(preds, np.ndarray) and preds.ndim > 1:
            preds = preds.argmax(axis=1)

    preds = preds.reshape(xx.shape)

    # 绘制决策边界和数据点
    ax.contourf(xx, yy, preds, cmap=plt.cm.RdYlBu, alpha=0.7, levels=50)
    scatter = ax.scatter(
        X[:, 0], X[:, 1],
        c=y, cmap=plt.cm.RdYlBu,
        edgecolors="black", s=30, linewidths=0.5,
    )

    ax.set_xlabel("特征 1")
    ax.set_ylabel("特征 2")
    ax.set_title(title)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    plt.tight_layout()
    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    classes: List[str],
    title: str = "混淆矩阵",
) -> "plt.Figure":
    """
    绘制混淆矩阵热力图。

    参数:
        cm: 形状为 (n_classes, n_classes) 的混淆矩阵。
        classes: 类别名称列表。
        title: 图表标题。

    返回:
        matplotlib Figure 对象。
    """
    _setup_chinese_font()
    fig, ax = plt.subplots(figsize=(8, 7))

    # 归一化混淆矩阵
    cm_normalized = cm.astype("float") / cm.sum(axis=1, keepdims=True)
    cm_normalized = np.nan_to_num(cm_normalized)

    im = ax.imshow(cm_normalized, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, label="比例")

    # 在单元格中标注数值
    n_classes = len(classes)
    for i in range(n_classes):
        for j in range(n_classes):
            color = "white" if cm_normalized[i, j] > 0.5 else "black"
            ax.text(
                j, i,
                f"{cm[i, j]}\n({cm_normalized[i, j]:.2f})",
                ha="center", va="center",
                fontsize=10, color=color,
            )

    ax.set_xticks(range(n_classes))
    ax.set_yticks(range(n_classes))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("预测标签")
    ax.set_ylabel("真实标签")
    ax.set_title(title)
    plt.tight_layout()
    return fig
