"""
深度学习基础教程 - 工具库
=========================
包含可视化、数据加载和训练循环等通用工具函数。
"""

from .visualization import (
    plot_loss_curve,
    plot_accuracy,
    plot_activation_comparison,
    plot_attention_heatmap,
    compare_models,
    plot_optimizer_landscape,
    plot_decision_boundary,
    plot_confusion_matrix,
)

from .data_utils import (
    get_device,
    load_mnist,
    load_cifar10,
    load_shakespeare,
    CharTokenizer,
)

from .training import (
    train_loop,
    evaluate,
    gradient_check,
    count_parameters,
)

__all__ = [
    # 可视化
    "plot_loss_curve",
    "plot_accuracy",
    "plot_activation_comparison",
    "plot_attention_heatmap",
    "compare_models",
    "plot_optimizer_landscape",
    "plot_decision_boundary",
    "plot_confusion_matrix",
    # 数据工具
    "get_device",
    "load_mnist",
    "load_cifar10",
    "load_shakespeare",
    "CharTokenizer",
    # 训练工具
    "train_loop",
    "evaluate",
    "gradient_check",
    "count_parameters",
]
