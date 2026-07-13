"""
PyTorch 分类器模型集合
======================
提供 DNN、CNN、RNN、LSTM 及 CNN-LSTM 混合模型，
用于与手写 NumPy 实现对比，以及实战项目训练。

所有模型均继承自 nn.Module，遵循 PyTorch 标准接口。
"""

from typing import List, Tuple, Optional, Dict, Any
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    raise ImportError("请安装 PyTorch: pip install torch")


class TorchDNNClassifier(nn.Module):
    """
    全连接深度神经网络分类器（DNN/MLP）。

    架构:
        input → [Linear + BN + ReLU + Dropout] × N → Linear(output)

    参数:
        input_dim:    输入特征维度
        hidden_dims:  各隐藏层神经元数列表，如 [128, 64, 32]
        output_dim:   输出类别数
        dropout:      Dropout 概率
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        output_dim: int,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        layers = []
        prev_dim = input_dim

        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(p=dropout),
            ])
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """
        前向传播。

        参数:
            x: 输入张量，形状 (batch, input_dim)

        返回:
            logits: 输出 logits，形状 (batch, output_dim)
        """
        return self.network(x)


class TorchCNNClassifier(nn.Module):
    """
    卷积神经网络分类器（CNN）。

    架构:
        卷积块1: Conv2d + BatchNorm2d + ReLU + MaxPool2d
        卷积块2: Conv2d + BatchNorm2d + ReLU + MaxPool2d
        全连接层: AdaptiveAvgPool2d + Flatten + Linear

    参数:
        in_channels: 输入通道数（灰度图=1，RGB=3）
        num_classes: 分类类别数
        input_size:  输入图像尺寸（正方形边长）
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 10,
        input_size: int = 28,
    ) -> None:
        super().__init__()

        # 卷积块 1
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )

        # 卷积块 2
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )

        # 自适应池化，确保输出尺寸固定为 7×7
        self.adaptive_pool = nn.AdaptiveAvgPool2d(7)

        # 全连接分类器
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """
        前向传播。

        参数:
            x: 输入图像，形状 (batch, in_channels, H, W)

        返回:
            logits: 输出 logits，形状 (batch, num_classes)
        """
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.adaptive_pool(x)
        return self.classifier(x)

    def get_feature_maps(self, x: "torch.Tensor") -> Dict[str, "torch.Tensor"]:
        """
        提取中间特征图，用于可视化卷积层学到的特征。

        参数:
            x: 输入图像，形状 (batch, in_channels, H, W)

        返回:
            字典，包含 'conv1' 和 'conv2' 两个键，对应两个卷积块的输出。
        """
        f1 = self.conv_block1(x)
        f2 = self.conv_block2(f1)
        return {"conv1": f1, "conv2": f2}


class TorchRNNClassifier(nn.Module):
    """
    简单 RNN 分类器（基于 nn.RNN）。

    架构:
        RNN → 取最后时间步隐藏状态 → Linear

    参数:
        input_dim:  每时间步输入特征维度
        hidden_dim: RNN 隐藏状态维度
        num_layers: RNN 层数
        output_dim: 输出类别数
        dropout:    层间 Dropout 概率
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        output_dim: int,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.rnn = nn.RNN(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """
        前向传播。

        参数:
            x: 输入序列，形状 (batch, seq_len, input_dim)

        返回:
            logits: 输出 logits，形状 (batch, output_dim)
        """
        # rnn_out: (batch, seq_len, hidden_dim), h_n: (num_layers, batch, hidden_dim)
        rnn_out, h_n = self.rnn(x)
        # 取最后一个时间步的输出
        last_output = rnn_out[:, -1, :]
        return self.fc(last_output)


class TorchLSTMClassifier(nn.Module):
    """
    LSTM 分类器（基于 nn.LSTM）。

    架构:
        LSTM → 取最后时间步隐藏状态 → Linear

    参数:
        input_dim:     每时间步输入特征维度
        hidden_dim:    LSTM 隐藏状态维度
        num_layers:    LSTM 层数
        output_dim:    输出类别数
        dropout:       层间 Dropout 概率
        bidirectional: 是否使用双向 LSTM
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        output_dim: int,
        dropout: float = 0.2,
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        # 双向 LSTM 输出维度翻倍
        fc_input_dim = hidden_dim * 2 if bidirectional else hidden_dim
        self.fc = nn.Linear(fc_input_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """
        前向传播。

        参数:
            x: 输入序列，形状 (batch, seq_len, input_dim)

        返回:
            logits: 输出 logits，形状 (batch, output_dim)
        """
        # lstm_out: (batch, seq_len, hidden_dim * num_directions)
        # h_n: (num_layers * num_directions, batch, hidden_dim)
        lstm_out, (h_n, c_n) = self.lstm(x)

        if self.bidirectional:
            # 拼接正向和反向最后时间步的输出
            # h_n: (num_layers*2, batch, hidden_dim)
            # 取最后一层的正向和反向
            h_forward = h_n[-2, :, :]
            h_backward = h_n[-1, :, :]
            h_final = torch.cat([h_forward, h_backward], dim=1)
        else:
            h_final = h_n[-1, :, :]

        h_final = self.dropout(h_final)
        return self.fc(h_final)


class TorchCNNLSTMClassifier(nn.Module):
    """
    CNN-LSTM 混合分类器（用于实战项目）。

    架构:
        CNN（提取空间特征）→ 将特征图展平为序列 → LSTM（处理序列关系）→ 全连接分类

    设计思路:
        - CNN 提取局部空间特征（边缘、纹理等）
        - LSTM 沿空间维度建模全局关系
        - 适用于图像分类任务，探索 CNN+RNN 混合架构的效果

    参数:
        in_channels: 输入通道数（灰度图=1，RGB=3）
        num_classes: 分类类别数
        lstm_hidden: LSTM 隐藏状态维度
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 10,
        lstm_hidden: int = 64,
    ) -> None:
        super().__init__()
        self.lstm_hidden = lstm_hidden

        # CNN 特征提取器
        self.cnn = nn.Sequential(
            # 卷积块 1
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # 卷积块 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )

        # LSTM 序列处理
        # 输入序列: 将 (B, 64, H', W') 视为 (B, H'*W', 64) 的序列
        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
        )

        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """
        前向传播。

        流程:
            1. CNN 提取特征图: (B, C, H, W) → (B, 64, H', W')
            2. 重塑为序列:   (B, 64, H', W') → (B, H'*W', 64)
            3. LSTM 处理序列: → (B, H'*W', lstm_hidden)
            4. 取最后时间步输出 → 全连接分类

        参数:
            x: 输入图像，形状 (batch, in_channels, H, W)

        返回:
            logits: 输出 logits，形状 (batch, num_classes)
        """
        # CNN 特征提取
        features = self.cnn(x)  # (B, 64, H', W')
        B, C, H, W = features.shape

        # 重塑为序列: 将空间维度展平为时间步
        # (B, C, H, W) → (B, H*W, C)
        seq = features.permute(0, 2, 3, 1).reshape(B, H * W, C)

        # LSTM 处理
        lstm_out, (h_n, _) = self.lstm(seq)
        # 取最后时间步的隐藏状态
        last_hidden = lstm_out[:, -1, :]

        return self.classifier(last_hidden)


def print_model_summary(model: nn.Module) -> None:
    """
    打印模型结构、各层参数量和总参数量。

    参数:
        model: PyTorch nn.Module 模型
    """
    print(f"\n{'=' * 60}")
    print(f"模型结构: {model.__class__.__name__}")
    print(f"{'=' * 60}")

    total_params = 0
    trainable_params = 0

    print(f"{'层名称':<35} {'参数量':>12} {'可训练':>8}")
    print(f"{'-' * 55}")

    for name, param in model.named_parameters():
        num_params = param.numel()
        total_params += num_params
        if param.requires_grad:
            trainable_params += num_params
            trainable_str = "✓"
        else:
            trainable_str = "✗"
        print(f"{name:<35} {num_params:>12,} {trainable_str:>8}")

    print(f"{'-' * 55}")
    print(f"{'总参数量':<35} {total_params:>12,}")
    print(f"{'可训练参数量':<31} {trainable_params:>12,}")
    print(f"{'=' * 60}\n")


def compare_handwritten_vs_pytorch(
    numpy_model: Any,
    torch_model: nn.Module,
    x: np.ndarray,
) -> Dict[str, float]:
    """
    对比手写 NumPy 模型与 PyTorch 模型的输出差异。

    将相同输入分别传入两个模型，计算输出的最大差异和平均差异。

    参数:
        numpy_model: 具有 forward() 方法的手写 NumPy 模型
        torch_model: PyTorch nn.Module 模型
        x:           输入数据（numpy 数组）

    返回:
        字典，包含 'max_diff'（最大差异）和 'mean_diff'（平均差异）
    """
    # 手写模型前向
    out_numpy = numpy_model.forward(x)

    # PyTorch 模型前向
    torch_model.eval()
    with torch.no_grad():
        x_tensor = torch.FloatTensor(x)
        out_torch = torch_model(x_tensor).detach().numpy()

    # 确保形状一致
    if out_numpy.shape != out_torch.shape:
        print(f"[警告] 输出形状不匹配: numpy={out_numpy.shape}, torch={out_torch.shape}")
        # 尝试展平后对比
        out_numpy = out_numpy.flatten()
        out_torch = out_torch.flatten()
        min_len = min(len(out_numpy), len(out_torch))
        out_numpy = out_numpy[:min_len]
        out_torch = out_torch[:min_len]

    max_diff = float(np.max(np.abs(out_numpy - out_torch)))
    mean_diff = float(np.mean(np.abs(out_numpy - out_torch)))

    print(f"[对比] 手写 vs PyTorch:")
    print(f"  最大差异: {max_diff:.6e}")
    print(f"  平均差异: {mean_diff:.6e}")
    print(f"  结果: {'✓ 一致' if max_diff < 1e-4 else '△ 存在差异'}")

    return {"max_diff": max_diff, "mean_diff": mean_diff}


if __name__ == "__main__":
    print("PyTorch 分类器模型测试")
    print()

    # 测试 DNN
    print("-" * 40)
    dnn = TorchDNNClassifier(input_dim=784, hidden_dims=[256, 128], output_dim=10)
    x_dnn = torch.randn(4, 784)
    out_dnn = dnn(x_dnn)
    print(f"DNN: 输入 {tuple(x_dnn.shape)} → 输出 {tuple(out_dnn.shape)}")
    print_model_summary(dnn)

    # 测试 CNN
    print("-" * 40)
    cnn = TorchCNNClassifier(in_channels=1, num_classes=10, input_size=28)
    x_cnn = torch.randn(4, 1, 28, 28)
    out_cnn = cnn(x_cnn)
    print(f"CNN: 输入 {tuple(x_cnn.shape)} → 输出 {tuple(out_cnn.shape)}")

    # 特征图
    fmap = cnn.get_feature_maps(x_cnn)
    print(f"  conv1 特征图: {tuple(fmap['conv1'].shape)}")
    print(f"  conv2 特征图: {tuple(fmap['conv2'].shape)}")
    print_model_summary(cnn)

    # 测试 RNN
    print("-" * 40)
    rnn = TorchRNNClassifier(input_dim=28, hidden_dim=64, num_layers=2, output_dim=10)
    x_rnn = torch.randn(4, 28, 28)  # 把每行当作一个时间步
    out_rnn = rnn(x_rnn)
    print(f"RNN: 输入 {tuple(x_rnn.shape)} → 输出 {tuple(out_rnn.shape)}")
    print_model_summary(rnn)

    # 测试 LSTM
    print("-" * 40)
    lstm = TorchLSTMClassifier(
        input_dim=28, hidden_dim=64, num_layers=2, output_dim=10, bidirectional=True
    )
    out_lstm = lstm(x_rnn)
    print(f"LSTM(双向): 输入 {tuple(x_rnn.shape)} → 输出 {tuple(out_lstm.shape)}")
    print_model_summary(lstm)

    # 测试 CNN-LSTM
    print("-" * 40)
    cnn_lstm = TorchCNNLSTMClassifier(in_channels=3, num_classes=10, lstm_hidden=64)
    x_img = torch.randn(4, 3, 32, 32)
    out_cnn_lstm = cnn_lstm(x_img)
    print(f"CNN-LSTM: 输入 {tuple(x_img.shape)} → 输出 {tuple(out_cnn_lstm.shape)}")
    print_model_summary(cnn_lstm)
