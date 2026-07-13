"""
手写卷积神经网络模块
====================
纯 NumPy 实现的卷积层、最大池化层和展平层，用于教学演示。
所有实现均包含完整的前向传播与反向传播，支持与 PyTorch 对比验证。
"""

import numpy as np
from typing import Tuple, Optional


class NumpyConv2D:
    """
    纯 NumPy 实现的二维卷积层（im2col 向量化版本）。

    数学原理:
        卷积操作可以表示为矩阵乘法:
            Y = X_col @ W^T + b
        其中 X_col 是通过 im2col 将输入特征图的每个滑窗展开为行向量构成的矩阵，
        W 是形状为 (out_channels, in_channels * kH * kW) 的权重矩阵。

    参数:
        in_channels:  输入通道数
        out_channels: 输出通道数
        kernel_size:  卷积核大小（正方形）
        stride:       滑动步长
        padding:      零填充大小
        init_method:  权重初始化方法，'he' 或 'xavier'
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 0,
        init_method: str = "he",
    ) -> None:
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        # 权重形状: (out_channels, in_channels, kH, kW)
        fan_in = in_channels * kernel_size * kernel_size
        fan_out = out_channels * kernel_size * kernel_size

        if init_method == "he":
            # He 初始化：适用于 ReLU 激活
            std = np.sqrt(2.0 / fan_in)
        elif init_method == "xavier":
            # Xavier 初始化：适用于 Sigmoid/Tanh
            std = np.sqrt(2.0 / (fan_in + fan_out))
        else:
            raise ValueError(f"不支持的初始化方法: {init_method}，可选 'he' 或 'xavier'")

        self.W = np.random.randn(out_channels, in_channels, kernel_size, kernel_size) * std
        self.b = np.zeros((1, out_channels, 1, 1))

        # 梯度
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

        # 缓存（用于反向传播）
        self._cache = None

    def output_shape(self, input_shape: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        """
        计算输出特征图尺寸。

        公式:
            H_out = (H_in + 2 * padding - kernel_size) // stride + 1
            W_out = (W_in + 2 * padding - kernel_size) // stride + 1

        参数:
            input_shape: (batch, channels, height, width)

        返回:
            (batch, out_channels, H_out, W_out)
        """
        _, _, H, W = input_shape
        H_out = (H + 2 * self.padding - self.kernel_size) // self.stride + 1
        W_out = (W + 2 * self.padding - self.kernel_size) // self.stride + 1
        return (input_shape[0], self.out_channels, H_out, W_out)

    def _im2col(self, x: np.ndarray) -> np.ndarray:
        """
        将输入特征图按滑窗展开为列矩阵（im2col）。

        输入:  (batch, in_channels, H, W)
        输出:  (batch * out_h * out_w, in_channels * kH * kW)

        每个滑窗展平为一行，所有滑窗堆叠为一个大矩阵，方便矩阵乘法。
        """
        B, C, H, W = x.shape
        k = self.kernel_size
        s = self.stride
        p = self.padding

        # 填充
        if p > 0:
            x_padded = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)), mode="constant")
        else:
            x_padded = x

        H_pad, W_pad = x_padded.shape[2], x_padded.shape[3]
        out_h = (H_pad - k) // s + 1
        out_w = (W_pad - k) // s + 1

        # 利用 stride tricks 高效提取所有滑窗
        # 结果形状: (B, out_h, out_w, C, k, k)
        col = np.zeros((B, out_h, out_w, C, k, k), dtype=x.dtype)
        for i in range(k):
            i_max = i + s * out_h
            for j in range(k):
                j_max = j + s * out_w
                col[:, :, :, :, i, j] = x_padded[:, :, i:i_max:s, j:j_max:s].transpose(0, 2, 3, 1)

        # 展平: (B * out_h * out_w, C * k * k)
        col = col.reshape(B * out_h * out_w, C * k * k)
        return col, out_h, out_w

    def _col2im(self, col: np.ndarray, x_shape: Tuple[int, ...], out_h: int, out_w: int) -> np.ndarray:
        """
        im2col 的逆操作：将列矩阵梯度累加回输入形状。

        参数:
            col:      (B * out_h * out_w, C * k * k) 的梯度矩阵
            x_shape:  原始输入形状 (B, C, H, W)
            out_h:    输出高度
            out_w:    输出宽度

        返回:
            与原始输入相同形状的梯度数组
        """
        B, C, H, W = x_shape
        k = self.kernel_size
        s = self.stride
        p = self.padding

        H_pad = H + 2 * p
        W_pad = W + 2 * p
        x_padded_grad = np.zeros((B, C, H_pad, W_pad), dtype=col.dtype)

        # 恢复为 (B, out_h, out_w, C, k, k)
        col_reshaped = col.reshape(B, out_h, out_w, C, k, k)

        for i in range(k):
            i_max = i + s * out_h
            for j in range(k):
                j_max = j + s * out_w
                # col_reshaped[:, :, :, :, i, j] 形状 (B, out_h, out_w, C)
                # 需要累加到 x_padded_grad[:, :, i:i_max:s, j:j_max:s]
                x_padded_grad[:, :, i:i_max:s, j:j_max:s] += col_reshaped[:, :, :, :, i, j].transpose(0, 3, 1, 2)

        # 去掉填充
        if p > 0:
            return x_padded_grad[:, :, p:-p, p:-p]
        return x_padded_grad

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        前向传播。

        计算过程:
            1. 对输入 x 做 im2col 展开
            2. 将权重 W 展平为 (out_channels, in_channels * kH * kW)
            3. 矩阵乘法: Y_col = X_col @ W_flat^T + b
            4. 将 Y_col 重塑为 (B, out_channels, out_h, out_w)

        参数:
            x: 输入特征图，形状 (batch, in_channels, height, width)

        返回:
            输出特征图，形状 (batch, out_channels, out_h, out_w)
        """
        B, C, H, W = x.shape
        self._x_shape = x.shape

        # im2col 展开
        X_col, out_h, out_w = self._im2col(x)  # (B*out_h*out_w, C*k*k)

        # 权重展平: (out_channels, C*k*k)
        W_flat = self.W.reshape(self.out_channels, -1)

        # 矩阵乘法 + 偏置
        # Y_col: (B*out_h*out_w, out_channels)
        Y_col = X_col @ W_flat.T + self.b.reshape(1, -1)

        # 重塑为 (B, out_h, out_w, out_channels) → (B, out_channels, out_h, out_w)
        out = Y_col.reshape(B, out_h, out_w, self.out_channels).transpose(0, 3, 1, 2)

        # 缓存中间变量，用于反向传播
        self._cache = {
            "X_col": X_col,
            "out_h": out_h,
            "out_w": out_w,
        }
        return out

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        反向传播。

        梯度推导:
            Y_col = X_col @ W_flat^T + b
            dL/dW_flat = grad_Y_col^T @ X_col        (权重梯度)
            dL/db      = sum(grad_Y_col, axis=0)       (偏置梯度)
            dL/dX_col  = grad_Y_col @ W_flat           (输入梯度，再通过 col2im 还原)

        参数:
            grad_output: 上游梯度，形状 (batch, out_channels, out_h, out_w)

        返回:
            grad_input: 输入梯度，形状 (batch, in_channels, H, W)
        """
        cache = self._cache
        X_col = cache["X_col"]
        out_h = cache["out_h"]
        out_w = cache["out_w"]
        B = grad_output.shape[0]

        # 将 grad_output 从 (B, out_channels, out_h, out_w) 变为 (B*out_h*out_w, out_channels)
        grad_Y_col = grad_output.transpose(0, 2, 3, 1).reshape(-1, self.out_channels)

        # 权重梯度: dW_flat = grad_Y_col^T @ X_col → (out_channels, C*k*k)
        W_flat = self.W.reshape(self.out_channels, -1)
        dW_flat = grad_Y_col.T @ X_col
        self.dW = dW_flat.reshape(self.W.shape)

        # 偏置梯度: db = sum(grad_Y_col, axis=0)
        self.db = grad_Y_col.sum(axis=0).reshape(1, self.out_channels, 1, 1)

        # 输入梯度: dX_col = grad_Y_col @ W_flat → (B*out_h*out_w, C*k*k)
        dX_col = grad_Y_col @ W_flat

        # col2im 还原到原始输入形状
        grad_input = self._col2im(dX_col, self._x_shape, out_h, out_w)
        return grad_input

    def update(self, lr: float) -> None:
        """
        SGD 参数更新。

        公式:
            W = W - lr * dW
            b = b - lr * db

        参数:
            lr: 学习率
        """
        self.W -= lr * self.dW
        self.b -= lr * self.db

    def verify_with_pytorch(self, x: np.ndarray, atol: float = 1e-5) -> None:
        """
        与 PyTorch nn.Conv2d 对比，验证前向传播实现的正确性。

        使用相同的权重和偏置分别通过手写实现和 PyTorch 计算，对比输出差异。

        参数:
            x:    测试输入，形状 (batch, in_channels, H, W)
            atol: 允许的绝对误差阈值
        """
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            print("[验证] PyTorch 未安装，跳过验证。")
            return

        # 创建 PyTorch 卷积层，使用相同权重
        torch_conv = nn.Conv2d(
            self.in_channels,
            self.out_channels,
            self.kernel_size,
            stride=self.stride,
            padding=self.padding,
        )
        torch_conv.weight.data = torch.FloatTensor(self.W)
        torch_conv.bias.data = torch.FloatTensor(self.b.flatten())

        # 手写前向
        out_numpy = self.forward(x)

        # PyTorch 前向
        x_tensor = torch.FloatTensor(x)
        out_torch = torch_conv(x_tensor).detach().numpy()

        # 对比
        max_diff = np.max(np.abs(out_numpy - out_torch))
        mean_diff = np.mean(np.abs(out_numpy - out_torch))
        passed = max_diff < atol

        print(f"[NumpyConv2D 验证]")
        print(f"  手写输出 shape: {out_numpy.shape}")
        print(f"  PyTorch 输出 shape: {out_torch.shape}")
        print(f"  最大差异: {max_diff:.2e}")
        print(f"  平均差异: {mean_diff:.2e}")
        print(f"  结果: {'✓ 通过' if passed else '✗ 失败'}")


class NumpyMaxPool2D:
    """
    纯 NumPy 实现的最大池化层。

    原理:
        在每个池化窗口中取最大值，反向传播时梯度只流向最大值所在位置，
        其他位置梯度为零（最大值掩码）。

    参数:
        pool_size: 池化窗口大小
        stride:    池化步长（默认等于 pool_size）
    """

    def __init__(self, pool_size: int = 2, stride: int = 2) -> None:
        self.pool_size = pool_size
        self.stride = stride
        self._cache = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        最大池化前向传播。

        参数:
            x: 输入特征图，形状 (batch, channels, H, W)

        返回:
            池化后的特征图，形状 (batch, channels, H_out, W_out)
        """
        B, C, H, W = x.shape
        p = self.pool_size
        s = self.stride

        out_h = (H - p) // s + 1
        out_w = (W - p) // s + 1

        # 记录最大值位置（掩码），用于反向传播
        mask = np.zeros((B, C, out_h, out_w, p * p), dtype=x.dtype)
        out = np.zeros((B, C, out_h, out_w), dtype=x.dtype)

        for i in range(out_h):
            for j in range(out_w):
                # 提取池化窗口: (B, C, p, p)
                window = x[:, :, i * s:i * s + p, j * s:j * s + p]
                # 展平窗口: (B, C, p*p)
                window_flat = window.reshape(B, C, -1)
                # 找最大值索引
                max_idx = np.argmax(window_flat, axis=2)  # (B, C)
                out[:, :, i, j] = np.take_along_axis(window_flat, max_idx[:, :, np.newaxis], axis=2).squeeze(-1)
                # 构建 one-hot 掩码
                b_idx, c_idx = np.meshgrid(range(B), range(C), indexing="ij")
                mask[:, :, i, j, :][b_idx, c_idx, max_idx] = 1.0

        self._cache = {"x_shape": x.shape, "mask": mask, "out_h": out_h, "out_w": out_w}
        return out

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        最大池化反向传播：梯度只流向最大值所在位置。

        参数:
            grad_output: 上游梯度，形状 (batch, channels, out_h, out_w)

        返回:
            grad_input: 输入梯度，形状 (batch, channels, H, W)
        """
        cache = self._cache
        B, C, H, W = cache["x_shape"]
        mask = cache["mask"]
        out_h = cache["out_h"]
        out_w = cache["out_w"]
        p = self.pool_size
        s = self.stride

        grad_input = np.zeros((B, C, H, W), dtype=grad_output.dtype)

        for i in range(out_h):
            for j in range(out_w):
                # mask[:, :, i, j, :] 形状 (B, C, p*p)
                # grad_output[:, :, i, j] 形状 (B, C)，需扩展到 (B, C, p*p)
                g = grad_output[:, :, i, j][:, :, np.newaxis]  # (B, C, 1)
                grad_window = mask[:, :, i, j, :] * g          # (B, C, p*p)
                grad_window = grad_window.reshape(B, C, p, p)
                grad_input[:, :, i * s:i * s + p, j * s:j * s + p] += grad_window

        return grad_input


class NumpyFlatten:
    """
    展平层：将 (B, C, H, W) 展平为 (B, C*H*W)，反向传播时恢复原始形状。

    通常用于卷积层与全连接层之间的过渡。
    """

    def __init__(self) -> None:
        self._original_shape = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        前向传播：将特征图展平。

        参数:
            x: 输入，形状 (B, C, H, W)

        返回:
            展平后的数组，形状 (B, C*H*W)
        """
        self._original_shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        反向传播：将梯度恢复为原始形状。

        参数:
            grad_output: 上游梯度，形状 (B, C*H*W)

        返回:
            恢复形状后的梯度，形状 (B, C, H, W)
        """
        return grad_output.reshape(self._original_shape)


if __name__ == "__main__":
    print("=" * 60)
    print("手写卷积层测试")
    print("=" * 60)

    # 创建卷积层
    conv = NumpyConv2D(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1)
    print(f"卷积层: in=3, out=16, k=3, s=1, p=1")

    # 随机输入
    x = np.random.randn(2, 3, 8, 8).astype(np.float32)
    print(f"输入 shape: {x.shape}")

    # 前向传播
    out = conv.forward(x)
    print(f"输出 shape: {out.shape}")
    print(f"输出范围: [{out.min():.4f}, {out.max():.4f}]")

    # 验证输出尺寸公式
    expected_shape = conv.output_shape(x.shape)
    assert out.shape == expected_shape, f"形状不匹配: {out.shape} vs {expected_shape}"
    print(f"输出尺寸公式验证: ✓ {expected_shape}")

    # 与 PyTorch 对比验证
    print()
    conv.verify_with_pytorch(x)

    # 测试最大池化
    print()
    print("=" * 60)
    print("最大池化层测试")
    print("=" * 60)
    pool = NumpyMaxPool2D(pool_size=2, stride=2)
    pool_out = pool.forward(out)
    print(f"池化输入 shape: {out.shape}")
    print(f"池化输出 shape: {pool_out.shape}")

    # 测试反向传播
    grad = np.random.randn(*pool_out.shape).astype(np.float32)
    grad_pool = pool.backward(grad)
    print(f"池化梯度 shape: {grad_pool.shape}")

    # 测试展平
    print()
    print("=" * 60)
    print("展平层测试")
    print("=" * 60)
    flatten = NumpyFlatten()
    flat = flatten.forward(pool_out)
    print(f"展平输入 shape: {pool_out.shape}")
    print(f"展平输出 shape: {flat.shape}")
    grad_flat = flatten.backward(np.random.randn(*flat.shape).astype(np.float32))
    print(f"展平梯度 shape: {grad_flat.shape}")
    assert grad_flat.shape == pool_out.shape, "展平层反向传播形状错误"
    print("展平层反向传播形状验证: ✓")
