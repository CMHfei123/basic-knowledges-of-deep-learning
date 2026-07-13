"""
纯 NumPy 手写神经网络实现
==========================
教学用途：从零理解神经网络的前向传播、反向传播、参数更新。

本模块不依赖任何深度学习框架，仅使用 NumPy 实现完整的神经网络训练流程。
适合初学者阅读和理解深度学习的底层原理。

包含组件：
- NumpyActivation: 激活函数集合（Sigmoid, ReLU, GELU, Swish, Tanh）
- NumpyLoss: 损失函数集合（MSE, Cross-Entropy, Binary Cross-Entropy）
- NumpyLayer: 全连接层（含多种权重初始化方法）
- NumpyBatchNorm: 批归一化层
- NumpyDropout: Dropout 正则化层
- NumpyNetwork: 网络主体（组合各层，提供完整的训练接口）
- NumpyOptimizer: 优化器集合（SGD, Momentum, Adam, AdamW）
- NumpyLRScheduler: 学习率调度器（Cosine Annealing, ReduceOnPlateau）
"""

import numpy as np
from typing import Optional, Dict, Any, Tuple, List, Union


# ============================================================================
# 1. NumpyActivation — 激活函数集合
# ============================================================================

class NumpyActivation:
    """
    激活函数集合，提供常用激活函数及其导数。

    激活函数为神经网络引入非线性，使得网络能够拟合复杂的函数映射。
    每个激活函数都配有对应的导数函数，用于反向传播中的梯度计算。
    """

    @staticmethod
    def sigmoid(x: np.ndarray) -> np.ndarray:
        """
        Sigmoid 激活函数。
        公式: $\\sigma(x) = \\frac{1}{1 + e^{-x}}$
        值域: (0, 1)，常用于二分类的输出层。

        参数:
            x: 输入数组。
        返回:
            经过 sigmoid 变换后的数组。
        """
        # 数值稳定：对正负值分别处理，避免 exp 溢出
        result = np.zeros_like(x, dtype=np.float64)
        pos_mask = x >= 0
        neg_mask = ~pos_mask
        # 对于 x >= 0: 1 / (1 + exp(-x))
        result[pos_mask] = 1.0 / (1.0 + np.exp(-x[pos_mask]))
        # 对于 x < 0: exp(x) / (1 + exp(x))
        exp_x = np.exp(x[neg_mask])
        result[neg_mask] = exp_x / (1.0 + exp_x)
        return result

    @staticmethod
    def sigmoid_derivative(x: np.ndarray) -> np.ndarray:
        """
        Sigmoid 导数。
        公式: $\\sigma'(x) = \\sigma(x) \\cdot (1 - \\sigma(x))$

        参数:
            x: 输入数组。
        返回:
            sigmoid 在 x 处的导数值。
        """
        s = NumpyActivation.sigmoid(x)
        return s * (1.0 - s)

    @staticmethod
    def relu(x: np.ndarray) -> np.ndarray:
        """
        ReLU（Rectified Linear Unit）激活函数。
        公式: $f(x) = \\max(0, x)$
        当前最主流的激活函数，计算高效且缓解梯度消失问题。

        参数:
            x: 输入数组。
        返回:
            经过 ReLU 变换后的数组。
        """
        return np.maximum(0, x)

    @staticmethod
    def relu_derivative(x: np.ndarray) -> np.ndarray:
        """
        ReLU 导数。
        公式:
        $f'(x) = \\begin{cases} 1 & x > 0 \\\\ 0 & x \\leq 0 \\end{cases}$

        参数:
            x: 输入数组。
        返回:
            ReLU 在 x 处的导数值。
        """
        return (x > 0).astype(np.float64)

    @staticmethod
    def gelu(x: np.ndarray) -> np.ndarray:
        """
        GELU（Gaussian Error Linear Unit）激活函数。
        近似公式: $f(x) \\approx 0.5x \\cdot (1 + \\tanh(\\sqrt{2/\\pi}(x + 0.044715x^3)))$
        广泛用于 Transformer 架构（BERT, GPT 等）。

        参数:
            x: 输入数组。
        返回:
            经过 GELU 变换后的数组。
        """
        # 使用 tanh 近似版本，计算效率更高
        c = np.sqrt(2.0 / np.pi)  # ≈ 0.7979
        return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x ** 3)))

    @staticmethod
    def gelu_derivative(x: np.ndarray) -> np.ndarray:
        """
        GELU 导数（近似版本的导数）。
        令 $u = \\sqrt{2/\\pi}(x + 0.044715x^3)$，则：
        $f'(x) = 0.5(1 + \\tanh(u)) + 0.5x \\cdot (1 - \\tanh^2(u)) \\cdot u'$
        其中 $u' = \\sqrt{2/\\pi}(1 + 3 \\cdot 0.044715 \\cdot x^2)$

        参数:
            x: 输入数组。
        返回:
            GELU 在 x 处的导数值。
        """
        c = np.sqrt(2.0 / np.pi)
        inner = c * (x + 0.044715 * x ** 3)
        tanh_inner = np.tanh(inner)
        # u 对 x 的导数
        inner_grad = c * (1.0 + 3.0 * 0.044715 * x ** 2)
        # 完整导数
        return 0.5 * (1.0 + tanh_inner) + 0.5 * x * (1.0 - tanh_inner ** 2) * inner_grad

    @staticmethod
    def swish(x: np.ndarray) -> np.ndarray:
        """
        Swish 激活函数（Google Brain 提出）。
        公式: $f(x) = x \\cdot \\sigma(x)$
        平滑且非单调，在某些任务上优于 ReLU。

        参数:
            x: 输入数组。
        返回:
            经过 Swish 变换后的数组。
        """
        return x * NumpyActivation.sigmoid(x)

    @staticmethod
    def swish_derivative(x: np.ndarray) -> np.ndarray:
        """
        Swish 导数。
        公式: $f'(x) = \\sigma(x) + x \\cdot \\sigma(x)(1 - \\sigma(x))$
        即 $f'(x) = f(x) + \\sigma(x)(1 - f(x))$

        参数:
            x: 输入数组。
        返回:
            Swish 在 x 处的导数值。
        """
        sig = NumpyActivation.sigmoid(x)
        swish_val = x * sig
        return swish_val + sig * (1.0 - swish_val)

    @staticmethod
    def tanh(x: np.ndarray) -> np.ndarray:
        """
        Tanh 激活函数。
        公式: $f(x) = \\tanh(x) = \\frac{e^x - e^{-x}}{e^x + e^{-x}}$
        值域: (-1, 1)，零中心化。

        参数:
            x: 输入数组。
        返回:
            经过 tanh 变换后的数组。
        """
        return np.tanh(x)

    @staticmethod
    def tanh_derivative(x: np.ndarray) -> np.ndarray:
        """
        Tanh 导数。
        公式: $f'(x) = 1 - \\tanh^2(x)$

        参数:
            x: 输入数组。
        返回:
            tanh 在 x 处的导数值。
        """
        return 1.0 - np.tanh(x) ** 2

    @staticmethod
    def softmax(x: np.ndarray) -> np.ndarray:
        """
        Softmax 函数（多分类输出层使用）。
        公式: $\\text{softmax}(x_i) = \\frac{e^{x_i - \\max(x)}}{\\sum_j e^{x_j - \\max(x)}}$
        减去最大值是为了数值稳定性，防止 exp 溢出。

        参数:
            x: 输入数组，形状为 (batch_size, num_classes)。
        返回:
            softmax 概率分布，形状同输入。
        """
        # 减去最大值以保证数值稳定性
        x_shifted = x - np.max(x, axis=1, keepdims=True)
        exp_x = np.exp(x_shifted)
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

    @staticmethod
    def get(name: str) -> Tuple:
        """
        激活函数工厂方法，根据名称返回对应的 (激活函数, 导数函数) 元组。

        参数:
            name: 激活函数名称，可选: 'sigmoid', 'relu', 'gelu', 'swish', 'tanh', 'none'。
        返回:
            (activation_fn, derivative_fn) 元组。
        异常:
            ValueError: 当名称不在支持列表中时抛出。
        """
        name = name.lower().strip()
        activations = {
            'sigmoid': (NumpyActivation.sigmoid, NumpyActivation.sigmoid_derivative),
            'relu': (NumpyActivation.relu, NumpyActivation.relu_derivative),
            'gelu': (NumpyActivation.gelu, NumpyActivation.gelu_derivative),
            'swish': (NumpyActivation.swish, NumpyActivation.swish_derivative),
            'tanh': (NumpyActivation.tanh, NumpyActivation.tanh_derivative),
            'none': (lambda x: x, lambda x: np.ones_like(x)),
        }
        if name not in activations:
            raise ValueError(
                f"不支持的激活函数: '{name}'。\n"
                f"可选: {list(activations.keys())}"
            )
        return activations[name]


# ============================================================================
# 2. NumpyLoss — 损失函数集合
# ============================================================================

class NumpyLoss:
    """
    损失函数集合，提供常用的损失函数及其导数。

    损失函数衡量模型预测值与真实标签之间的差距，
    是反向传播的起点——梯度从损失函数开始逐层回传。
    """

    # 数值稳定性常量，防止 log(0)
    _EPS = 1e-7

    @staticmethod
    def mse(y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """
        均方误差（Mean Squared Error），用于回归任务。
        公式: $\\text{MSE} = \\frac{1}{n}\\sum_{i=1}^{n}(y_{pred} - y_{true})^2$

        参数:
            y_pred: 预测值。
            y_true: 真实值。
        返回:
            MSE 损失值（标量）。
        """
        return float(np.mean((y_pred - y_true) ** 2))

    @staticmethod
    def mse_derivative(y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        """
        MSE 对预测值的导数。
        公式: $\\frac{\\partial \\text{MSE}}{\\partial y_{pred}} = \\frac{2}{n}(y_{pred} - y_{true})$

        参数:
            y_pred: 预测值。
            y_true: 真实值。
        返回:
            梯度数组，形状同 y_pred。
        """
        n = y_pred.shape[0]
        return 2.0 * (y_pred - y_true) / n

    @staticmethod
    def cross_entropy(y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """
        多分类交叉熵损失（Categorical Cross-Entropy）。
        公式: $\\text{CE} = -\\frac{1}{n}\\sum_{i=1}^{n}\\log(p_{i, y_i})$
        其中 $p_{i, y_i}$ 是第 i 个样本在真实类别上的预测概率。

        参数:
            y_pred: 预测概率，形状为 (batch_size, num_classes)，应经过 softmax。
            y_true: 真实标签，形状为 (batch_size,)，值为整数类别索引。
        返回:
            交叉熵损失值（标量）。
        """
        n = y_pred.shape[0]
        # clip 防止 log(0)
        y_pred_clipped = np.clip(y_pred, NumpyLoss._EPS, 1.0 - NumpyLoss._EPS)
        # 取出每个样本在真实类别上的概率
        correct_probs = y_pred_clipped[np.arange(n), y_true.astype(int)]
        return float(-np.mean(np.log(correct_probs)))

    @staticmethod
    def cross_entropy_derivative(y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        """
        交叉熵损失对 softmax 输入的导数（softmax + CE 联合梯度）。
        公式: $\\frac{\\partial L}{\\partial z} = p - e_y$
        其中 $p$ 是 softmax 输出，$e_y$ 是真实标签的 one-hot 编码。
        这是一个简洁的结果——softmax 和交叉熵组合后梯度非常简单。

        参数:
            y_pred: softmax 输出概率，形状为 (batch_size, num_classes)。
            y_true: 真实标签，形状为 (batch_size,)。
        返回:
            梯度数组，形状同 y_pred。
        """
        n = y_pred.shape[0]
        grad = y_pred.copy()
        grad[np.arange(n), y_true.astype(int)] -= 1.0
        return grad / n

    @staticmethod
    def binary_cross_entropy(y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """
        二分类交叉熵损失（Binary Cross-Entropy）。
        公式: $\\text{BCE} = -\\frac{1}{n}\\sum[y \\cdot \\log(p) + (1-y) \\cdot \\log(1-p)]$

        参数:
            y_pred: 预测概率，形状为 (batch_size,) 或 (batch_size, 1)。
            y_true: 真实标签（0 或 1），形状同 y_pred。
        返回:
            BCE 损失值（标量）。
        """
        y_pred = y_pred.flatten()
        y_true = y_true.flatten()
        # clip 防止 log(0)
        y_pred_clipped = np.clip(y_pred, NumpyLoss._EPS, 1.0 - NumpyLoss._EPS)
        loss = -np.mean(
            y_true * np.log(y_pred_clipped) + (1.0 - y_true) * np.log(1.0 - y_pred_clipped)
        )
        return float(loss)

    @staticmethod
    def binary_cross_entropy_derivative(
        y_pred: np.ndarray, y_true: np.ndarray
    ) -> np.ndarray:
        """
        BCE 对预测值的导数。
        公式: $\\frac{\\partial L}{\\partial p} = \\frac{-y + p}{p(1-p) \\cdot n}$
        实际使用时，如果输出层使用 sigmoid，通常合并 sigmoid + BCE 的梯度。

        参数:
            y_pred: 预测概率。
            y_true: 真实标签。
        返回:
            梯度数组。
        """
        y_pred = y_pred.flatten()
        y_true = y_true.flatten()
        y_pred_clipped = np.clip(y_pred, NumpyLoss._EPS, 1.0 - NumpyLoss._EPS)
        n = y_pred.shape[0]
        grad = (-y_true + y_pred_clipped) / (
            y_pred_clipped * (1.0 - y_pred_clipped) * n
        )
        return grad.reshape(-1, 1)


# ============================================================================
# 3. NumpyLayer — 全连接层
# ============================================================================

class NumpyLayer:
    """
    全连接层（Dense Layer），神经网络的基本构建单元。

    前向传播: $z = Wx + b$, $a = \\sigma(z)$
    其中 $W$ 是权重矩阵，$b$ 是偏置，$\\sigma$ 是激活函数。

    反向传播使用链式法则计算 $\\frac{\\partial L}{\\partial W}$ 和 $\\frac{\\partial L}{\\partial b}$。
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        activation: str = 'relu',
        init_method: str = 'xavier',
    ) -> None:
        """
        初始化全连接层。

        参数:
            input_dim: 输入维度。
            output_dim: 输出维度（神经元数量）。
            activation: 激活函数名称（'relu', 'sigmoid', 'gelu', 'swish', 'tanh', 'none'）。
            init_method: 权重初始化方法，可选 'xavier', 'he', 'zeros', 'random'。
        """
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.activation_name = activation

        # 获取激活函数和导数函数
        self.activation_fn, self.activation_deriv_fn = NumpyActivation.get(activation)

        # 初始化权重 W 和偏置 b
        self.W = self._init_weights(input_dim, output_dim, init_method)
        self.b = np.zeros((1, output_dim), dtype=np.float64)

        # 梯度缓存
        self.dW: np.ndarray = np.zeros_like(self.W)
        self.db: np.ndarray = np.zeros_like(self.b)

        # 前向传播缓存（用于反向传播）
        self.input_cache: Optional[np.ndarray] = None
        self.z_cache: Optional[np.ndarray] = None  # 线性变换结果 z = Wx + b

    def _init_weights(
        self, in_dim: int, out_dim: int, method: str
    ) -> np.ndarray:
        """
        权重初始化方法。合适的初始化能加速收敛并避免梯度消失/爆炸。

        参数:
            in_dim: 输入维度。
            out_dim: 输出维度。
            method: 初始化方法名称。
        返回:
            初始化后的权重矩阵。
        """
        if method == 'xavier':
            # Xavier/Glorot 初始化: 保持各层方差一致
            # 公式: $W \\sim U\\left[-\\sqrt{\\frac{6}{n_{in}+n_{out}}}, \\sqrt{\\frac{6}{n_{in}+n_{out}}}\\right]$
            limit = np.sqrt(6.0 / (in_dim + out_dim))
            return np.random.uniform(-limit, limit, (in_dim, out_dim))

        elif method == 'he':
            # He/Kaiming 初始化: 适合 ReLU 系列激活函数
            # 公式: $W \\sim N\\left(0, \\sqrt{\\frac{2}{n_{in}}}\\right)$
            std = np.sqrt(2.0 / in_dim)
            return np.random.randn(in_dim, out_dim) * std

        elif method == 'zeros':
            # 全零初始化（不推荐，会导致对称问题，仅用于调试）
            return np.zeros((in_dim, out_dim), dtype=np.float64)

        elif method == 'random':
            # 小随机数初始化
            return np.random.randn(in_dim, out_dim) * 0.01

        else:
            raise ValueError(
                f"不支持的初始化方法: '{method}'。可选: 'xavier', 'he', 'zeros', 'random'"
            )

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        前向传播：计算线性变换 + 激活函数。
        $z = xW + b$
        $a = \\sigma(z)$

        参数:
            x: 输入数据，形状为 (batch_size, input_dim)。
        返回:
            激活后的输出，形状为 (batch_size, output_dim)。
        """
        self.input_cache = x
        # 线性变换: z = xW + b
        self.z_cache = x @ self.W + self.b
        # 非线性激活: a = σ(z)
        output = self.activation_fn(self.z_cache)
        return output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        反向传播：计算本层的梯度并传递梯度给前一层。

        链式法则：
        - $\\frac{\\partial L}{\\partial z} = \\frac{\\partial L}{\\partial a} \\cdot \\sigma'(z)$
        - $\\frac{\\partial L}{\\partial W} = x^T \\cdot \\frac{\\partial L}{\\partial z}$
        - $\\frac{\\partial L}{\\partial b} = \\sum \\frac{\\partial L}{\\partial z}$
        - $\\frac{\\partial L}{\\partial x} = \\frac{\\partial L}{\\partial z} \\cdot W^T$

        参数:
            grad_output: 来自上一层（靠近输出侧）的梯度，形状为 (batch_size, output_dim)。
        返回:
            传递给下一层（靠近输入侧）的梯度，形状为 (batch_size, input_dim)。
        """
        batch_size = self.input_cache.shape[0]

        # 通过激活函数的导数: dz = da * σ'(z)
        dz = grad_output * self.activation_deriv_fn(self.z_cache)

        # 权重梯度: dW = x^T · dz
        self.dW = self.input_cache.T @ dz

        # 偏置梯度: db = Σ(dz) 沿 batch 维度求和
        self.db = np.sum(dz, axis=0, keepdims=True)

        # 传递给前一层的梯度: dx = dz · W^T
        grad_input = dz @ self.W.T

        return grad_input

    def update(self, lr: float, optimizer_state: Optional[Dict] = None) -> Optional[Dict]:
        """
        使用梯度下降更新参数。
        $W = W - \\eta \\cdot \\frac{\\partial L}{\\partial W}$
        $b = b - \\eta \\cdot \\frac{\\partial L}{\\partial b}$

        参数:
            lr: 学习率 η。
            optimizer_state: 优化器状态（用于 Adam 等高级优化器）。
        返回:
            更新后的优化器状态（如果使用高级优化器）。
        """
        if optimizer_state is not None and 'type' in optimizer_state:
            # 使用高级优化器
            return self._update_with_optimizer(lr, optimizer_state)
        else:
            # 基础 SGD 更新
            self.W -= lr * self.dW
            self.b -= lr * self.db
            return None

    def _update_with_optimizer(
        self, lr: float, state: Dict
    ) -> Dict:
        """使用高级优化器更新参数（内部方法）。"""
        opt_type = state.get('type', 'sgd')
        params = [self.W, self.b]
        grads = [self.dW, self.db]

        if opt_type == 'momentum':
            new_state = NumpyOptimizer.momentum(
                params, grads, lr, state, state.get('beta', 0.9)
            )
            self.W, self.b = new_state['params']
            return new_state

        elif opt_type == 'adam':
            new_state = NumpyOptimizer.adam(
                params, grads, lr, state,
                state.get('beta1', 0.9), state.get('beta2', 0.999),
                state.get('eps', 1e-8)
            )
            self.W, self.b = new_state['params']
            return new_state

        elif opt_type == 'adamw':
            new_state = NumpyOptimizer.adamw(
                params, grads, lr, state,
                state.get('beta1', 0.9), state.get('beta2', 0.999),
                state.get('eps', 1e-8), state.get('weight_decay', 0.01)
            )
            self.W, self.b = new_state['params']
            return new_state

        else:
            # 默认 SGD
            self.W -= lr * self.dW
            self.b -= lr * self.db
            return state


# ============================================================================
# 4. NumpyBatchNorm — 批归一化层
# ============================================================================

class NumpyBatchNorm:
    """
    批归一化层（Batch Normalization）。

    作用：对每个 batch 的输入进行归一化，使得中间层的输入分布更加稳定。
    - 加速训练：允许使用更大的学习率
    - 正则化效果：batch 内的统计噪声提供轻微正则化
    - 降低对初始化的敏感度

    训练时使用当前 batch 的均值和方差进行归一化；
    推理时使用训练过程中累积的移动平均均值和方差。
    """

    def __init__(self, dim: int, momentum: float = 0.1, eps: float = 1e-5) -> None:
        """
        初始化批归一化层。

        参数:
            dim: 归一化的特征维度。
            momentum: 移动平均的动量系数（0~1），控制历史统计的更新速度。
            eps: 数值稳定性常量，防止除零。
        """
        self.dim = dim
        self.momentum = momentum
        self.eps = eps

        # 可学习参数: 缩放因子 γ 和偏移量 β
        # 归一化后: $\\hat{x} = \\frac{x - \\mu}{\\sqrt{\\sigma^2 + \\epsilon}}$
        # 输出: $y = \\gamma \\hat{x} + \\beta$
        self.gamma = np.ones((1, dim), dtype=np.float64)
        self.beta = np.zeros((1, dim), dtype=np.float64)

        # 移动平均统计量（推理时使用）
        self.running_mean = np.zeros((1, dim), dtype=np.float64)
        self.running_var = np.ones((1, dim), dtype=np.float64)

        # 梯度缓存
        self.dgamma: np.ndarray = np.zeros_like(self.gamma)
        self.dbeta: np.ndarray = np.zeros_like(self.beta)

        # 前向传播缓存
        self.input_cache: Optional[np.ndarray] = None
        self.x_norm_cache: Optional[np.ndarray] = None
        self.mean_cache: Optional[np.ndarray] = None
        self.var_cache: Optional[np.ndarray] = None
        self.std_inv_cache: Optional[np.ndarray] = None

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        """
        批归一化前向传播。

        训练模式:
        1. 计算当前 batch 的均值: $\\mu_B = \\frac{1}{m}\\sum x_i$
        2. 计算当前 batch 的方差: $\\sigma_B^2 = \\frac{1}{m}\\sum(x_i - \\mu_B)^2$
        3. 归一化: $\\hat{x}_i = \\frac{x_i - \\mu_B}{\\sqrt{\\sigma_B^2 + \\epsilon}}$
        4. 缩放和偏移: $y_i = \\gamma \\hat{x}_i + \\beta$
        5. 更新移动平均统计量

        推理模式: 使用移动平均的均值和方差进行归一化。

        参数:
            x: 输入数据，形状为 (batch_size, dim)。
            training: 是否为训练模式。
        返回:
            归一化后的输出，形状同输入。
        """
        if training:
            # 计算 batch 统计量
            batch_mean = np.mean(x, axis=0, keepdims=True)
            batch_var = np.var(x, axis=0, keepdims=True)

            # 更新移动平均
            self.running_mean = (
                (1 - self.momentum) * self.running_mean + self.momentum * batch_mean
            )
            self.running_var = (
                (1 - self.momentum) * self.running_var + self.momentum * batch_var
            )

            mean = batch_mean
            var = batch_var
        else:
            # 推理时使用移动平均
            mean = self.running_mean
            var = self.running_var

        # 归一化
        std_inv = 1.0 / np.sqrt(var + self.eps)
        x_norm = (x - mean) * std_inv

        # 缓存用于反向传播
        self.input_cache = x
        self.x_norm_cache = x_norm
        self.mean_cache = mean
        self.var_cache = var
        self.std_inv_cache = std_inv

        # 缩放和偏移
        return self.gamma * x_norm + self.beta

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        批归一化反向传播。

        完整的 BN 反向传播推导（以 $\\hat{x}$ 为中间变量）：
        - $d\\gamma = \\sum(\\frac{\\partial L}{\\partial y} \\cdot \\hat{x})$
        - $d\\beta = \\sum(\\frac{\\partial L}{\\partial y})$
        - $d\\hat{x} = \\frac{\\partial L}{\\partial y} \\cdot \\gamma$
        - 然后从 $d\\hat{x}$ 推导 $dx$（涉及均值和方差的梯度回传）

        参数:
            grad_output: 来自上一层的梯度，形状为 (batch_size, dim)。
        返回:
            传递给前一层的梯度。
        """
        N = grad_output.shape[0]

        # dγ 和 dβ
        self.dgamma = np.sum(grad_output * self.x_norm_cache, axis=0, keepdims=True)
        self.dbeta = np.sum(grad_output, axis=0, keepdims=True)

        # dx_norm
        dx_norm = grad_output * self.gamma

        # 完整的 BN 反向传播公式
        std_inv = self.std_inv_cache
        x_centered = self.input_cache - self.mean_cache

        # $dx = \\frac{1}{N\\sigma}(N \\cdot d\\hat{x} - \\sum d\\hat{x} - \\hat{x} \\sum(d\\hat{x} \\cdot \\hat{x}))$
        dvar = np.sum(dx_norm * x_centered * (-0.5) * std_inv ** 3, axis=0, keepdims=True)
        dmean = np.sum(dx_norm * (-std_inv), axis=0, keepdims=True) + \
                dvar * np.mean(-2.0 * x_centered, axis=0, keepdims=True)

        dx = dx_norm * std_inv + dvar * 2.0 * x_centered / N + dmean / N

        return dx

    def update(self, lr: float, optimizer_state: Optional[Dict] = None) -> None:
        """
        更新可学习参数 γ 和 β。

        参数:
            lr: 学习率。
            optimizer_state: 优化器状态（本实现中使用基础 SGD）。
        """
        self.gamma -= lr * self.dgamma
        self.beta -= lr * self.dbeta


# ============================================================================
# 5. NumpyDropout — Dropout 层
# ============================================================================

class NumpyDropout:
    """
    Dropout 正则化层。

    训练时：以概率 p 随机将部分神经元输出置为零，
    其余神经元的输出乘以 $\\frac{1}{1-p}$ 进行缩放（Inverted Dropout），
    使得训练时和推理时的期望输出一致。

    推理时：不做任何操作，直接传递输入。

    公式: $y = \\frac{mask}{1-p} \\cdot x$，其中 $mask \\sim \\text{Bernoulli}(1-p)$
    """

    def __init__(self, p: float = 0.5) -> None:
        """
        初始化 Dropout 层。

        参数:
            p: 丢弃概率（0~1），表示每个神经元被丢弃的概率。
        """
        self.p = p
        self.mask: Optional[np.ndarray] = None

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        """
        Dropout 前向传播。

        训练时：生成随机 mask 并应用 Inverted Dropout。
        推理时：直接返回输入（因为训练时已经做了缩放）。

        参数:
            x: 输入数据。
            training: 是否为训练模式。
        返回:
            Dropout 后的输出。
        """
        if training and self.p > 0:
            # Inverted Dropout: mask 中 True 的保留，False 的丢弃
            self.mask = (np.random.rand(*x.shape) > self.p).astype(np.float64)
            # 缩放: 除以 (1-p) 以保持期望值不变
            return x * self.mask / (1.0 - self.p)
        else:
            # 推理时不做任何操作
            self.mask = None
            return x

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        Dropout 反向传播：只让未被丢弃的神经元传递梯度，并应用相同的缩放。

        参数:
            grad_output: 来自上一层的梯度。
        返回:
            经过 Dropout mask 过滤后的梯度。
        """
        if self.mask is not None:
            return grad_output * self.mask / (1.0 - self.p)
        return grad_output


# ============================================================================
# 6. NumpyOptimizer — 优化器集合
# ============================================================================

class NumpyOptimizer:
    """
    优化器集合，提供多种参数更新策略。

    优化器决定了如何利用梯度来更新模型参数，
    不同的优化器在收敛速度和稳定性上各有优劣。
    """

    @staticmethod
    def sgd(
        params: List[np.ndarray],
        grads: List[np.ndarray],
        lr: float,
    ) -> List[np.ndarray]:
        """
        随机梯度下降（SGD）。
        更新规则: $\\theta = \\theta - \\eta \\cdot g$

        参数:
            params: 参数列表 [W, b, ...]。
            grads: 对应的梯度列表 [dW, db, ...]。
            lr: 学习率 η。
        返回:
            更新后的参数列表。
        """
        updated = []
        for p, g in zip(params, grads):
            updated.append(p - lr * g)
        return updated

    @staticmethod
    def momentum(
        params: List[np.ndarray],
        grads: List[np.ndarray],
        lr: float,
        velocity: Optional[Dict],
        beta: float = 0.9,
    ) -> Dict:
        """
        Momentum SGD（带动量的梯度下降）。
        更新规则:
        - $v_t = \\beta \\cdot v_{t-1} + g_t$
        - $\\theta = \\theta - \\eta \\cdot v_t$

        动量帮助优化器在梯度方向一致时加速，在梯度方向震荡时减速。

        参数:
            params: 参数列表。
            grads: 梯度列表。
            lr: 学习率。
            velocity: 速度状态字典，包含 'v' 列表。首次调用时传入空字典或 None。
            beta: 动量系数（通常 0.9）。
        返回:
            更新后的状态字典 {'params': [...], 'v': [...], 'type': 'momentum', 'beta': float}。
        """
        if velocity is None or 'v' not in velocity:
            v = [np.zeros_like(p) for p in params]
        else:
            v = velocity['v']

        new_params = []
        new_v = []
        for p, g, vi in zip(params, grads, v):
            # 更新速度: v = β*v + g
            vi_new = beta * vi + g
            # 更新参数: θ = θ - lr * v
            new_params.append(p - lr * vi_new)
            new_v.append(vi_new)

        return {'params': new_params, 'v': new_v, 'type': 'momentum', 'beta': beta}

    @staticmethod
    def adam(
        params: List[np.ndarray],
        grads: List[np.ndarray],
        lr: float,
        state: Optional[Dict],
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> Dict:
        """
        Adam 优化器（Adaptive Moment Estimation）。
        结合 Momentum 和 RMSProp 的优点：
        - $m_t = \\beta_1 m_{t-1} + (1-\\beta_1) g_t$ （一阶矩估计/动量）
        - $v_t = \\beta_2 v_{t-1} + (1-\\beta_2) g_t^2$ （二阶矩估计/自适应学习率）
        - $\\hat{m}_t = m_t / (1-\\beta_1^t)$ （偏差修正）
        - $\\hat{v}_t = v_t / (1-\\beta_2^t)$ （偏差修正）
        - $\\theta = \\theta - \\eta \\cdot \\hat{m}_t / (\\sqrt{\\hat{v}_t} + \\epsilon)$

        参数:
            params: 参数列表。
            grads: 梯度列表。
            lr: 学习率。
            state: 状态字典，包含 m, v, t。首次调用时传入空字典或 None。
            beta1: 一阶矩估计的指数衰减率（默认 0.9）。
            beta2: 二阶矩估计的指数衰减率（默认 0.999）。
            eps: 数值稳定性常量（默认 1e-8）。
        返回:
            更新后的状态字典。
        """
        if state is None or 'm' not in state:
            m = [np.zeros_like(p) for p in params]
            v = [np.zeros_like(p) for p in params]
            t = 0
        else:
            m = state['m']
            v = state['v']
            t = state.get('t', 0)

        t += 1
        new_params = []
        new_m = []
        new_v = []

        for p, g, mi, vi in zip(params, grads, m, v):
            # 更新一阶矩和二阶矩
            mi_new = beta1 * mi + (1.0 - beta1) * g
            vi_new = beta2 * vi + (1.0 - beta2) * (g ** 2)

            # 偏差修正
            m_hat = mi_new / (1.0 - beta1 ** t)
            v_hat = vi_new / (1.0 - beta2 ** t)

            # 参数更新
            new_params.append(p - lr * m_hat / (np.sqrt(v_hat) + eps))
            new_m.append(mi_new)
            new_v.append(vi_new)

        return {
            'params': new_params, 'm': new_m, 'v': new_v, 't': t,
            'type': 'adam', 'beta1': beta1, 'beta2': beta2, 'eps': eps,
        }

    @staticmethod
    def adamw(
        params: List[np.ndarray],
        grads: List[np.ndarray],
        lr: float,
        state: Optional[Dict],
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> Dict:
        """
        AdamW 优化器（Adam + 解耦权重衰减）。
        与 Adam 的区别在于权重衰减直接作用于参数，而不是混入梯度中：
        - $\\theta = \\theta - \\eta \\cdot \\lambda \\cdot \\theta$ （权重衰减）
        - 然后执行 Adam 更新步骤

        解耦权重衰减能带来更好的泛化性能（Loshchilov & Hutter, 2019）。

        参数:
            params: 参数列表。
            grads: 梯度列表。
            lr: 学习率。
            state: 状态字典。
            beta1, beta2, eps: Adam 超参数。
            weight_decay: 权重衰减系数 λ（默认 0.01）。
        返回:
            更新后的状态字典。
        """
        if state is None or 'm' not in state:
            m = [np.zeros_like(p) for p in params]
            v = [np.zeros_like(p) for p in params]
            t = 0
        else:
            m = state['m']
            v = state['v']
            t = state.get('t', 0)

        t += 1
        new_params = []
        new_m = []
        new_v = []

        for p, g, mi, vi in zip(params, grads, m, v):
            # 解耦权重衰减: θ = θ - lr * λ * θ
            p_decayed = p - lr * weight_decay * p

            # Adam 更新
            mi_new = beta1 * mi + (1.0 - beta1) * g
            vi_new = beta2 * vi + (1.0 - beta2) * (g ** 2)

            m_hat = mi_new / (1.0 - beta1 ** t)
            v_hat = vi_new / (1.0 - beta2 ** t)

            new_params.append(p_decayed - lr * m_hat / (np.sqrt(v_hat) + eps))
            new_m.append(mi_new)
            new_v.append(vi_new)

        return {
            'params': new_params, 'm': new_m, 'v': new_v, 't': t,
            'type': 'adamw', 'beta1': beta1, 'beta2': beta2, 'eps': eps,
            'weight_decay': weight_decay,
        }


# ============================================================================
# 7. NumpyLRScheduler — 学习率调度器
# ============================================================================

class NumpyLRScheduler:
    """
    学习率调度器，用于在训练过程中动态调整学习率。

    合适的学习率调度策略能够：
    - 训练初期使用较大学习率快速收敛
    - 训练后期降低学习率进行精细调整
    """

    @staticmethod
    def cosine_annealing(
        epoch: int,
        total_epochs: int,
        initial_lr: float,
        min_lr: float = 0.0,
    ) -> float:
        """
        余弦退火学习率调度。
        公式: $\\eta_t = \\eta_{min} + \\frac{1}{2}(\\eta_{max} - \\eta_{min})\\left(1 + \\cos\\left(\\frac{t}{T}\\pi\\right)\\right)$

        学习率从 initial_lr 平滑下降到 min_lr，形状类似余弦曲线的前半周期。

        参数:
            epoch: 当前轮次（从 0 开始）。
            total_epochs: 总训练轮数。
            initial_lr: 初始学习率 η_max。
            min_lr: 最小学习率 η_min（默认 0）。
        返回:
            当前轮次应使用的学习率。
        """
        return min_lr + 0.5 * (initial_lr - min_lr) * (
            1.0 + np.cos(np.pi * epoch / total_epochs)
        )

    @staticmethod
    def reduce_on_plateau(
        current_loss: float,
        patience: int = 5,
        factor: float = 0.5,
    ) -> Dict:
        """
        损失停滞时降低学习率。

        监控损失值，当连续 patience 轮损失没有下降时，
        将学习率乘以 factor 进行衰减。

        用法示例::

            scheduler_state = {'best_loss': float('inf'), 'patience_counter': 0, 'current_lr': 0.01}
            new_state = NumpyLRScheduler.reduce_on_plateau(loss, patience=5, factor=0.5, state=scheduler_state)
            lr = new_state['current_lr']

        注意: 此方法需要一个状态字典来跟踪历史记录，
        请使用 NumpyLRScheduler.ReduceOnPlateauState 类来管理状态。

        参数:
            current_loss: 当前轮次的损失值。
            patience: 容忍的停滞轮数。
            factor: 学习率衰减因子（0~1）。
        返回:
            包含更新后状态的字典。
        """
        # 此方法通过 ReduceOnPlateauState 类使用
        return {
            'best_loss': current_loss,
            'patience_counter': 0,
            'current_lr_factor': 1.0,
            'patience': patience,
            'factor': factor,
        }

    class ReduceOnPlateauState:
        """
        ReduceOnPlateau 学习率调度的状态管理器。

        跟踪最佳损失和停滞轮数，自动调整学习率。
        """

        def __init__(
            self, initial_lr: float, patience: int = 5, factor: float = 0.5
        ) -> None:
            """
            参数:
                initial_lr: 初始学习率。
                patience: 容忍的停滞轮数。
                factor: 衰减因子。
            """
            self.initial_lr = initial_lr
            self.current_lr = initial_lr
            self.best_loss = float('inf')
            self.patience = patience
            self.factor = factor
            self.patience_counter = 0

        def step(self, loss: float) -> float:
            """
            根据当前损失更新学习率。

            参数:
                loss: 当前轮次的损失值。
            返回:
                更新后的学习率。
            """
            if loss < self.best_loss:
                self.best_loss = loss
                self.patience_counter = 0
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    self.current_lr *= self.factor
                    self.patience_counter = 0
            return self.current_lr


# ============================================================================
# 8. NumpyNetwork — 网络主体
# ============================================================================

class NumpyNetwork:
    """
    纯 NumPy 实现的全连接神经网络。

    组合全连接层、批归一化层和 Dropout 层，
    提供完整的前向传播、反向传播、参数更新接口。
    兼容 utils/training.py 中的 train_loop。

    使用示例::

        # 创建一个 3 层网络: 784 -> 128 -> 64 -> 10
        model = NumpyNetwork(
            layer_dims=[784, 128, 64, 10],
            activations=['relu', 'relu', 'none'],
            use_batchnorm=True,
            dropout_p=0.2
        )

        # 前向传播
        output = model.forward(X_batch)

        # 反向传播
        loss = model.backward(y_batch)

        # 参数更新
        model.update(lr=0.01)
    """

    def __init__(
        self,
        layer_dims: List[int],
        activations: Optional[List[str]] = None,
        use_batchnorm: bool = False,
        dropout_p: float = 0.0,
    ) -> None:
        """
        初始化神经网络。

        参数:
            layer_dims: 各层维度列表。例如 [784, 128, 64, 10] 表示 3 层网络
                        （输入层 784, 隐藏层 128 和 64, 输出层 10）。
            activations: 各层的激活函数列表，长度为 len(layer_dims)-1。
                         None 时默认所有隐藏层使用 'relu'，输出层使用 'none'。
            use_batchnorm: 是否在隐藏层后使用批归一化。
            dropout_p: Dropout 丢弃概率，0 表示不使用 Dropout。
        """
        self.n_layers = len(layer_dims) - 1  # 权重层数量
        self.use_batchnorm = use_batchnorm
        self.dropout_p = dropout_p

        # 默认激活函数配置
        if activations is None:
            activations = ['relu'] * (self.n_layers - 1) + ['none']
        assert len(activations) == self.n_layers, (
            f"激活函数数量 ({len(activations)}) 必须等于层数 ({self.n_layers})"
        )

        # 创建各层
        self.layers: List[NumpyLayer] = []
        self.bn_layers: List[Optional[NumpyBatchNorm]] = []
        self.dropout_layers: List[Optional[NumpyDropout]] = []

        for i in range(self.n_layers):
            # 根据激活函数选择初始化方法
            if activations[i] in ('relu', 'gelu', 'swish'):
                init_method = 'he'
            elif activations[i] in ('sigmoid', 'tanh'):
                init_method = 'xavier'
            else:
                init_method = 'xavier'

            layer = NumpyLayer(
                input_dim=layer_dims[i],
                output_dim=layer_dims[i + 1],
                activation=activations[i],
                init_method=init_method,
            )
            self.layers.append(layer)

            # 批归一化层（仅在非输出层添加）
            if use_batchnorm and i < self.n_layers - 1:
                self.bn_layers.append(NumpyBatchNorm(layer_dims[i + 1]))
            else:
                self.bn_layers.append(None)

            # Dropout 层（仅在非输出层添加）
            if dropout_p > 0 and i < self.n_layers - 1:
                self.dropout_layers.append(NumpyDropout(dropout_p))
            else:
                self.dropout_layers.append(None)

        # 存储最后一次的输出（用于 backward 兼容 training.py）
        self.last_output: Optional[np.ndarray] = None

        # 存储最后一次的损失值
        self.last_loss: float = 0.0

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        """
        前向传播：输入数据逐层经过网络。

        每一层的处理流程（训练模式）：
        1. 全连接层: $z = Wx + b$, $a = \\sigma(z)$
        2. 批归一化（可选）: $\\hat{a} = \\text{BN}(a)$
        3. Dropout（可选）: $\\tilde{a} = \\text{Dropout}(\\hat{a})$

        最后一层（输出层）不应用 BN 和 Dropout。

        参数:
            x: 输入数据，形状为 (batch_size, input_dim)。
            training: 是否为训练模式（影响 BN 和 Dropout 的行为）。
        返回:
            网络输出，形状为 (batch_size, output_dim)。
        """
        self._training = training
        out = x.astype(np.float64)

        for i in range(self.n_layers):
            # 全连接层
            out = self.layers[i].forward(out)

            # 非输出层：应用 BN 和 Dropout
            if i < self.n_layers - 1:
                if self.bn_layers[i] is not None:
                    out = self.bn_layers[i].forward(out, training=training)
                if self.dropout_layers[i] is not None:
                    out = self.dropout_layers[i].forward(out, training=training)

        # 对输出层应用 softmax（多分类）或 sigmoid（二分类）
        if out.shape[1] > 1:
            # 多分类: 使用 softmax
            out = NumpyActivation.softmax(out)
        else:
            # 二分类: 使用 sigmoid
            out = NumpyActivation.sigmoid(out)

        self.last_output = out
        return out

    def backward(
        self,
        y_true: np.ndarray,
        loss_fn: str = 'cross_entropy',
    ) -> float:
        """
        反向传播：从损失函数开始，逐层计算梯度。

        兼容 utils/training.py 的调用方式：
        - model.backward(y_batch)  — 只传入真实标签

        流程:
        1. 计算损失函数对输出的梯度
        2. 从输出层向输入层逐层回传梯度
        3. 每层计算 dW, db 并传递给前一层

        参数:
            y_true: 真实标签，形状为 (batch_size,) 或 (batch_size, num_classes)。
            loss_fn: 损失函数类型，可选 'cross_entropy', 'mse', 'binary_cross_entropy'。
        返回:
            当前 batch 的损失值（标量）。
        """
        # 获取前向传播的输出
        y_pred = self.last_output

        # ---- 计算损失值和初始梯度 ----
        if loss_fn == 'cross_entropy':
            if y_pred.shape[1] > 1:
                # 多分类交叉熵
                loss = NumpyLoss.cross_entropy(y_pred, y_true)
                grad = NumpyLoss.cross_entropy_derivative(y_pred, y_true)
            else:
                # 二分类交叉熵
                loss = NumpyLoss.binary_cross_entropy(y_pred, y_true)
                grad = NumpyLoss.binary_cross_entropy_derivative(y_pred, y_true)
        elif loss_fn == 'mse':
            loss = NumpyLoss.mse(y_pred, y_true)
            grad = NumpyLoss.mse_derivative(y_pred, y_true)
        elif loss_fn == 'binary_cross_entropy':
            loss = NumpyLoss.binary_cross_entropy(y_pred, y_true)
            grad = NumpyLoss.binary_cross_entropy_derivative(y_pred, y_true)
        else:
            raise ValueError(f"不支持的损失函数: '{loss_fn}'")

        self.last_loss = loss

        # ---- 逐层反向传播 ----
        # 从输出层向输入层回传
        for i in range(self.n_layers - 1, -1, -1):
            # 非输出层：先经过 Dropout 和 BN 的反向传播
            if i < self.n_layers - 1:
                if self.dropout_layers[i] is not None:
                    grad = self.dropout_layers[i].backward(grad)
                if self.bn_layers[i] is not None:
                    grad = self.bn_layers[i].backward(grad)

            # 全连接层的反向传播
            grad = self.layers[i].backward(grad)

        return loss

    def update(
        self,
        lr: float,
        optimizer: str = 'sgd',
        optimizer_state: Optional[Dict] = None,
    ) -> None:
        """
        更新网络所有可训练参数。

        兼容 utils/training.py 的调用方式：
        - model.update(lr)  — 仅传入学习率，使用 SGD

        参数:
            lr: 学习率。
            optimizer: 优化器名称，可选 'sgd', 'momentum', 'adam', 'adamw'。
            optimizer_state: 优化器状态字典（用于 Adam 等有状态的优化器）。
        """
        # 初始化优化器状态
        if optimizer_state is None:
            optimizer_state = {}

        for i, layer in enumerate(self.layers):
            # 构建该层的优化器状态
            layer_state_key = f'layer_{i}'
            if layer_state_key not in optimizer_state:
                optimizer_state[layer_state_key] = {'type': optimizer}
            else:
                optimizer_state[layer_state_key]['type'] = optimizer

            layer.update(lr, optimizer_state[layer_state_key])

            # 更新 BN 层参数
            if self.bn_layers[i] is not None:
                self.bn_layers[i].update(lr)

        self._optimizer_state = optimizer_state

    def predict(self, x: np.ndarray) -> np.ndarray:
        """
        推理模式的前向传播（不启用 Dropout，BN 使用移动平均）。

        参数:
            x: 输入数据。
        返回:
            预测结果（类别索引），形状为 (batch_size,)。
        """
        output = self.forward(x, training=False)
        if output.shape[1] > 1:
            return np.argmax(output, axis=1)
        else:
            return (output > 0.5).astype(int).flatten()

    def get_params(self) -> Dict[str, np.ndarray]:
        """
        获取网络所有可训练参数（用于梯度检验、模型保存等）。

        返回:
            参数字典，键为参数名，值为参数 numpy 数组。
            例: {'layer_0_W': W, 'layer_0_b': b, ...}
        """
        params = {}
        for i, layer in enumerate(self.layers):
            params[f'layer_{i}_W'] = layer.W
            params[f'layer_{i}_b'] = layer.b
            if self.bn_layers[i] is not None:
                params[f'bn_{i}_gamma'] = self.bn_layers[i].gamma
                params[f'bn_{i}_beta'] = self.bn_layers[i].beta
        return params

    # 兼容 training.py 中 gradient_check 和 count_parameters 使用的别名
    def get_parameters(self) -> Dict[str, np.ndarray]:
        """
        获取所有参数（兼容 training.py 的 gradient_check 和 count_parameters）。
        等价于 get_params()。
        """
        return self.get_params()

    def set_params(self, params: Dict[str, np.ndarray]) -> None:
        """
        设置网络参数（用于梯度检验中恢复参数值）。

        参数:
            params: 参数字典，格式同 get_params() 的返回值。
        """
        for key, value in params.items():
            parts = key.split('_')
            if parts[0] == 'layer':
                idx = int(parts[1])
                attr = parts[2]
                if attr == 'W':
                    self.layers[idx].W = value
                elif attr == 'b':
                    self.layers[idx].b = value
            elif parts[0] == 'bn':
                idx = int(parts[1])
                attr = parts[2]
                if attr == 'gamma':
                    self.bn_layers[idx].gamma = value
                elif attr == 'beta':
                    self.bn_layers[idx].beta = value

    def get_gradients(self) -> Dict[str, np.ndarray]:
        """
        获取所有参数的解析梯度（用于梯度检验）。

        返回:
            梯度字典，键与 get_params() 对应，值为梯度 numpy 数组。
        """
        grads = {}
        for i, layer in enumerate(self.layers):
            grads[f'layer_{i}_W'] = layer.dW
            grads[f'layer_{i}_b'] = layer.db
            if self.bn_layers[i] is not None:
                grads[f'bn_{i}_gamma'] = self.bn_layers[i].dgamma
                grads[f'bn_{i}_beta'] = self.bn_layers[i].dbeta
        return grads

    # 兼容 training.py 的别名
    @property
    def grads(self) -> Dict[str, np.ndarray]:
        """梯度属性（兼容 training.py 的 model.grads 访问方式）。"""
        return self.get_gradients()

    @property
    def params(self) -> Dict[str, np.ndarray]:
        """参数属性（兼容 training.py 的 model.params 访问方式）。"""
        return self.get_params()

    def gradient_check(
        self,
        x: np.ndarray,
        y: np.ndarray,
        eps: float = 1e-5,
    ) -> Dict[str, Any]:
        """
        数值梯度检验：对比解析梯度和数值梯度，验证反向传播实现是否正确。

        使用中心差分法计算数值梯度：
        $\\frac{\\partial L}{\\partial \\theta} \\approx \\frac{L(\\theta + \\epsilon) - L(\\theta - \\epsilon)}{2\\epsilon}$

        如果最大差异小于阈值（1e-4），则认为反向传播实现正确。

        参数:
            x: 输入样本（建议使用少量样本，如 1~5 个）。
            y: 对应标签。
            eps: 数值微分的扰动值。
        返回:
            结果字典 {'max_diff': float, 'passed': bool, 'details': dict}。
        """
        # 确保 x 是二维数组
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if isinstance(y, (int, float)):
            y = np.array([y])

        # 获取解析梯度
        self.forward(x, training=False)
        self.backward(y)
        analytical_grads = self.get_gradients()
        params = self.get_params()

        max_diff = 0.0
        details = {}

        for key in params:
            param = params[key]
            analytical = analytical_grads[key]

            param_flat = param.flatten().copy()
            grad_flat = analytical.flatten()

            param_max_diff = 0.0

            for i in range(len(param_flat)):
                original = param_flat[i]

                # f(θ + ε)
                param_flat[i] = original + eps
                param[:] = param_flat.reshape(param.shape)
                self.forward(x, training=False)
                loss_plus = self._compute_loss(y)

                # f(θ - ε)
                param_flat[i] = original - eps
                param[:] = param_flat.reshape(param.shape)
                self.forward(x, training=False)
                loss_minus = self._compute_loss(y)

                # 恢复原始值
                param_flat[i] = original
                param[:] = param_flat.reshape(param.shape)

                # 中心差分
                numerical = (loss_plus - loss_minus) / (2 * eps)
                diff = abs(grad_flat[i] - numerical)
                param_max_diff = max(param_max_diff, diff)

            details[key] = param_max_diff
            max_diff = max(max_diff, param_max_diff)

        passed = max_diff < 1e-4

        if passed:
            print(f"[梯度检验] 通过！最大差异: {max_diff:.2e}")
        else:
            print(f"[梯度检验] 失败！最大差异: {max_diff:.2e}（阈值: 1e-4）")
            for key, diff in details.items():
                if diff > 1e-4:
                    print(f"  {key}: {diff:.2e}")

        return {'max_diff': max_diff, 'passed': passed, 'details': details}

    def _compute_loss(self, y_true: np.ndarray) -> float:
        """
        计算当前输出的损失值（用于梯度检验的内部方法）。

        参数:
            y_true: 真实标签。
        返回:
            损失值（标量）。
        """
        y_pred = self.last_output
        if y_pred.shape[1] > 1:
            return NumpyLoss.cross_entropy(y_pred, y_true)
        else:
            return NumpyLoss.binary_cross_entropy(y_pred, y_true)

    def summary(self) -> str:
        """
        打印网络结构摘要。

        返回:
            网络结构描述字符串。
        """
        lines = ["=" * 50, "网络结构摘要", "=" * 50]
        total_params = 0

        for i, layer in enumerate(self.layers):
            n_params = layer.W.size + layer.b.size
            total_params += n_params
            line = (
                f"Layer {i}: Dense({layer.input_dim} → {layer.output_dim}) "
                f"[{layer.activation_name}] 参数: {n_params:,}"
            )
            lines.append(line)

            if self.bn_layers[i] is not None:
                bn_params = self.bn_layers[i].gamma.size + self.bn_layers[i].beta.size
                total_params += bn_params
                lines.append(f"         BatchNorm({layer.output_dim}) 参数: {bn_params:,}")

            if self.dropout_layers[i] is not None:
                lines.append(
                    f"         Dropout(p={self.dropout_layers[i].p})"
                )

        lines.append("-" * 50)
        lines.append(f"总参数量: {total_params:,}")
        lines.append("=" * 50)

        summary_text = "\n".join(lines)
        print(summary_text)
        return summary_text


# ============================================================================
# 使用示例
# ============================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("纯 NumPy 手写神经网络 — 使用示例")
    print("=" * 60)

    # ---------- 1. 创建合成数据 ----------
    np.random.seed(42)
    n_samples = 500
    n_features = 20
    n_classes = 3

    # 生成可分数据
    X = np.random.randn(n_samples, n_features)
    y = np.random.randint(0, n_classes, n_samples)

    # 划分训练集和测试集
    split = int(0.8 * n_samples)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    print(f"\n训练集: X={X_train.shape}, y={y_train.shape}")
    print(f"测试集: X={X_test.shape}, y={y_test.shape}")

    # ---------- 2. 创建网络 ----------
    model = NumpyNetwork(
        layer_dims=[n_features, 64, 32, n_classes],
        activations=['relu', 'relu', 'none'],
        use_batchnorm=True,
        dropout_p=0.1,
    )
    model.summary()

    # ---------- 3. 手动训练循环 ----------
    print("\n--- 手动训练循环 ---")
    lr = 0.01
    batch_size = 32
    epochs = 20

    for epoch in range(epochs):
        # 打乱数据
        indices = np.random.permutation(X_train.shape[0])
        X_shuffled = X_train[indices]
        y_shuffled = y_train[indices]

        epoch_loss = 0.0
        epoch_correct = 0
        n_batches = 0

        for start in range(0, X_train.shape[0], batch_size):
            end = min(start + batch_size, X_train.shape[0])
            X_batch = X_shuffled[start:end]
            y_batch = y_shuffled[start:end]

            # 前向传播
            output = model.forward(X_batch, training=True)

            # 反向传播
            loss = model.backward(y_batch)
            epoch_loss += loss

            # 参数更新
            model.update(lr)

            # 计算准确率
            preds = np.argmax(output, axis=1)
            epoch_correct += np.sum(preds == y_batch)
            n_batches += 1

        avg_loss = epoch_loss / n_batches
        accuracy = epoch_correct / X_train.shape[0]

        if (epoch + 1) % 5 == 0:
            print(f"Epoch [{epoch+1}/{epochs}] Loss: {avg_loss:.4f} Acc: {accuracy:.4f}")

    # ---------- 4. 测试推理 ----------
    print("\n--- 测试推理 ---")
    test_output = model.predict(X_test)
    test_acc = np.mean(test_output == y_test)
    print(f"测试准确率: {test_acc:.4f}")

    # ---------- 5. 梯度检验 ----------
    print("\n--- 梯度检验 ---")
    # 使用小网络和小样本进行梯度检验
    small_model = NumpyNetwork(
        layer_dims=[n_features, 8, n_classes],
        activations=['relu', 'none'],
        use_batchnorm=False,
        dropout_p=0.0,
    )
    result = small_model.gradient_check(X_train[:3], y_train[:3])
    print(f"梯度检验结果: {'通过' if result['passed'] else '失败'}")

    # ---------- 6. 激活函数演示 ----------
    print("\n--- 激活函数演示 ---")
    x_demo = np.linspace(-5, 5, 100)
    for name in ['sigmoid', 'relu', 'gelu', 'swish', 'tanh']:
        fn, dfn = NumpyActivation.get(name)
        vals = fn(x_demo)
        derivs = dfn(x_demo)
        print(f"  {name:10s}: 值域 [{vals.min():.3f}, {vals.max():.3f}], "
              f"导数值域 [{derivs.min():.3f}, {derivs.max():.3f}]")

    print("\n" + "=" * 60)
    print("示例运行完成！")
    print("=" * 60)
