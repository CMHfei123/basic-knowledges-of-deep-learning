"""
第3章 注意力机制 — NumPy 手写实现
====================================
本模块从零实现注意力机制的核心组件，用于教学理解 Transformer 的内部工作原理。

包含：
- NumpyScaledDotProductAttention: 缩放点积注意力（含反向传播）
- NumpyMultiHeadAttention: 多头注意力（含反向传播）
- NumpyPositionalEncoding: 位置编码（正弦/可学习/RoPE 三种模式）
- create_causal_mask: 因果掩码创建
- verify_attention_with_pytorch: 与 PyTorch 对比验证

核心公式：
    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
    其中 head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)
"""

import numpy as np
from typing import Optional, Tuple, List


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """
    数值稳定的 softmax。

    公式：softmax(x_i) = exp(x_i - max(x)) / sum(exp(x - max(x)))

    参数:
        x: 输入数组。
        axis: 进行归一化的轴。

    返回:
        softmax 结果，与输入同形状。
    """
    # 减去最大值防止 exp 溢出（数值稳定性关键步骤）
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / (np.sum(exp_x, axis=axis, keepdims=True) + 1e-9)


class NumpyScaledDotProductAttention:
    """
    缩放点积注意力（Scaled Dot-Product Attention）。

    核心公式：
        Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V

    直观理解：
        - Q（Query）："我在找什么信息？"
        - K（Key）："我有什么信息？"
        - V（Value）："我的具体内容是什么？"
        - 注意力权重 = Q 与 K 的相似度（缩放点积 + softmax）
        - 输出 = 注意力权重加权求和 V
    """

    def __init__(self) -> None:
        # 缓存前向传播中间结果，用于反向传播
        self._cache: dict = {}
        # 保存最近一次注意力权重（用于可视化）
        self._attention_weights: Optional[np.ndarray] = None

    def forward(
        self,
        Q: np.ndarray,
        K: np.ndarray,
        V: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        缩放点积注意力前向传播。

        计算过程：
            1. scores = Q @ K^T / sqrt(d_k)       — 缩放点积相似度
            2. scores = scores + mask               — 应用掩码（可选）
            3. weights = softmax(scores, axis=-1)   — 归一化得到注意力权重
            4. output = weights @ V                 — 加权求和

        参数:
            Q: Query 矩阵，shape (batch, seq_q, d_k) 或 (seq_q, d_k)
            K: Key 矩阵，shape (batch, seq_k, d_k) 或 (seq_k, d_k)
            V: Value 矩阵，shape (batch, seq_k, d_v) 或 (seq_k, d_v)
            mask: 可选掩码。
                  - 因果掩码：上三角为 -inf，阻止关注未来位置
                  - padding 掩码：padding 位置为 -inf

        返回:
            (output, attention_weights) 元组：
                output: shape 同 Q（最后维度替换为 d_v）
                attention_weights: shape (..., seq_q, seq_k)
        """
        # 统一为 3D：(batch, seq_len, d_model)
        squeeze_q = Q.ndim == 2
        if squeeze_q:
            Q = Q[np.newaxis, :, :]
            K = K[np.newaxis, :, :]
            V = V[np.newaxis, :, :]

        d_k = Q.shape[-1]
        scale = np.sqrt(d_k).astype(Q.dtype)

        # Step 1: 计算缩放点积注意力分数
        # scores shape: (batch, seq_q, seq_k)
        scores = np.matmul(Q, K.transpose(0, 2, 1)) / scale

        # Step 2: 应用掩码（将不需要关注的位置设为 -inf）
        if mask is not None:
            scores = scores + mask  # -inf + 任意值 = -inf

        # Step 3: softmax 归一化（减最大值保证数值稳定）
        attn_weights = _softmax(scores, axis=-1)

        # Step 4: 注意力加权 Value
        output = np.matmul(attn_weights, V)

        # 保存中间结果（反向传播需要）
        self._cache = {
            'Q': Q, 'K': K, 'V': V,
            'scores': scores,
            'attn_weights': attn_weights,
            'scale': scale,
            'mask': mask,
            'squeeze_q': squeeze_q,
        }

        # 保存注意力权重（去掉 batch 维度，用于可视化）
        if squeeze_q:
            self._attention_weights = attn_weights[0]
        else:
            self._attention_weights = attn_weights

        if squeeze_q:
            output = output[0]

        return output, self._attention_weights

    def backward(self, grad_output: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        缩放点积注意力反向传播。

        梯度推导（链式法则）：
            output = attn_weights @ V
            d_attn_weights = grad_output @ V^T
            d_V = attn_weights^T @ grad_output

            attn_weights = softmax(scores)
            d_scores = attn_weights * (d_attn_weights - sum(d_attn_weights * attn_weights, -1, keepdims))

            scores = Q @ K^T / scale
            d_Q = d_scores @ K / scale
            d_K = d_scores^T @ Q / scale

        参数:
            grad_output: 上游梯度，shape 同 output。

        返回:
            (d_Q, d_K, d_V) 梯度元组。
        """
        Q = self._cache['Q']
        K = self._cache['K']
        V = self._cache['V']
        attn_weights = self._cache['attn_weights']
        scale = self._cache['scale']

        if self._cache['squeeze_q']:
            grad_output = grad_output[np.newaxis, :, :]

        # d_output/d_attn_weights = V^T,  d_output/d_V = attn_weights^T
        d_attn_weights = np.matmul(grad_output, V.transpose(0, 2, 1))
        d_V = np.matmul(attn_weights.transpose(0, 2, 1), grad_output)

        # softmax 反向传播：d_scores = w * (d_w - sum(d_w * w, axis=-1, keepdims))
        sum_term = np.sum(d_attn_weights * attn_weights, axis=-1, keepdims=True)
        d_scores = attn_weights * (d_attn_weights - sum_term)

        # scores = Q @ K^T / scale
        d_Q = np.matmul(d_scores, K) / scale
        d_K = np.matmul(d_scores.transpose(0, 2, 1), Q) / scale

        if self._cache['squeeze_q']:
            d_Q, d_K, d_V = d_Q[0], d_K[0], d_V[0]

        return d_Q, d_K, d_V

    def get_attention_weights(self) -> Optional[np.ndarray]:
        """返回最近一次前向传播的注意力权重矩阵（用于可视化）。"""
        return self._attention_weights


class NumpyMultiHeadAttention:
    """
    多头注意力机制（Multi-Head Attention）。

    公式：
        MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
        其中 head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)

    多头的作用：
        每个注意力头在不同的子空间中计算注意力，
        能够捕捉不同类型的依赖关系（如语法结构、语义关系等）。
    """

    def __init__(self, d_model: int, num_heads: int) -> None:
        """
        参数:
            d_model: 模型维度（Q/K/V 的维度）。
            num_heads: 注意力头数，必须能整除 d_model。

        异常:
            ValueError: 当 d_model 不能被 num_heads 整除时。
        """
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model({d_model}) 必须能被 num_heads({num_heads}) 整除"
            )

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # 每个头的维度

        # Xavier 初始化投影矩阵
        # 公式：W ~ U(-limit, limit), limit = sqrt(6 / (fan_in + fan_out))
        xavier_limit = np.sqrt(6.0 / (d_model + d_model))

        self.W_Q = np.random.uniform(-xavier_limit, xavier_limit, (d_model, d_model)).astype(np.float32)
        self.W_K = np.random.uniform(-xavier_limit, xavier_limit, (d_model, d_model)).astype(np.float32)
        self.W_V = np.random.uniform(-xavier_limit, xavier_limit, (d_model, d_model)).astype(np.float32)
        self.W_O = np.random.uniform(-xavier_limit, xavier_limit, (d_model, d_model)).astype(np.float32)

        # 梯度缓存
        self.grads: dict = {}
        # 前向传播缓存
        self._cache: dict = {}

        # 各头独立的缩放点积注意力（用于保存各自的注意力权重）
        self._head_attentions: List[NumpyScaledDotProductAttention] = [
            NumpyScaledDotProductAttention() for _ in range(num_heads)
        ]

    def forward(
        self,
        Q: np.ndarray,
        K: np.ndarray,
        V: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
        """
        多头注意力前向传播。

        计算流程：
            1. 线性投影：Q' = Q W_Q, K' = K W_K, V' = V W_V
            2. 拆分为多头：reshape → (batch, num_heads, seq_len, d_k)
            3. 每个头并行计算缩放点积注意力
            4. 拼接所有头的输出：reshape → (batch, seq_len, d_model)
            5. 输出投影：output = concat W_O

        参数:
            Q: Query, shape (batch, seq_len, d_model) 或 (seq_len, d_model)
            K: Key, shape 同 Q
            V: Value, shape 同 Q
            mask: 可选掩码

        返回:
            (output, all_heads_attention_weights) 元组：
                output: shape 同输入 Q
                all_heads_attention_weights: 各头注意力权重列表
        """
        squeeze_input = Q.ndim == 2
        if squeeze_input:
            Q = Q[np.newaxis, :, :]
            K = K[np.newaxis, :, :]
            V = V[np.newaxis, :, :]

        batch_size, seq_len, _ = Q.shape

        # Step 1: 线性投影
        Q_proj = np.matmul(Q, self.W_Q)  # (batch, seq_len, d_model)
        K_proj = np.matmul(K, self.W_K)
        V_proj = np.matmul(V, self.W_V)

        # Step 2: 拆分为多个注意力头
        # (batch, seq_len, d_model) → (batch, num_heads, seq_len, d_k)
        Q_split = Q_proj.reshape(batch_size, seq_len, self.num_heads, self.d_k).transpose(0, 2, 1, 3)
        K_split = K_proj.reshape(batch_size, seq_len, self.num_heads, self.d_k).transpose(0, 2, 1, 3)
        V_split = V_proj.reshape(batch_size, seq_len, self.num_heads, self.d_k).transpose(0, 2, 1, 3)

        # Step 3: 每个头独立计算注意力
        head_outputs = []
        head_attn_weights = []
        for h in range(self.num_heads):
            # 取出第 h 个头的 Q, K, V: (batch, seq_len, d_k)
            Q_h = Q_split[:, h, :, :]
            K_h = K_split[:, h, :, :]
            V_h = V_split[:, h, :, :]

            out_h, attn_h = self._head_attentions[h].forward(Q_h, K_h, V_h, mask)
            head_outputs.append(out_h)
            head_attn_weights.append(attn_h)

        # Step 4: 拼接所有头的输出
        # (batch, seq_len, d_k) * num_heads → (batch, seq_len, d_model)
        concat = np.stack(head_outputs, axis=1)  # (batch, num_heads, seq_len, d_k)
        concat = concat.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, self.d_model)

        # Step 5: 输出线性投影
        output = np.matmul(concat, self.W_O)

        # 保存缓存（反向传播需要）
        self._cache = {
            'Q': Q, 'K': K, 'V': V,
            'Q_proj': Q_proj, 'K_proj': K_proj, 'V_proj': V_proj,
            'Q_split': Q_split, 'K_split': K_split, 'V_split': V_split,
            'concat': concat,
            'head_outputs': head_outputs,
            'squeeze_input': squeeze_input,
        }

        if squeeze_input:
            output = output[0]

        return output, head_attn_weights

    def backward(self, grad_output: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        多头注意力反向传播。

        梯度计算流程：
            1. 输出投影梯度：d_concat = grad_output @ W_O^T, d_W_O = concat^T @ grad_output
            2. 拆分梯度：将 d_concat 拆回各头的梯度
            3. 各头注意力反向传播：获取 d_Q_split, d_K_split, d_V_split
            4. 合并梯度并计算投影矩阵梯度

        参数:
            grad_output: 上游梯度。

        返回:
            (d_Q, d_K, d_V) 输入梯度元组。
        """
        cache = self._cache
        squeeze_input = cache['squeeze_input']

        if squeeze_input:
            grad_output = grad_output[np.newaxis, :, :]

        batch_size, seq_len, _ = grad_output.shape

        # Step 1: 输出投影的梯度
        d_W_O = np.matmul(cache['concat'].transpose(0, 2, 1), grad_output).mean(axis=0)
        d_concat = np.matmul(grad_output, self.W_O.T)

        # Step 2: 将 d_concat 拆回多头形状
        d_concat_split = d_concat.reshape(batch_size, seq_len, self.num_heads, self.d_k)
        d_concat_split = d_concat_split.transpose(0, 2, 1, 3)  # (batch, heads, seq, d_k)

        # Step 3: 各头反向传播
        d_Q_split = np.zeros_like(cache['Q_split'])
        d_K_split = np.zeros_like(cache['K_split'])
        d_V_split = np.zeros_like(cache['V_split'])

        for h in range(self.num_heads):
            d_Q_h, d_K_h, d_V_h = self._head_attentions[h].backward(
                d_concat_split[:, h, :, :]
            )
            d_Q_split[:, h, :, :] = d_Q_h
            d_K_split[:, h, :, :] = d_K_h
            d_V_split[:, h, :, :] = d_V_h

        # Step 4: 合并多头梯度 → (batch, seq_len, d_model)
        d_Q_proj = d_Q_split.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, self.d_model)
        d_K_proj = d_K_split.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, self.d_model)
        d_V_proj = d_V_split.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, self.d_model)

        # Step 5: 投影矩阵梯度
        self.grads = {
            'W_Q': np.matmul(cache['Q'].transpose(0, 2, 1), d_Q_proj).mean(axis=0),
            'W_K': np.matmul(cache['K'].transpose(0, 2, 1), d_K_proj).mean(axis=0),
            'W_V': np.matmul(cache['V'].transpose(0, 2, 1), d_V_proj).mean(axis=0),
            'W_O': d_W_O,
        }

        # 输入梯度
        d_Q = np.matmul(d_Q_proj, self.W_Q.T)
        d_K = np.matmul(d_K_proj, self.W_K.T)
        d_V = np.matmul(d_V_proj, self.W_V.T)

        if squeeze_input:
            d_Q, d_K, d_V = d_Q[0], d_K[0], d_V[0]

        return d_Q, d_K, d_V

    def get_head_attentions(self) -> List[np.ndarray]:
        """
        返回各头的注意力权重列表（用于可视化对比不同头的注意力模式）。

        返回:
            列表，每个元素为 shape (seq_len, seq_len) 的注意力权重矩阵。
        """
        return [attn.get_attention_weights() for attn in self._head_attentions]

    def update(self, lr: float) -> None:
        """使用 SGD 更新投影矩阵参数。"""
        for key in ['W_Q', 'W_K', 'W_V', 'W_O']:
            param = getattr(self, key)
            setattr(self, key, param - lr * self.grads[key])


class NumpyPositionalEncoding:
    """
    位置编码（Positional Encoding）。

    Transformer 没有循环或卷积结构，需要显式注入位置信息。

    支持三种编码方式：
    1. sinusoidal（正弦编码）：
       PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
       PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    2. learnable（可学习编码）：
       位置嵌入矩阵随机初始化，在训练中随模型一起学习。

    3. rope（旋转位置编码，Rotary Position Embedding）：
       不直接加到输入上，而是对 Q 和 K 施加旋转：
       q'_i = q_i cos(m θ_i) + q_{i+1} sin(m θ_i)
       q'_{i+1} = -q_i sin(m θ_i) + q_{i+1} cos(m θ_i)
       其中 θ_i = 10000^(-2i/d_model)，m 为位置索引。
    """

    def __init__(self, d_model: int, max_len: int = 5000, method: str = 'sinusoidal') -> None:
        """
        参数:
            d_model: 模型维度。
            max_len: 最大序列长度。
            method: 编码方式，可选 'sinusoidal', 'learnable', 'rope'。
        """
        self.d_model = d_model
        self.max_len = max_len
        self.method = method

        if method not in ('sinusoidal', 'learnable', 'rope'):
            raise ValueError(f"不支持的编码方式: {method}，可选: sinusoidal, learnable, rope")

        if method == 'sinusoidal':
            # 构建正弦位置编码矩阵
            pe = np.zeros((max_len, d_model), dtype=np.float32)
            position = np.arange(0, max_len, dtype=np.float32)[:, np.newaxis]
            # div_term[i] = 10000^(2i/d_model) 的倒数
            div_term = np.exp(np.arange(0, d_model, 2, dtype=np.float32) * (-np.log(10000.0) / d_model))
            pe[:, 0::2] = np.sin(position * div_term)  # 偶数维度：sin
            pe[:, 1::2] = np.cos(position * div_term)  # 奇数维度：cos
            self.pe = pe

        elif method == 'learnable':
            # 可学习位置嵌入（随机初始化）
            self.pe = np.random.randn(max_len, d_model).astype(np.float32) * 0.02

        elif method == 'rope':
            # RoPE 频率：theta_i = 1 / 10000^(2i/d_model), i = 0, 1, ..., d_model/2-1
            self.rope_freqs = 1.0 / (10000.0 ** (np.arange(0, d_model, 2, dtype=np.float32) / d_model))

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        添加位置编码到输入。

        - sinusoidal / learnable：直接相加 x + PE
        - rope：此模式下应调用 apply_rope(Q, K)，此处仅返回 x + PE 用于兼容

        参数:
            x: 输入张量，shape (batch, seq_len, d_model) 或 (seq_len, d_model)

        返回:
            添加位置编码后的张量，shape 同输入。
        """
        squeeze = x.ndim == 2
        if squeeze:
            x = x[np.newaxis, :, :]

        seq_len = x.shape[1]

        if self.method in ('sinusoidal', 'learnable'):
            x = x + self.pe[:seq_len, :][np.newaxis, :, :]
        elif self.method == 'rope':
            # RoPE 模式下直接加 PE 仅供兼容，正式使用应调用 apply_rope
            x = x + self.pe[:seq_len, :][np.newaxis, :, :] if hasattr(self, 'pe') else x

        if squeeze:
            x = x[0]
        return x

    def get_encoding_matrix(self) -> np.ndarray:
        """
        返回位置编码矩阵（用于热力图可视化）。

        返回:
            shape (max_len, d_model) 的位置编码矩阵。
        """
        if self.method == 'rope':
            # RoPE 没有固定的编码矩阵，构建一个等效展示矩阵
            pe = np.zeros((self.max_len, self.d_model), dtype=np.float32)
            position = np.arange(0, self.max_len, dtype=np.float32)[:, np.newaxis]
            pe[:, 0::2] = np.sin(position * self.rope_freqs)
            if self.d_model % 2 == 1:
                pe[:, 1::2] = np.cos(position * self.rope_freqs[:-1])
            else:
                pe[:, 1::2] = np.cos(position * self.rope_freqs)
            return pe
        return self.pe.copy()

    def apply_rope(self, Q: np.ndarray, K: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        对 Q 和 K 应用旋转位置编码（RoPE）。

        RoPE 核心思想：通过旋转将绝对位置信息编码进 Q/K，
        使得 Q^T K 的点积自然包含相对位置信息。

        旋转公式（对每一对相邻维度 2i, 2i+1）：
            q'_{2i}   = q_{2i} cos(m θ_i) + q_{2i+1} sin(m θ_i)
            q'_{2i+1} = -q_{2i} sin(m θ_i) + q_{2i+1} cos(m θ_i)
            其中 θ_i = 10000^(-2i/d_model)，m 为位置索引

        参数:
            Q: Query, shape (batch, seq_len, d_model) 或 (batch, num_heads, seq_len, d_k)
            K: Key, shape 同 Q

        返回:
            (Q_rotated, K_rotated) 旋转后的 Q 和 K，shape 同输入。
        """
        if self.method != 'rope':
            raise ValueError("apply_rope 仅在 method='rope' 时可用")

        squeeze = Q.ndim == 2
        if squeeze:
            Q = Q[np.newaxis, :, :]
            K = K[np.newaxis, :, :]

        # 处理 4D 输入 (batch, num_heads, seq_len, d_k)
        is_4d = Q.ndim == 4
        if is_4d:
            batch, heads, seq_len, d = Q.shape
            Q = Q.reshape(batch * heads, seq_len, d)
            K = K.reshape(batch * heads, seq_len, d)
        else:
            seq_len = Q.shape[1]
            d = Q.shape[2]

        # 计算旋转角度：angle[m, i] = m * theta_i
        positions = np.arange(seq_len, dtype=np.float32)
        freqs = self.rope_freqs[:d // 2]
        angles = positions[:, np.newaxis] * freqs[np.newaxis, :]  # (seq_len, d//2)

        cos_angles = np.cos(angles)  # (seq_len, d//2)
        sin_angles = np.sin(angles)  # (seq_len, d//2)

        # 对 Q 和 K 分别应用旋转
        Q_rot = self._apply_rotation(Q, cos_angles, sin_angles)
        K_rot = self._apply_rotation(K, cos_angles, sin_angles)

        if is_4d:
            Q_rot = Q_rot.reshape(batch, heads, seq_len, d)
            K_rot = K_rot.reshape(batch, heads, seq_len, d)

        if squeeze:
            Q_rot = Q_rot[0]
            K_rot = K_rot[0]

        return Q_rot, K_rot

    @staticmethod
    def _apply_rotation(
        x: np.ndarray,
        cos_angles: np.ndarray,
        sin_angles: np.ndarray,
    ) -> np.ndarray:
        """
        对输入张量应用旋转。

        参数:
            x: shape (..., seq_len, d)
            cos_angles: shape (seq_len, d//2)
            sin_angles: shape (seq_len, d//2)

        返回:
            旋转后的张量，shape 同 x。
        """
        # 将最后一维拆成偶数位和奇数位
        x_even = x[..., 0::2]  # 偶数索引维度
        x_odd = x[..., 1::2]   # 奇数索引维度

        # 广播 cos/sin 到匹配 shape
        cos_a = cos_angles
        sin_a = sin_angles
        while cos_a.ndim < x_even.ndim:
            cos_a = cos_a[np.newaxis, ...]
            sin_a = sin_a[np.newaxis, ...]

        # 旋转：(even, odd) → (even*cos + odd*sin, -even*sin + odd*cos)
        rotated_even = x_even * cos_a + x_odd * sin_a
        rotated_odd = -x_even * sin_a + x_odd * cos_a

        # 交错合并回原始维度顺序
        result = np.zeros_like(x)
        result[..., 0::2] = rotated_even
        result[..., 1::2] = rotated_odd
        return result


# ============================================================
# 工具函数
# ============================================================

def create_causal_mask(seq_len: int) -> np.ndarray:
    """
    创建上三角因果掩码（Causal Mask）。

    因果掩码用于自回归生成（Decoder），确保每个位置只能关注
    当前及之前的位置，不能"偷看"未来的 token。

    掩码形式（以 seq_len=4 为例）：
        [[  0, -inf, -inf, -inf],
         [  0,   0, -inf, -inf],
         [  0,   0,   0, -inf],
         [  0,   0,   0,   0]]

    参数:
        seq_len: 序列长度。

    返回:
        shape (seq_len, seq_len) 的掩码矩阵，float32 类型。
    """
    mask = np.triu(np.full((seq_len, seq_len), -np.inf, dtype=np.float32), k=1)
    return mask


def verify_attention_with_pytorch(
    numpy_mha: NumpyMultiHeadAttention,
    d_model: int,
    num_heads: int,
    seq_len: int,
    batch_size: int = 2,
    atol: float = 1e-5,
) -> bool:
    """
    用 PyTorch 的 nn.MultiheadAttention 验证手写实现的正确性。

    验证方式：将相同的权重复制到 PyTorch 模块中，对比前向传播输出。

    参数:
        numpy_mha: 已初始化的 NumpyMultiHeadAttention 实例。
        d_model: 模型维度。
        num_heads: 头数。
        seq_len: 序列长度。
        batch_size: 批大小。
        atol: 容差阈值（默认 1e-5）。

    返回:
        True 表示在容差范围内一致，False 表示不一致。
    """
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        print("需要安装 PyTorch 才能进行验证")
        return False

    # 创建随机输入
    np.random.seed(42)
    Q = np.random.randn(batch_size, seq_len, d_model).astype(np.float32)
    K = Q.copy()
    V = Q.copy()

    # NumPy 前向传播
    numpy_output, _ = numpy_mha.forward(Q, K, V)

    # 创建 PyTorch MHA 并复制权重
    torch_mha = nn.MultiheadAttention(d_model, num_heads, batch_first=True)

    with torch.no_grad():
        # PyTorch in_proj_weight: [W_Q; W_K; W_V] 拼接，shape (3*d_model, d_model)
        in_proj = np.concatenate(
            [numpy_mha.W_Q.T, numpy_mha.W_K.T, numpy_mha.W_V.T], axis=0
        )
        torch_mha.in_proj_weight.copy_(torch.FloatTensor(in_proj))
        torch_mha.in_proj_bias.zero_()
        # 输出投影
        torch_mha.out_proj.weight.copy_(torch.FloatTensor(numpy_mha.W_O.T))
        torch_mha.out_proj.bias.zero_()

    # PyTorch 前向传播
    torch_output, _ = torch_mha(
        torch.FloatTensor(Q),
        torch.FloatTensor(K),
        torch.FloatTensor(V),
    )
    torch_output_np = torch_output.detach().numpy()

    # 对比结果
    max_diff = np.max(np.abs(numpy_output - torch_output_np))
    passed = max_diff < atol

    print(f"[验证] NumPy vs PyTorch 多头注意力")
    print(f"  最大差异: {max_diff:.2e}")
    print(f"  容差阈值: {atol:.2e}")
    print(f"  结果: {'✓ 通过' if passed else '✗ 未通过'}")

    return passed


# ============================================================
# 主程序：演示与测试
# ============================================================

if __name__ == '__main__':
    print("=" * 60)
    print("第3章 注意力机制 — NumPy 手写实现 演示")
    print("=" * 60)

    # ────────────────────────────────────────
    # 1. 缩放点积注意力演示（3个3维向量）
    # ────────────────────────────────────────
    print("\n" + "─" * 50)
    print("1. 缩放点积注意力演示（3个3维向量）")
    print("─" * 50)

    np.random.seed(0)
    Q_demo = np.random.randn(3, 3).astype(np.float32)
    K_demo = np.random.randn(3, 3).astype(np.float32)
    V_demo = np.random.randn(3, 3).astype(np.float32)

    print(f"Q (3×3):\n{Q_demo}")
    print(f"K (3×3):\n{K_demo}")
    print(f"V (3×3):\n{V_demo}")

    sdp_attn = NumpyScaledDotProductAttention()
    output, attn_w = sdp_attn.forward(Q_demo, K_demo, V_demo)

    print(f"\n注意力权重矩阵（每行和为1）:\n{attn_w}")
    print(f"\n输出:\n{output}")

    # 手动验证第一步计算
    d_k = 3
    scale = np.sqrt(d_k)
    scores_manual = Q_demo @ K_demo.T / scale
    print(f"\n[手动验证] 缩放点积分数 QK^T/sqrt(d_k):\n{scores_manual}")

    # 反向传播演示
    grad_out = np.ones_like(output)
    d_Q, d_K, d_V = sdp_attn.backward(grad_out)
    print(f"\n反向传播 — d_Q shape: {d_Q.shape}, d_K shape: {d_K.shape}, d_V shape: {d_V.shape}")

    # ────────────────────────────────────────
    # 2. 多头注意力演示
    # ────────────────────────────────────────
    print("\n" + "─" * 50)
    print("2. 多头注意力演示（d_model=8, num_heads=4）")
    print("─" * 50)

    mha = NumpyMultiHeadAttention(d_model=8, num_heads=4)
    Q_mha = np.random.randn(2, 5, 8).astype(np.float32)
    output_mha, head_attns = mha.forward(Q_mha, Q_mha, Q_mha)

    print(f"输入 shape: {Q_mha.shape}")
    print(f"输出 shape: {output_mha.shape}")
    for i, h_attn in enumerate(head_attns):
        print(f"  头 {i}: 注意力权重 shape = {h_attn.shape}, "
              f"均值 = {h_attn.mean():.4f}, 最大值 = {h_attn.max():.4f}")

    # ────────────────────────────────────────
    # 3. 因果掩码演示
    # ────────────────────────────────────────
    print("\n" + "─" * 50)
    print("3. 因果掩码演示（seq_len=4）")
    print("─" * 50)

    causal_mask = create_causal_mask(4)
    print(f"因果掩码:\n{causal_mask}")

    Q_mask = np.random.randn(4, 3).astype(np.float32)
    K_mask = np.random.randn(4, 3).astype(np.float32)
    V_mask = np.random.randn(4, 3).astype(np.float32)

    sdp_mask = NumpyScaledDotProductAttention()
    out_no_mask, _ = sdp_mask.forward(Q_mask, K_mask, V_mask)
    out_masked, attn_masked = sdp_mask.forward(Q_mask, K_mask, V_mask, mask=causal_mask)

    print(f"\n无掩码注意力输出:\n{out_no_mask}")
    print(f"有因果掩码注意力输出:\n{out_masked}")
    print(f"因果掩码下注意力权重（上三角应为0）:\n{attn_masked}")

    # ────────────────────────────────────────
    # 4. 位置编码演示
    # ────────────────────────────────────────
    print("\n" + "─" * 50)
    print("4. 位置编码演示")
    print("─" * 50)

    pe_sin = NumpyPositionalEncoding(d_model=16, max_len=100, method='sinusoidal')
    print(f"正弦编码矩阵 shape: {pe_sin.get_encoding_matrix().shape}")

    pe_rope = NumpyPositionalEncoding(d_model=16, max_len=100, method='rope')
    Q_rope = np.random.randn(2, 10, 16).astype(np.float32)
    K_rope = np.random.randn(2, 10, 16).astype(np.float32)
    Q_rot, K_rot = pe_rope.apply_rope(Q_rope, K_rope)
    print(f"RoPE 输入 Q shape: {Q_rope.shape} → 旋转后 Q shape: {Q_rot.shape}")

    # 验证 RoPE 保持向量范数不变
    norm_before = np.linalg.norm(Q_rope, axis=-1).mean()
    norm_after = np.linalg.norm(Q_rot, axis=-1).mean()
    print(f"RoPE 旋转前后 Q 的平均范数: {norm_before:.4f} → {norm_after:.4f}（应近似相等）")

    # ────────────────────────────────────────
    # 5. 与 PyTorch 对比验证
    # ────────────────────────────────────────
    print("\n" + "─" * 50)
    print("5. 与 PyTorch 对比验证")
    print("─" * 50)

    verify_mha = NumpyMultiHeadAttention(d_model=16, num_heads=4)
    verify_attention_with_pytorch(verify_mha, d_model=16, num_heads=4, seq_len=8)
