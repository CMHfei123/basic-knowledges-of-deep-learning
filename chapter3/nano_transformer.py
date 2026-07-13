"""
第3章 纳米级 Transformer（GPT 风格，Decoder-only）
====================================================
本模块包含 Transformer 的两种实现：
1. NumPy 手写版（Numpy 前缀）：用于理解原理，含完整反向传播
2. PyTorch 版（Torch 前缀）：用于实际训练和文本生成

包含：
- NumpyLayerNorm / NumpyFeedForward / NumpyTransformerBlock（手写版）
- TorchTransformerBlock / TorchNanoGPT / TorchKVCache（PyTorch 版）
- train_nano_gpt：训练循环
- evaluate_generation：生成质量评估

架构（Decoder-only GPT）：
    Token Embedding + Positional Embedding
    → [TransformerBlock × N]
    → LayerNorm → Linear → Softmax → Next Token Prediction
"""

import sys
import time
import numpy as np
from typing import Optional, Tuple, List, Dict
from pathlib import Path

# 添加项目根目录到 sys.path，以便导入 utils
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from chapter3.numpy_attention import NumpyMultiHeadAttention


# ============================================================
# NumPy 手写实现（用于理解原理）
# ============================================================

class NumpyLayerNorm:
    """
    Layer Normalization（层归一化）。

    公式：
        LN(x) = gamma * (x - mu) / sqrt(sigma^2 + eps) + beta
        其中 mu = mean(x, axis=-1), sigma^2 = var(x, axis=-1)

    与 Batch Normalization 的区别：
        - LayerNorm 沿特征维度归一化（对每个样本独立计算）
        - BatchNorm 沿 batch 维度归一化（对每个特征计算全 batch 的统计量）
    """

    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        """
        参数:
            d_model: 特征维度。
            eps: 防止除零的小常数。
        """
        self.d_model = d_model
        self.eps = eps
        self.gamma = np.ones(d_model, dtype=np.float32)   # 缩放参数
        self.beta = np.zeros(d_model, dtype=np.float32)   # 偏移参数
        self._cache: dict = {}
        self.d_gamma = np.zeros_like(self.gamma)
        self.d_beta = np.zeros_like(self.beta)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Layer Normalization 前向传播。

        参数:
            x: shape (..., d_model)

        返回:
            归一化后的张量，shape 同输入。
        """
        mu = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        std = np.sqrt(var + self.eps)
        x_norm = (x - mu) / std
        output = self.gamma * x_norm + self.beta

        self._cache = {'x': x, 'x_norm': x_norm, 'mu': mu, 'std': std}
        return output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        Layer Normalization 反向传播。

        参数:
            grad_output: 上游梯度。

        返回:
            输入梯度。
        """
        x = self._cache['x']
        x_norm = self._cache['x_norm']
        std = self._cache['std']
        N = x.shape[-1]

        self.d_gamma = np.sum(grad_output * x_norm, axis=tuple(range(grad_output.ndim - 1)))
        self.d_beta = np.sum(grad_output, axis=tuple(range(grad_output.ndim - 1)))

        # dx_norm = grad_output * gamma
        dx_norm = grad_output * self.gamma

        # 使用公式：dx = (1/N*std) * (N*dx_norm - sum(dx_norm) - x_norm*sum(dx_norm*x_norm))
        sum1 = np.sum(dx_norm, axis=-1, keepdims=True)
        sum2 = np.sum(dx_norm * x_norm, axis=-1, keepdims=True)
        dx = (dx_norm * N - sum1 - x_norm * sum2) / (N * std)

        return dx


class NumpyFeedForward:
    """
    前馈神经网络（Position-wise Feed-Forward Network）。

    公式：
        FFN(x) = activation(x W_1 + b_1) W_2 + b_2
        其中 W_1: (d_model, d_ff), W_2: (d_ff, d_model)

    通常 d_ff = 4 * d_model（原始 Transformer 论文设定）。

    激活函数：
        - GELU: Transformer 中主流选择，比 ReLU 更平滑
          GELU(x) ≈ x * sigmoid(1.702 * x)
        - ReLU: max(0, x)
    """

    def __init__(self, d_model: int, d_ff: int, activation: str = 'gelu') -> None:
        """
        参数:
            d_model: 输入/输出维度。
            d_ff: 中间隐藏层维度。
            activation: 激活函数，可选 'gelu' 或 'relu'。
        """
        self.d_model = d_model
        self.d_ff = d_ff
        self.activation = activation

        # Xavier 初始化
        limit1 = np.sqrt(6.0 / (d_model + d_ff))
        limit2 = np.sqrt(6.0 / (d_ff + d_model))

        self.W1 = np.random.uniform(-limit1, limit1, (d_model, d_ff)).astype(np.float32)
        self.b1 = np.zeros(d_ff, dtype=np.float32)
        self.W2 = np.random.uniform(-limit2, limit2, (d_ff, d_model)).astype(np.float32)
        self.b2 = np.zeros(d_model, dtype=np.float32)

        self._cache: dict = {}
        self.grads: dict = {}

    @staticmethod
    def _gelu(x: np.ndarray) -> np.ndarray:
        """GELU 激活函数的近似计算：GELU(x) ≈ x * sigmoid(1.702 * x)。"""
        return x * (1.0 / (1.0 + np.exp(-1.702 * x)))

    @staticmethod
    def _gelu_deriv(x: np.ndarray) -> np.ndarray:
        """GELU 导数（近似）。"""
        s = 1.0 / (1.0 + np.exp(-1.702 * x))
        return s + x * s * (1 - s) * 1.702

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        FFN 前向传播：两层全连接 + 激活函数。

        参数:
            x: shape (..., d_model)

        返回:
            shape (..., d_model)
        """
        h = np.matmul(x, self.W1) + self.b1

        if self.activation == 'gelu':
            h_act = self._gelu(h)
        else:
            h_act = np.maximum(0, h)  # ReLU

        output = np.matmul(h_act, self.W2) + self.b2

        self._cache = {'x': x, 'h': h, 'h_act': h_act}
        return output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """FFN 反向传播。"""
        x = self._cache['x']
        h = self._cache['h']
        h_act = self._cache['h_act']

        # 第二层梯度
        d_W2 = np.matmul(h_act.reshape(-1, self.d_ff).T,
                         grad_output.reshape(-1, self.d_model))
        d_b2 = grad_output.reshape(-1, self.d_model).sum(axis=0)
        d_h_act = np.matmul(grad_output, self.W2.T)

        # 激活函数梯度
        if self.activation == 'gelu':
            d_h = d_h_act * self._gelu_deriv(h)
        else:
            d_h = d_h_act * (h > 0).astype(np.float32)

        # 第一层梯度
        d_W1 = np.matmul(x.reshape(-1, self.d_model).T, d_h.reshape(-1, self.d_ff))
        d_b1 = d_h.reshape(-1, self.d_ff).sum(axis=0)
        dx = np.matmul(d_h, self.W1.T)

        self.grads = {'W1': d_W1, 'b1': d_b1, 'W2': d_W2, 'b2': d_b2}
        return dx.reshape(x.shape)

    def update(self, lr: float) -> None:
        """SGD 参数更新。"""
        self.W1 -= lr * self.grads['W1']
        self.b1 -= lr * self.grads['b1']
        self.W2 -= lr * self.grads['W2']
        self.b2 -= lr * self.grads['b2']


class NumpyTransformerBlock:
    """
    Transformer Block（NumPy 手写版，Pre-Norm 架构）。

    Pre-Norm 架构（本实现采用）：
        x → LN → Multi-Head Self-Attention → (+残差) → LN → FFN → (+残差)

    对比 Post-Norm：
        x → Multi-Head Self-Attention → (+残差) → LN → FFN → (+残差) → LN

    Pre-Norm 优势：梯度流动更稳定，训练更容易收敛（现代大模型普遍采用）。
    """

    def __init__(
        self, d_model: int, num_heads: int, d_ff: int, dropout_p: float = 0.1
    ) -> None:
        """
        参数:
            d_model: 模型维度。
            num_heads: 注意力头数。
            d_ff: FFN 隐藏层维度（通常为 4 * d_model）。
            dropout_p: Dropout 概率（NumPy 版暂不实现）。
        """
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff

        self.ln1 = NumpyLayerNorm(d_model)
        self.mha = NumpyMultiHeadAttention(d_model, num_heads)
        self.ln2 = NumpyLayerNorm(d_model)
        self.ffn = NumpyFeedForward(d_model, d_ff, activation='gelu')

        self._cache: dict = {}

    def forward(self, x: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Transformer Block 前向传播（Pre-Norm）。

        流程：
            1. x_norm1 = LayerNorm(x)
            2. attn_out = MultiHeadAttention(x_norm1, x_norm1, x_norm1, mask)
            3. x = x + attn_out（残差连接）
            4. x_norm2 = LayerNorm(x)
            5. ffn_out = FFN(x_norm2)
            6. x = x + ffn_out（残差连接）

        参数:
            x: shape (batch, seq_len, d_model) 或 (seq_len, d_model)
            mask: 可选因果掩码

        返回:
            shape 同输入
        """
        # Pre-Norm Self-Attention + 残差
        x_norm1 = self.ln1.forward(x)
        attn_out, _ = self.mha.forward(x_norm1, x_norm1, x_norm1, mask)
        x = x + attn_out  # 残差连接

        # Pre-Norm FFN + 残差
        x_norm2 = self.ln2.forward(x)
        ffn_out = self.ffn.forward(x_norm2)
        x = x + ffn_out   # 残差连接

        self._cache = {'x_input': x}
        return x

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Transformer Block 反向传播（链式法则沿残差连接传播）。"""
        # FFN 子路径
        d_ffn_out = grad_output
        d_x_norm2 = self.ffn.backward(d_ffn_out)
        d_x = grad_output + self.ln2.backward(d_x_norm2)

        # Attention 子路径
        d_attn_out = d_x
        d_x_norm1_a, d_x_norm1_k, d_x_norm1_v = self.mha.backward(d_attn_out)
        d_x_norm1 = d_x_norm1_a + d_x_norm1_k + d_x_norm1_v  # Self-Attn Q=K=V
        d_x_from_attn = self.ln1.backward(d_x_norm1)

        dx = d_x + d_x_from_attn  # 残差梯度
        return dx

    def update(self, lr: float) -> None:
        """更新所有可训练参数。"""
        self.mha.update(lr)
        self.ffn.update(lr)
        # LayerNorm 参数更新
        self.ln1.gamma -= lr * self.ln1.d_gamma
        self.ln1.beta -= lr * self.ln1.d_beta
        self.ln2.gamma -= lr * self.ln2.d_gamma
        self.ln2.beta -= lr * self.ln2.d_beta


# ============================================================
# PyTorch 实现（用于实际训练和推理）
# ============================================================

if HAS_TORCH:

    class TorchTransformerBlock(nn.Module):
        """
        Transformer Block（PyTorch 版，Pre-Norm 架构）。

        使用 nn.MultiheadAttention 实现高效注意力计算，
        支持 SDPA（Scaled Dot-Product Attention）自动加速。
        """

        def __init__(
            self, d_model: int, num_heads: int, d_ff: int, dropout_p: float = 0.1
        ) -> None:
            super().__init__()
            self.ln1 = nn.LayerNorm(d_model)
            self.attn = nn.MultiheadAttention(
                d_model, num_heads, dropout=dropout_p, batch_first=True
            )
            self.ln2 = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.GELU(),
                nn.Linear(d_ff, d_model),
                nn.Dropout(dropout_p),
            )
            self.dropout1 = nn.Dropout(dropout_p)

        def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
            """
            Pre-Norm Transformer Block 前向传播。

            参数:
                x: shape (batch, seq_len, d_model)
                mask: 可选因果掩码，bool 类型 (seq_len, seq_len)
                      True 表示被屏蔽的位置。

            返回:
                shape (batch, seq_len, d_model)
            """
            # Pre-Norm Self-Attention + 残差
            x_norm = self.ln1(x)
            attn_out, _ = self.attn(x_norm, x_norm, x_norm, attn_mask=mask)
            x = x + self.dropout1(attn_out)

            # Pre-Norm FFN + 残差
            x = x + self.ffn(self.ln2(x))
            return x

    class TorchKVCache:
        """
        KV Cache 管理器（Key-Value 缓存）。

        作用：在自回归生成中缓存已计算的 K/V 矩阵，
        每步只需计算新 token 的 Q 并与缓存的 K/V 做注意力，
        避免重复计算，大幅加速推理。

        缓存结构：
            cache[layer_idx] = (K, V)
            K shape: (batch, num_heads, seq_len_so_far, head_dim)
            V shape: (batch, num_heads, seq_len_so_far, head_dim)
        """

        def __init__(
            self,
            num_layers: int,
            num_heads: int,
            max_seq_len: int,
            head_dim: int,
        ) -> None:
            """
            参数:
                num_layers: Transformer 层数。
                num_heads: 注意力头数。
                max_seq_len: 最大缓存序列长度。
                head_dim: 每个头的维度（d_model // num_heads）。
            """
            self.num_layers = num_layers
            self.num_heads = num_heads
            self.max_seq_len = max_seq_len
            self.head_dim = head_dim
            self._cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

        def update(self, layer_idx: int, new_k: torch.Tensor, new_v: torch.Tensor) -> None:
            """
            追加新的 K/V 到缓存。

            参数:
                layer_idx: 层索引。
                new_k: 新 K 张量, shape (batch, num_heads, new_seq_len, head_dim)
                new_v: 新 V 张量, shape 同 new_k
            """
            if layer_idx in self._cache:
                old_k, old_v = self._cache[layer_idx]
                self._cache[layer_idx] = (
                    torch.cat([old_k, new_k], dim=2),
                    torch.cat([old_v, new_v], dim=2),
                )
            else:
                self._cache[layer_idx] = (new_k, new_v)

        def get(self, layer_idx: int) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
            """获取指定层缓存的 (K, V)，若不存在则返回 None。"""
            return self._cache.get(layer_idx, None)

        def reset(self) -> None:
            """清空所有层的缓存。"""
            self._cache.clear()

        def get_seq_len(self, layer_idx: int = 0) -> int:
            """获取指定层当前缓存的序列长度。"""
            if layer_idx in self._cache:
                return self._cache[layer_idx][0].shape[2]
            return 0

    class TorchNanoGPT(nn.Module):
        """
        纳米级 GPT（Decoder-only Transformer）。

        架构：
            Input Token IDs
            → Token Embedding + Positional Embedding（可学习）
            → [TransformerBlock × num_layers]
            → LayerNorm
            → Linear(d_model, vocab_size) → Logits

        特点：
            - Decoder-only 架构（与 GPT-2/3, LLaMA 相同）
            - 因果掩码（上三角屏蔽），确保自回归特性
            - 支持 KV Cache 加速推理
            - 支持 temperature 采样和 top-k 过滤
        """

        def __init__(
            self,
            vocab_size: int,
            d_model: int,
            num_heads: int,
            num_layers: int,
            d_ff: int,
            max_seq_len: int,
            dropout_p: float = 0.1,
        ) -> None:
            """
            参数:
                vocab_size: 词汇表大小。
                d_model: 模型维度（embedding 维度）。
                num_heads: 注意力头数。
                num_layers: Transformer Block 层数。
                d_ff: FFN 隐藏层维度（通常为 4 * d_model）。
                max_seq_len: 最大序列长度。
                dropout_p: Dropout 概率。
            """
            super().__init__()
            self.vocab_size = vocab_size
            self.d_model = d_model
            self.num_heads = num_heads
            self.num_layers = num_layers
            self.max_seq_len = max_seq_len
            self.d_ff = d_ff

            # Token + Positional Embedding（可学习）
            self.token_embedding = nn.Embedding(vocab_size, d_model)
            self.position_embedding = nn.Embedding(max_seq_len, d_model)

            # Transformer Blocks
            self.blocks = nn.ModuleList([
                TorchTransformerBlock(d_model, num_heads, d_ff, dropout_p)
                for _ in range(num_layers)
            ])

            # 输出层
            self.ln_final = nn.LayerNorm(d_model)
            self.output_proj = nn.Linear(d_model, vocab_size, bias=False)

            # 预注册因果掩码缓冲（非训练参数，跟随模型设备）
            self.register_buffer(
                '_causal_mask',
                torch.triu(torch.ones(max_seq_len, max_seq_len), diagonal=1).bool(),
            )

            self._init_weights()

        def _init_weights(self) -> None:
            """初始化权重：Embedding 正态分布，Linear Xavier 均匀。"""
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                elif isinstance(module, nn.Embedding):
                    nn.init.normal_(module.weight, mean=0.0, std=0.02)

        def forward(
            self, x: torch.Tensor, targets: Optional[torch.Tensor] = None
        ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            """
            前向传播。

            参数:
                x: token IDs, shape (batch, seq_len)
                targets: 目标 token IDs（可选）, shape (batch, seq_len)
                         若不为 None，同时计算交叉熵损失。

            返回:
                (logits, loss) 元组：
                    logits: shape (batch, seq_len, vocab_size)
                    loss: 交叉熵损失标量（targets 为 None 时为 None）
            """
            B, T = x.shape
            device = x.device

            # Token + Positional Embedding
            positions = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
            h = self.token_embedding(x) + self.position_embedding(positions)

            # 因果掩码（取前 T×T 子矩阵）
            causal_mask = self._causal_mask[:T, :T]

            # Transformer Blocks
            for block in self.blocks:
                h = block(h, mask=causal_mask)

            # LayerNorm + 输出投影
            h = self.ln_final(h)
            logits = self.output_proj(h)  # (batch, seq_len, vocab_size)

            loss = None
            if targets is not None:
                # 交叉熵损失：logits 展平为 (B*T, V)，targets 展平为 (B*T,)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                )

            return logits, loss

        @torch.no_grad()
        def generate(
            self,
            prompt_ids: np.ndarray,
            max_new_tokens: int = 200,
            temperature: float = 1.0,
            top_k: int = 40,
        ) -> List[int]:
            """
            文本生成（无 KV Cache 版本）。

            每步将完整序列输入模型，从头计算所有位置的注意力。
            时间复杂度：O(T^2) 每步（T 为当前序列长度）。

            采样策略：
                1. Temperature：控制分布的"锐利度"
                   - T < 1：分布更集中，倾向高概率 token（更确定性）
                   - T > 1：分布更平坦，倾向低概率 token（更随机）
                2. Top-k 过滤：只保留概率最高的 k 个 token，其余设为不可能
                   - 减少采样空间，避免生成低质量/无意义的 token

            参数:
                prompt_ids: prompt token IDs, numpy 数组 shape (seq_len,)
                max_new_tokens: 最大生成 token 数。
                temperature: 温度参数（0.1 ~ 2.0，越低越确定性）。
                top_k: 只保留 top-k 个 token 采样。

            返回:
                生成的 token ID 列表（不含 prompt）。
            """
            self.eval()
            device = next(self.parameters()).device
            ids = list(prompt_ids)

            for _ in range(max_new_tokens):
                # 截断到最大序列长度
                input_ids = torch.tensor(
                    [ids[-self.max_seq_len:]], dtype=torch.long, device=device
                )
                logits, _ = self.forward(input_ids)

                # 取最后一个时间步的 logits
                next_logits = logits[:, -1, :] / max(temperature, 1e-8)

                # Top-k 过滤：保留最大的 k 个 logits，其余设为 -inf
                if top_k > 0:
                    topk_vals, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                    threshold = topk_vals[:, -1].unsqueeze(-1)
                    next_logits = next_logits.masked_fill(next_logits < threshold, float('-inf'))

                # Softmax → 多项式采样
                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1).item()
                ids.append(next_token)

            return ids[len(prompt_ids):]

        @torch.no_grad()
        def generate_with_kv_cache(
            self,
            prompt_ids: np.ndarray,
            max_new_tokens: int = 200,
            temperature: float = 1.0,
            top_k: int = 40,
        ) -> List[int]:
            """
            带 KV Cache 的文本生成。

            KV Cache 原理：
                - 预填充阶段：将整个 prompt 输入，计算并缓存每层的 K/V
                - 逐 token 生成：每步只输入新 token
                  Q_new = x_new W_Q（仅 1 个 token）
                  K_all = [K_cached; K_new]（从缓存中拼接）
                  V_all = [V_cached; V_new]
                  Attention = softmax(Q_new K_all^T / sqrt(d_k)) V_all
                - 时间复杂度：O(T) 每步（T 为已生成总长度）

            参数:
                prompt_ids: prompt token IDs, numpy 数组 shape (seq_len,)
                max_new_tokens: 最大生成 token 数。
                temperature: 温度参数。
                top_k: top-k 过滤。

            返回:
                生成的 token ID 列表（不含 prompt）。
            """
            self.eval()
            device = next(self.parameters()).device
            head_dim = self.d_model // self.num_heads

            # 初始化 KV Cache
            kv_cache = TorchKVCache(self.num_layers, self.num_heads, self.max_seq_len, head_dim)
            generated = list(prompt_ids)

            # === 阶段 1：Prompt 预填充（一次性处理整个 prompt） ===
            prompt_len = min(len(prompt_ids), self.max_seq_len)
            prompt_tensor = torch.from_numpy(
                np.array(prompt_ids[:prompt_len], dtype=np.int64)
            ).unsqueeze(0).to(device)
            B, T = prompt_tensor.shape
            positions = torch.arange(T, device=device).unsqueeze(0)

            h = self.token_embedding(prompt_tensor) + self.position_embedding(positions)
            causal_mask = self._causal_mask[:T, :T]

            for i, block in enumerate(self.blocks):
                # Pre-Norm + Attention
                x_norm = block.ln1(h)
                # 手动调用 attention 以缓存 K/V
                q, k, v = F.linear(x_norm, block.attn.in_proj_weight, block.attn.in_proj_bias).chunk(3, dim=-1)
                # reshape 为多头格式: (B, num_heads, T, head_dim)
                q = q.view(B, T, self.num_heads, head_dim).transpose(1, 2)
                k = k.view(B, T, self.num_heads, head_dim).transpose(1, 2)
                v = v.view(B, T, self.num_heads, head_dim).transpose(1, 2)

                # 缓存 K/V
                kv_cache.update(i, k, v)

                # 缩放点积注意力
                scale = np.sqrt(head_dim)
                scores = torch.matmul(q, k.transpose(-2, -1)) / scale
                scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float('-inf'))
                attn_weights = F.softmax(scores, dim=-1)
                attn_out = torch.matmul(attn_weights, v)
                attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, self.d_model)
                attn_out = F.linear(attn_out, block.attn.out_proj.weight, block.attn.out_proj.bias)

                h = h + block.dropout1(attn_out)
                h = h + block.ffn(block.ln2(h))

            h = self.ln_final(h)
            logits = self.output_proj(h)
            next_logits = logits[:, -1, :] / max(temperature, 1e-8)

            if top_k > 0:
                topk_vals, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                threshold = topk_vals[:, -1].unsqueeze(-1)
                next_logits = next_logits.masked_fill(next_logits < threshold, float('-inf'))

            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).item()
            generated.append(next_token)

            # === 阶段 2：逐 token 生成（利用 KV Cache） ===
            for step in range(1, max_new_tokens):
                cur_pos = len(generated) - 1  # 当前位置
                if cur_pos >= self.max_seq_len:
                    break

                # 仅输入新 token
                new_token = torch.tensor(
                    [[generated[-1]]], dtype=torch.long, device=device
                )
                new_pos = torch.tensor([[cur_pos]], device=device)

                h = self.token_embedding(new_token) + self.position_embedding(new_pos)

                for i, block in enumerate(self.blocks):
                    x_norm = block.ln1(h)

                    # 计算新 token 的 Q/K/V
                    q, k_new, v_new = F.linear(
                        x_norm, block.attn.in_proj_weight, block.attn.in_proj_bias
                    ).chunk(3, dim=-1)

                    q = q.view(B, 1, self.num_heads, head_dim).transpose(1, 2)
                    k_new = k_new.view(B, 1, self.num_heads, head_dim).transpose(1, 2)
                    v_new = v_new.view(B, 1, self.num_heads, head_dim).transpose(1, 2)

                    # 追加到 KV Cache
                    kv_cache.update(i, k_new, v_new)
                    cached_k, cached_v = kv_cache.get(i)

                    # 注意力：Q_new(1) × K_all(T) → 加权 V_all(T)
                    scale = np.sqrt(head_dim)
                    scores = torch.matmul(q, cached_k.transpose(-2, -1)) / scale
                    attn_weights = F.softmax(scores, dim=-1)
                    attn_out = torch.matmul(attn_weights, cached_v)
                    attn_out = attn_out.transpose(1, 2).contiguous().view(B, 1, self.d_model)
                    attn_out = F.linear(
                        attn_out, block.attn.out_proj.weight, block.attn.out_proj.bias
                    )

                    h = h + block.dropout1(attn_out)
                    h = h + block.ffn(block.ln2(h))

                h = self.ln_final(h)
                logits = self.output_proj(h)
                next_logits = logits[:, -1, :] / max(temperature, 1e-8)

                if top_k > 0:
                    topk_vals, _ = torch.topk(
                        next_logits, min(top_k, next_logits.size(-1))
                    )
                    threshold = topk_vals[:, -1].unsqueeze(-1)
                    next_logits = next_logits.masked_fill(
                        next_logits < threshold, float('-inf')
                    )

                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1).item()
                generated.append(next_token)

            return generated[len(prompt_ids):]

        def count_parameters(self) -> int:
            """统计模型可训练参数总量。"""
            total = sum(p.numel() for p in self.parameters() if p.requires_grad)
            print(f"[NanoGPT 参数量] 总计: {total:,}")
            return total

        def estimate_mfu(self, batch_size: int, seq_len: int, dt: float) -> float:
            """
            估算 Model FLOPs Utilization（MFU）。

            MFU = 实际 FLOPs / 硬件峰值 FLOPs
            用于衡量训练效率，理想值通常在 30%-60%。

            参数:
                batch_size: 批大小。
                seq_len: 序列长度。
                dt: 一步训练耗时（秒）。

            返回:
                每 token 的估算前向 FLOPs。
            """
            # 粗略估算：Attention + FFN
            attn_flops = 4 * batch_size * seq_len * self.d_model * self.d_model * self.num_layers
            ffn_flops = 8 * batch_size * seq_len * self.d_model * self.d_ff * self.num_layers
            total_flops = attn_flops + ffn_flops
            flops_per_token = total_flops / (batch_size * seq_len)

            print(f"[MFU 估算] 前向 FLOPs/token ≈ {flops_per_token:.2e}")
            print(f"[MFU 估算] 每秒 FLOPs ≈ {total_flops / dt:.2e}")
            return flops_per_token


# ============================================================
# 训练与评估函数
# ============================================================

def train_nano_gpt(
    model,
    tokenizer,
    text_data: str,
    epochs: int = 10,
    batch_size: int = 32,
    seq_len: int = 64,
    lr: float = 3e-4,
    device: str = 'cpu',
) -> Dict[str, list]:
    """
    NanoGPT 训练循环。

    训练方式：
        1. 将文本编码为 token IDs
        2. 随机选取起始位置，切分 (seq_len+1) 长度的片段
        3. x = ids[:-1]（输入），y = ids[1:]（目标，右移一位）
        4. 使用 AdamW 优化器 + 交叉熵损失

    参数:
        model: TorchNanoGPT 模型。
        tokenizer: CharTokenizer 实例（来自 utils.data_utils）。
        text_data: 训练文本字符串。
        epochs: 训练轮数。
        batch_size: 批大小。
        seq_len: 序列长度。
        lr: 学习率（AdamW 推荐 3e-4）。
        device: 训练设备。

    返回:
        {'losses': [...]} 训练历史字典。
    """
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    # 编码文本
    all_ids = tokenizer.encode(text_data)
    n_tokens = len(all_ids)
    print(f"[训练] 文本长度: {n_tokens} tokens, 序列长度: {seq_len}")

    losses = []
    steps_per_epoch = max(1, n_tokens // (batch_size * seq_len))
    log_interval = max(1, steps_per_epoch // 5)  # 每 epoch 打印 5 次

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0

        for step in range(steps_per_epoch):
            # 随机采样训练片段
            starts = np.random.randint(0, n_tokens - seq_len, size=batch_size)
            x_batch = np.stack([all_ids[s:s + seq_len] for s in starts])
            y_batch = np.stack([all_ids[s + 1:s + 1 + seq_len] for s in starts])

            x_tensor = torch.LongTensor(x_batch).to(device)
            y_tensor = torch.LongTensor(y_batch).to(device)

            optimizer.zero_grad()
            _, loss = model(x_tensor, targets=y_tensor)
            loss.backward()
            # 梯度裁剪（防止梯度爆炸）
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()
            losses.append(loss.item())

            if (step + 1) % log_interval == 0:
                print(
                    f"  Epoch [{epoch + 1}/{epochs}] "
                    f"Step [{step + 1}/{steps_per_epoch}] "
                    f"Loss: {loss.item():.4f}"
                )

        avg_loss = epoch_loss / steps_per_epoch
        print(f"Epoch [{epoch + 1}/{epochs}] 平均 Loss: {avg_loss:.4f}")

    return {'losses': losses}


def evaluate_generation(
    model,
    tokenizer,
    prompt: str = "ROMEO:",
    max_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 40,
) -> Dict[str, str]:
    """
    评估文本生成质量。

    参数:
        model: TorchNanoGPT 模型。
        tokenizer: CharTokenizer 实例。
        prompt: 生成 prompt 字符串。
        max_tokens: 最大生成 token 数。
        temperature: 温度参数。
        top_k: top-k 过滤参数。

    返回:
        {'generated_text': str, 'prompt': str} 字典。
    """
    model.eval()
    prompt_ids = tokenizer.encode(prompt)

    generated_ids = model.generate(
        prompt_ids, max_new_tokens=max_tokens, temperature=temperature, top_k=top_k
    )

    all_ids = np.concatenate([prompt_ids, np.array(generated_ids, dtype=np.int64)])
    generated_text = tokenizer.decode(all_ids)

    print(f"[生成结果] Prompt: {repr(prompt)}")
    print(f"[生成结果] 全文:\n{generated_text}")

    return {'generated_text': generated_text, 'prompt': prompt}


# ============================================================
# 主程序：演示与测试
# ============================================================

if __name__ == '__main__':
    print("=" * 60)
    print("第3章 纳米级 Transformer（NanoGPT）演示")
    print("=" * 60)

    if not HAS_TORCH:
        print("需要安装 PyTorch 才能运行此演示")
        sys.exit(1)

    # 创建小型 NanoGPT
    vocab_size = 100
    d_model = 64
    num_heads = 4
    num_layers = 2
    d_ff = 256  # 4 * d_model
    max_seq_len = 128

    model = TorchNanoGPT(
        vocab_size=vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        d_ff=d_ff,
        max_seq_len=max_seq_len,
    )

    # 打印模型结构和参数量
    print(f"\n模型配置:")
    print(f"  vocab_size={vocab_size}, d_model={d_model}, num_heads={num_heads}")
    print(f"  num_layers={num_layers}, d_ff={d_ff}, max_seq_len={max_seq_len}")
    print(f"\n模型结构:\n{model}")
    param_count = model.count_parameters()

    # 前向传播测试
    print(f"\n{'─' * 50}")
    print("前向传播测试")
    print(f"{'─' * 50}")
    batch_size = 4
    seq_len = 32
    x_test = torch.randint(0, vocab_size, (batch_size, seq_len))
    y_test = torch.randint(0, vocab_size, (batch_size, seq_len))
    logits, loss = model(x_test, targets=y_test)
    print(f"输入 shape: {x_test.shape}")
    print(f"输出 logits shape: {logits.shape}")
    print(f"交叉熵损失: {loss.item():.4f}")
    # 随机初始化的交叉熵应接近 -log(1/vocab_size) = log(vocab_size)
    expected_loss = np.log(vocab_size)
    print(f"期望随机初始化损失 ≈ {expected_loss:.4f}")

    # 生成测试
    print(f"\n{'─' * 50}")
    print("生成测试（无 KV Cache）")
    print(f"{'─' * 50}")
    prompt_ids = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    gen_tokens = 20
    t0 = time.time()
    gen_ids = model.generate(prompt_ids, max_new_tokens=gen_tokens, temperature=1.0, top_k=10)
    t1 = time.time()
    print(f"生成 {len(gen_ids)} 个 tokens, 耗时: {t1 - t0:.4f}s")
    print(f"生成的 token IDs: {gen_ids}")

    # KV Cache 生成测试
    print(f"\n{'─' * 50}")
    print("生成测试（带 KV Cache）")
    print(f"{'─' * 50}")
    torch.manual_seed(42)
    t0 = time.time()
    gen_ids_kv = model.generate_with_kv_cache(
        prompt_ids, max_new_tokens=gen_tokens, temperature=1.0, top_k=10
    )
    t1 = time.time()
    print(f"生成 {len(gen_ids_kv)} 个 tokens, 耗时: {t1 - t0:.4f}s")
    print(f"生成的 token IDs: {gen_ids_kv}")

    # 速度对比（更长的生成序列才能体现 KV Cache 优势）
    print(f"\n{'─' * 50}")
    print("速度对比（生成长序列）")
    print(f"{'─' * 50}")
    long_gen = 50

    t0 = time.time()
    model.generate(prompt_ids, max_new_tokens=long_gen, temperature=1.0, top_k=10)
    t_no_kv = time.time() - t0

    t0 = time.time()
    model.generate_with_kv_cache(prompt_ids, max_new_tokens=long_gen, temperature=1.0, top_k=10)
    t_kv = time.time() - t0

    print(f"无 KV Cache: {t_no_kv:.4f}s")
    print(f"有 KV Cache: {t_kv:.4f}s")
    if t_kv > 0:
        print(f"速度比: {t_no_kv / t_kv:.2f}x")

    # NumPy Transformer Block 快速测试
    print(f"\n{'─' * 50}")
    print("NumPy TransformerBlock 快速测试")
    print(f"{'─' * 50}")
    np_block = NumpyTransformerBlock(d_model=16, num_heads=4, d_ff=64)
    x_np = np.random.randn(2, 8, 16).astype(np.float32)
    from chapter3.numpy_attention import create_causal_mask
    mask_np = create_causal_mask(8)
    out_np = np_block.forward(x_np, mask=mask_np)
    print(f"NumPy TransformerBlock 输入: {x_np.shape} → 输出: {out_np.shape}")

    # 反向传播测试
    grad_np = np.ones_like(out_np)
    dx_np = np_block.backward(grad_np)
    print(f"反向传播梯度 shape: {dx_np.shape}")

    # 参数更新测试
    np_block.update(lr=0.001)
    print("参数更新完成（lr=0.001）")
