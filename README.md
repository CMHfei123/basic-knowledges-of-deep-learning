# 深度学习基础教程

> 从零开始，系统掌握深度学习的理论基础与实践技能

## 📚 教程概览

本教程采用**理论+实践**的教学方式，通过三个递进章节，从神经网络基础到 Transformer 前沿，带你建立完整的深度学习知识体系。

所有核心算法均提供**纯 NumPy 手写实现**，让你深入理解底层原理；同时配套 **PyTorch 实现**用于对比验证和实际训练。

### 学习路线图

```
第1章（理论基础）──→ 第2章（经典架构）──→ 第3章（前沿技术）
神经网络与反向传播    DNN/CNN/RNN/LSTM    Transformer 与注意力
```

---

## 📂 目录结构

```
深度学习基础/
├── README.md                          # 本文件 — 总体目录与学习指南
├── requirements.txt                   # Python 依赖
│
├── chapter1/                          # 第1章：神经网络与反向传播
│   ├── ch1_neural_networks.ipynb      # 交互式 Notebook（主教程）
│   ├── numpy_nn.py                    # 纯 NumPy 手写神经网络
│   └── __init__.py
│
├── chapter2/                          # 第2章：基本模块 DNN/CNN/RNN/LSTM
│   ├── ch2_basic_modules.ipynb        # 交互式 Notebook（主教程）
│   ├── numpy_conv2d.py                # 手写卷积层（im2col）
│   ├── numpy_lstm.py                  # 手写 LSTM/GRU/RNN
│   └── pytorch_models.py             # PyTorch 分类器模型集合
│
├── chapter3/                          # 第3章：Transformer 与注意力机制
│   ├── ch3_transformer.ipynb          # 交互式 Notebook（主教程）
│   ├── numpy_attention.py             # 手写注意力机制
│   ├── nano_transformer.py            # NanoGPT（PyTorch）
│   └── __init__.py
│
├── utils/                             # 共享工具库
│   ├── __init__.py
│   ├── data_utils.py                  # 数据加载（MNIST/CIFAR-10/Shakespeare）
│   ├── training.py                    # 通用训练循环（兼容 NumPy/PyTorch）
│   └── visualization.py              # 可视化工具（中文图表）
│
└── solutions/                         # 练习题参考答案
    ├── __init__.py
    ├── ch1_solutions.py               # 第1章练习答案
    ├── ch2_solutions.py               # 第2章练习答案
    └── ch3_solutions.py               # 第3章练习答案
```

---

## 🚀 快速开始

### 环境要求

- Python >= 3.8
- 主要依赖：

| 库 | 版本 | 用途 |
|---|---|---|
| numpy | >= 1.24.0 | 数值计算（手写实现核心） |
| matplotlib | >= 3.7.0 | 数据可视化 |
| torch | >= 2.0.0 | PyTorch 对比与训练 |
| torchvision | >= 0.15.0 | 数据集加载 |
| tqdm | >= 4.65.0 | 训练进度条 |
| jupyter | >= 1.0.0 | 交互式 Notebook |

### 安装步骤

```bash
# 1. 克隆或下载项目
cd 深度学习基础

# 2. 安装依赖
pip install -r requirements.txt

# 3. 启动 Jupyter
jupyter notebook
```

### 使用方式

1. 在 Jupyter 中按顺序打开各章 Notebook
2. 每个 Notebook 包含理论讲解 + 代码演示 + 练习题
3. 练习题在 Notebook 末尾，尝试独立完成后再对照答案

---

## 📖 章节详情

### 第1章：神经网络与反向传播

| 项目 | 内容 |
|------|------|
| **Notebook** | [ch1_neural_networks.ipynb](chapter1/ch1_neural_networks.ipynb) |
| **核心代码** | [numpy_nn.py](chapter1/numpy_nn.py) |
| **预计学时** | 6-8 小时 |

**知识覆盖：**

| 主题 | 关键内容 |
|------|----------|
| 神经元模型 | 线性变换 + 非线性激活：$y = \sigma(Wx + b)$ |
| 激活函数 | Sigmoid, ReLU, GELU, Swish, Tanh, Softmax |
| 损失函数 | MSE, Cross-Entropy, Binary Cross-Entropy |
| 前向传播 | 逐层计算，保存中间值用于反向传播 |
| 反向传播 | 链式法则逐层回传梯度 |
| 权重初始化 | Xavier, He, Zero, Random |
| 优化器 | SGD, Momentum, Adam, AdamW |
| 学习率调度 | Cosine Annealing, ReduceOnPlateau |
| BatchNorm | 批归一化加速训练 |
| Dropout | 随机丢弃防止过拟合 |

**实战项目**：MNIST 手写数字识别（纯 NumPy 从零训练）

**练习题**：
1. 网络结构探索 — 对比不同深度/宽度的效果
2. 自定义 Mish 激活函数 — 实现并与 ReLU 对比
3. 学习率搜索 — 找到最佳学习率

---

### 第2章：基本模块 DNN/CNN/RNN/LSTM

| 项目 | 内容 |
|------|------|
| **Notebook** | [ch2_basic_modules.ipynb](chapter2/ch2_basic_modules.ipynb) |
| **核心代码** | [numpy_conv2d.py](chapter2/numpy_conv2d.py), [numpy_lstm.py](chapter2/numpy_lstm.py), [pytorch_models.py](chapter2/pytorch_models.py) |
| **预计学时** | 8-10 小时 |

**知识覆盖：**

| 主题 | 关键内容 |
|------|----------|
| DNN/MLP | 全连接网络，参数爆炸问题 |
| CNN 卷积 | im2col 向量化，局部感受野，权重共享 |
| 池化层 | Max Pooling, Average Pooling |
| 输出尺寸公式 | $H_{out} = (H_{in} - K + 2P) / S + 1$ |
| RNN | 隐藏状态递推，BPTT 梯度消失 |
| LSTM | 门控机制（遗忘门/输入门/输出门），细胞状态 |
| GRU | 重置门 + 更新门，LSTM 的简化版 |
| 混合架构 | CNN+LSTM 结合空间与序列建模 |

**实战项目**：CIFAR-10 图像分类器（CNN + CNN-LSTM 混合模型）

**练习题**：
1. Padding 计算 — 推导 same padding 公式
2. LSTM Peephole 连接 — 让门直接访问细胞状态
3. CNN+GRU 混合模型 — 与 CNN+LSTM 对比

---

### 第3章：Transformer 与注意力机制

| 项目 | 内容 |
|------|------|
| **Notebook** | [ch3_transformer.ipynb](chapter3/ch3_transformer.ipynb) |
| **核心代码** | [numpy_attention.py](chapter3/numpy_attention.py), [nano_transformer.py](chapter3/nano_transformer.py) |
| **预计学时** | 8-10 小时 |

**知识覆盖：**

| 主题 | 关键内容 |
|------|----------|
| 自注意力 | $Attention(Q,K,V) = softmax(QK^T / \sqrt{d_k})V$ |
| 多头注意力 | 在不同子空间捕捉不同关系 |
| 位置编码 | Sinusoidal, Learnable, RoPE |
| 因果掩码 | 上三角屏蔽，确保自回归 |
| Transformer Block | MHA + Add&Norm + FFN + Add&Norm |
| GPT 架构 | Decoder-only Transformer |
| KV Cache | 缓存 K/V 将生成复杂度从 $O(T^2)$ 降至 $O(T)$ |
| 采样策略 | Temperature, Top-k, Top-p (nucleus) |

**实战项目**：NanoGPT 文本生成（莎士比亚风格）

**练习题**：
1. 修改 head 数量 — 保持 d_model=128，对比 1/2/4/8 头
2. BPE Tokenizer — 实现字节对编码替换字符级分词
3. Top-p 采样 — 实现 nucleus sampling 并与 top-k 对比

---

## 🛠 共享工具库

`utils/` 目录包含三个通用工具模块，被所有章节共享使用：

| 模块 | 文件 | 主要功能 |
|------|------|----------|
| **数据工具** | [data_utils.py](utils/data_utils.py) | `load_mnist()`, `load_cifar10()`, `load_shakespeare()`, `CharTokenizer` |
| **训练工具** | [training.py](utils/training.py) | `train_loop()` 兼容 NumPy/PyTorch, `evaluate()`, `gradient_check()`, `count_parameters()` |
| **可视化工具** | [visualization.py](utils/visualization.py) | `plot_loss_curve()`, `plot_accuracy()`, `plot_attention_heatmap()`, `plot_confusion_matrix()` 等 |

### 数据加载

所有数据加载函数支持三级回退：
1. 通过 torchvision / 网络下载
2. 使用本地缓存
3. 生成合成替代数据（并打印警告）

### 训练循环

`train_loop()` 自动检测模型类型（NumPy 手写模型 或 PyTorch `nn.Module`），提供统一的训练接口。

---

## 📝 练习题答案

`solutions/` 目录包含各章节 Notebook 中练习题的参考实现：

| 文件 | 对应章节 | 练习内容 |
|------|----------|----------|
| [ch1_solutions.py](solutions/ch1_solutions.py) | 第1章 | 网络结构探索、Mish 激活函数、学习率搜索 |
| [ch2_solutions.py](solutions/ch2_solutions.py) | 第2章 | Padding 计算、LSTM Peephole、CNN+GRU 混合模型 |
| [ch3_solutions.py](solutions/ch3_solutions.py) | 第3章 | Head 数量实验、BPE Tokenizer、Top-p 采样 |

每道题包含：
- 详细的中文注释解释解题思路
- 可独立运行的完整代码
- 训练曲线或对比可视化

---

## 📚 推荐学习顺序

1. **先通读本 README**，了解整体结构和文件组织
2. **按顺序学习第1→2→3章**的 Notebook：
   - 每章先阅读理论部分（Markdown 单元格）
   - 跟着运行代码单元格，理解实现细节
3. **每章完成后，尝试独立完成练习题**
4. **对照 `solutions/` 中的参考答案**，检查思路是否正确
5. 学完三章后，回顾各章的**知识覆盖表**，查漏补缺

---

## 🔗 参考资源

- [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) — GPT 训练/推理极简实现
- [geohot/tinygrad](https://github.com/geohot/tinygrad) — 极简深度学习框架
- [karpathy/minbpe](https://github.com/karpathy/minbpe) — BPE Tokenizer 极简实现
- [huggingface/transformers](https://github.com/huggingface/transformers) — 工业级 Transformer 库
- [3Blue1Brown 神经网络系列](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) — 直觉化视频讲解

---

## 📄 许可

本教程仅供学习参考使用。
