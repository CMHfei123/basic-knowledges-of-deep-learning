"""
数据加载与预处理模块
====================
所有数据加载函数均支持三级回退机制：
1. 通过 torchvision / 网络下载
2. 使用本地缓存
3. 生成合成替代数据（并打印警告）

使用 pathlib.Path 处理路径，确保 Windows 兼容性。
"""

import warnings
from pathlib import Path
from typing import Optional, Tuple, Dict, Any

import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import torchvision
    HAS_TORCHVISION = True
except ImportError:
    HAS_TORCHVISION = False


def get_device() -> str:
    """
    自动检测可用设备（CUDA / MPS / CPU）。

    返回:
        设备字符串，如 'cuda', 'mps', 'cpu'。
    """
    if not HAS_TORCH:
        warnings.warn("PyTorch 未安装，默认使用 CPU。")
        return "cpu"

    if torch.cuda.is_available():
        device = "cuda"
        print(f"[设备] 检测到 CUDA: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
        print("[设备] 检测到 Apple MPS (Metal Performance Shaders)")
    else:
        device = "cpu"
        print("[设备] 使用 CPU")
    return device


def _generate_synthetic_mnist(n_samples: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
    """
    生成合成 MNIST 替代数据。

    生成具有手写数字特征的模拟数据：
    - 每个类别生成一个模板，添加随机偏移和噪声。

    参数:
        n_samples: 样本数量。

    返回:
        (X, y) 元组，X 形状为 (n_samples, 784)，y 形状为 (n_samples,)。
    """
    rng = np.random.RandomState(42)
    samples_per_class = n_samples // 10
    X_list, y_list = [], []

    for digit in range(10):
        # 为每个数字创建一个独特的模板模式
        template = np.zeros((28, 28), dtype=np.float32)
        # 在模板的不同位置放置不同形状
        cx, cy = 14 + digit - 5, 14  # 根据数字偏移中心
        for dx in range(-3, 4):
            for dy in range(-5, 6):
                px, py = cx + dx, cy + dy
                if 0 <= px < 28 and 0 <= py < 28:
                    # 使用高斯分布模拟笔画
                    dist = np.sqrt(dx ** 2 + dy ** 2)
                    template[px, py] = np.exp(-dist / 3.0)

        for _ in range(samples_per_class):
            # 添加随机偏移和噪声
            shift_x = rng.randint(-3, 4)
            shift_y = rng.randint(-3, 4)
            sample = np.roll(template, shift_x, axis=0)
            sample = np.roll(sample, shift_y, axis=1)
            # 添加高斯噪声
            noise = rng.normal(0, 0.1, (28, 28)).astype(np.float32)
            sample = np.clip(sample + noise, 0, 1)
            X_list.append(sample.flatten())
            y_list.append(digit)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int64)

    # 打乱数据顺序
    indices = rng.permutation(len(X))
    return X[indices], y[indices]


def _generate_synthetic_cifar10(
    n_samples: int = 1000,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    生成合成 CIFAR-10 替代数据。

    每个类别使用不同的颜色分布和空间模式。

    参数:
        n_samples: 样本数量。

    返回:
        (X, y) 元组，X 形状为 (n_samples, 3, 32, 32)，y 形状为 (n_samples,)。
    """
    rng = np.random.RandomState(42)
    samples_per_class = n_samples // 10
    X_list, y_list = [], []

    # CIFAR-10 类别颜色特征（RGB 均值）
    color_profiles = [
        (180, 50, 50),    # airplane - 偏红
        (50, 150, 50),    # automobile - 偏绿
        (50, 50, 180),    # bird - 偏蓝
        (150, 100, 50),   # cat - 偏橙
        (100, 150, 100),  # deer - 偏黄绿
        (80, 80, 160),    # dog - 偏紫蓝
        (120, 60, 60),    # frog - 暗红
        (60, 120, 120),   # horse - 偏青
        (150, 150, 50),   # ship - 偏黄
        (100, 50, 150),   # truck - 偏紫
    ]

    for cls_id, (r_mean, g_mean, b_mean) in enumerate(color_profiles):
        for _ in range(samples_per_class):
            img = np.zeros((3, 32, 32), dtype=np.float32)
            # 基础颜色
            img[0] = rng.normal(r_mean / 255.0, 0.15, (32, 32))
            img[1] = rng.normal(g_mean / 255.0, 0.15, (32, 32))
            img[2] = rng.normal(b_mean / 255.0, 0.15, (32, 32))
            # 添加空间结构（中心区域更亮）
            yy, xx = np.mgrid[0:32, 0:32]
            center_dist = np.sqrt((xx - 16) ** 2 + (yy - 16) ** 2) / 22.0
            spatial_pattern = np.exp(-center_dist)
            img += spatial_pattern * 0.2
            img = np.clip(img, 0, 1)
            X_list.append(img)
            y_list.append(cls_id)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int64)

    indices = rng.permutation(len(X))
    return X[indices], y[indices]


def _generate_synthetic_shakespeare() -> str:
    """
    生成一段示例文本作为莎士比亚数据的替代。

    返回:
        一段模拟莎士比亚风格的英文文本。
    """
    sample_text = """
First Citizen:
Before we proceed any further, hear me speak.

All:
Speak, speak.

First Citizen:
You are all resolved rather to die than to famish?

All:
Resolved. resolved.

First Citizen:
First, you know Caius Marcius is chief enemy to the people.

All:
We know't, we know't.

First Citizen:
Let us kill him, and we'll have corn at our own price.
Is't a verdict?

All:
No more talking on't; let it be done: away, away!

Second Citizen:
One word, good citizens.

First Citizen:
We are accounted poor citizens, the patricians good.
What authority surfeits on would relieve us: if they
would yield us but the superfluity, while it were
wholesome, we might guess they relieved us humanely;
but they think we are too dear: the leanness that
afflicts us, the object of our misery, is as an
inventory to particularise their abundance; our
sufferance is a gain to them. Let us revenge this with
our pikes, ere we become rakes: for the gods know I
speak this in hunger for bread, not in thirst for revenge.

To be, or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles
And by opposing end them. To die—to sleep,
No more; and by a sleep to say we end
The heart-ache and the thousand natural shocks
That flesh is heir to: 'tis a consummation
Devoutly to be wish'd. To die, to sleep;
To sleep, perchance to dream—ay, there's the rub:
For in that sleep of death what dreams may come,
When we have shuffled off this mortal coil,
Must give us pause—there's the respect
That makes calamity of so long life.
"""
    return sample_text.strip()


def load_mnist(
    data_dir: str = "./data",
    train: bool = True,
    download: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    加载 MNIST 数据集，返回 numpy 数组。

    三级回退机制：
    1. 通过 torchvision 下载
    2. 使用本地缓存（已下载过的数据）
    3. 生成合成随机数据（并警告用户）

    参数:
        data_dir: 数据存储目录。
        train: True 加载训练集，False 加载测试集。
        download: 是否允许自动下载。

    返回:
        (X, y) 元组。X 形状为 (N, 784)，值域 [0, 1]；y 形状为 (N,)，整数标签 0-9。
    """
    data_path = Path(data_dir)
    split_name = "train" if train else "test"
    cache_file = data_path / f"mnist_{split_name}.npz"

    # 第一级：尝试通过 torchvision 加载
    if HAS_TORCH and HAS_TORCHVISION:
        try:
            from torchvision import datasets, transforms
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Lambda(lambda x: x.view(-1).numpy()),
            ])
            dataset = datasets.MNIST(
                root=str(data_path),
                train=train,
                download=download,
                transform=transform,
            )
            X_list, y_list = [], []
            for img, label in dataset:
                X_list.append(img)
                y_list.append(label)
            X = np.array(X_list, dtype=np.float32)
            y = np.array(y_list, dtype=np.int64)

            # 保存到缓存
            data_path.mkdir(parents=True, exist_ok=True)
            np.savez(cache_file, X=X, y=y)
            print(f"[MNIST] 成功加载 {split_name} 集: {X.shape[0]} 个样本")
            return X, y
        except Exception as e:
            print(f"[MNIST] torchvision 加载失败: {e}")

    # 第二级：尝试加载本地缓存
    if cache_file.exists():
        print(f"[MNIST] 从本地缓存加载: {cache_file}")
        data = np.load(cache_file)
        X, y = data["X"], data["y"]
        print(f"[MNIST] 成功加载 {split_name} 集: {X.shape[0]} 个样本")
        return X, y

    # 第三级：生成合成数据
    warnings.warn(
        "[MNIST] 无法下载或加载数据，使用合成替代数据。\n"
        "合成数据仅供演示，不适用于真实训练。",
        UserWarning,
    )
    n_samples = 6000 if train else 1000
    X, y = _generate_synthetic_mnist(n_samples)
    data_path.mkdir(parents=True, exist_ok=True)
    np.savez(cache_file, X=X, y=y)
    print(f"[MNIST] 生成合成 {split_name} 集: {X.shape[0]} 个样本")
    return X, y


def load_cifar10(
    data_dir: str = "./data",
    subset_size: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    加载 CIFAR-10 数据集。

    三级回退机制：
    1. 通过 torchvision 下载
    2. 使用本地缓存
    3. 生成合成随机数据（并警告用户）

    参数:
        data_dir: 数据存储目录。
        subset_size: 子集大小，用于快速演示。None 表示加载全部数据。

    返回:
        (X, y) 元组。X 形状为 (N, 3, 32, 32)，值域 [0, 1]；y 形状为 (N,)。
    """
    data_path = Path(data_dir)
    cache_file = data_path / "cifar10_train.npz"

    # 第一级：通过 torchvision 加载
    if HAS_TORCH and HAS_TORCHVISION:
        try:
            from torchvision import datasets, transforms
            transform = transforms.Compose([
                transforms.ToTensor(),
            ])
            dataset = datasets.CIFAR10(
                root=str(data_path),
                train=True,
                download=True,
                transform=transform,
            )
            X_list, y_list = [], []
            for img, label in dataset:
                X_list.append(img.numpy())
                y_list.append(label)
            X = np.array(X_list, dtype=np.float32)
            y = np.array(y_list, dtype=np.int64)

            # 保存到缓存
            data_path.mkdir(parents=True, exist_ok=True)
            np.savez(cache_file, X=X, y=y)
            print(f"[CIFAR-10] 成功加载训练集: {X.shape[0]} 个样本")

            if subset_size is not None:
                X, y = X[:subset_size], y[:subset_size]
                print(f"[CIFAR-10] 使用子集: {X.shape[0]} 个样本")
            return X, y
        except Exception as e:
            print(f"[CIFAR-10] torchvision 加载失败: {e}")

    # 第二级：本地缓存
    if cache_file.exists():
        print(f"[CIFAR-10] 从本地缓存加载: {cache_file}")
        data = np.load(cache_file)
        X, y = data["X"], data["y"]
        print(f"[CIFAR-10] 成功加载训练集: {X.shape[0]} 个样本")
        if subset_size is not None:
            X, y = X[:subset_size], y[:subset_size]
            print(f"[CIFAR-10] 使用子集: {X.shape[0]} 个样本")
        return X, y

    # 第三级：合成数据
    warnings.warn(
        "[CIFAR-10] 无法下载或加载数据，使用合成替代数据。\n"
        "合成数据仅供演示，不适用于真实训练。",
        UserWarning,
    )
    n_samples = subset_size if subset_size else 5000
    X, y = _generate_synthetic_cifar10(n_samples)
    data_path.mkdir(parents=True, exist_ok=True)
    np.savez(cache_file, X=X, y=y)
    print(f"[CIFAR-10] 生成合成训练集: {X.shape[0]} 个样本")
    return X, y


def load_shakespeare(data_dir: str = "./data") -> str:
    """
    下载莎士比亚全集文本（用于字符级 RNN/Transformer 训练）。

    三级回退机制：
    1. 从 GitHub 下载
    2. 使用本地缓存
    3. 生成一段示例文本

    参数:
        data_dir: 数据存储目录。

    返回:
        莎士比亚文本字符串。
    """
    data_path = Path(data_dir)
    cache_file = data_path / "shakespeare.txt"
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

    # 第一级：从网络下载
    try:
        import urllib.request
        data_path.mkdir(parents=True, exist_ok=True)
        print(f"[Shakespeare] 正在从网络下载...")
        urllib.request.urlretrieve(url, str(cache_file))
        with open(cache_file, "r", encoding="utf-8") as f:
            text = f.read()
        print(f"[Shakespeare] 成功下载: {len(text)} 个字符")
        return text
    except Exception as e:
        print(f"[Shakespeare] 下载失败: {e}")

    # 第二级：本地缓存
    if cache_file.exists():
        print(f"[Shakespeare] 从本地缓存加载: {cache_file}")
        with open(cache_file, "r", encoding="utf-8") as f:
            text = f.read()
        print(f"[Shakespeare] 成功加载: {len(text)} 个字符")
        return text

    # 第三级：生成示例文本
    warnings.warn(
        "[Shakespeare] 无法下载或加载数据，使用示例替代文本。\n"
        "示例文本仅供演示，不适用于完整训练。",
        UserWarning,
    )
    text = _generate_synthetic_shakespeare()
    data_path.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"[Shakespeare] 生成示例文本: {len(text)} 个字符")
    return text


class CharTokenizer:
    """
    字符级分词器。

    将文本映射为整数序列，支持 encode（文本→整数）和 decode（整数→文本）。

    用法:
        tokenizer = CharTokenizer(text)
        ids = tokenizer.encode("hello")
        text = tokenizer.decode(ids)
    """

    def __init__(self, text: str) -> None:
        """
        参数:
            text: 用于构建词汇表的文本。
        """
        chars = sorted(set(text))
        self.vocab_size: int = len(chars)
        self._char_to_idx: Dict[str, int] = {ch: i for i, ch in enumerate(chars)}
        self._idx_to_char: Dict[int, str] = {i: ch for i, ch in enumerate(chars)}

    def encode(self, text: str) -> np.ndarray:
        """
        将文本编码为整数序列。

        参数:
            text: 输入文本字符串。

        返回:
            整数 numpy 数组，形状为 (len(text),)。
        """
        return np.array(
            [self._char_to_idx.get(ch, 0) for ch in text],
            dtype=np.int64,
        )

    def decode(self, ids: np.ndarray) -> str:
        """
        将整数序列解码为文本。

        参数:
            ids: 整数数组。

        返回:
            解码后的文本字符串。
        """
        return "".join(
            self._idx_to_char.get(int(idx), "?") for idx in ids
        )

    @property
    def char_to_idx(self) -> Dict[str, int]:
        """返回字符到索引的映射字典。"""
        return self._char_to_idx.copy()

    @property
    def idx_to_char(self) -> Dict[int, str]:
        """返回索引到字符的映射字典。"""
        return self._idx_to_char.copy()
