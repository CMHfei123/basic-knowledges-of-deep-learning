"""
通用训练循环模块
================
兼容手写 NumPy 模型和 PyTorch nn.Module 模型的训练、评估与梯度检验。
"""

from typing import Optional, Dict, Any, Tuple, Union, List
import numpy as np

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


def _is_numpy_model(model) -> bool:
    """判断是否为手写 NumPy 模型（具有 forward/backward/update 方法）。"""
    return (
        hasattr(model, "forward")
        and hasattr(model, "backward")
        and hasattr(model, "update")
    )


def _is_pytorch_model(model) -> bool:
    """判断是否为 PyTorch nn.Module 模型。"""
    if HAS_TORCH:
        return isinstance(model, nn.Module)
    return False


def train_loop(
    model,
    train_data: Tuple[np.ndarray, np.ndarray],
    epochs: int,
    lr: float,
    batch_size: int = 32,
    optimizer: str = "sgd",
    device: str = "cpu",
    verbose: bool = True,
    scheduler: Optional[Any] = None,
) -> Dict[str, List[float]]:
    """
    通用训练循环，自动检测模型类型并走不同的训练路径。

    支持两种模型类型：
    - NumPy 手写模型：需具有 forward(x)、backward(y)、update(lr) 方法
    - PyTorch nn.Module：使用标准 PyTorch 训练流程

    参数:
        model: 模型对象。
        train_data: (X, y) 元组，X 和 y 为 numpy 数组。
        epochs: 训练轮数。
        lr: 学习率。
        batch_size: 批大小。
        optimizer: 优化器名称（仅 PyTorch 模型使用），可选 'sgd', 'adam', 'adamw'。
        device: 训练设备（仅 PyTorch 模型使用）。
        verbose: 是否打印训练信息。
        scheduler: 学习率调度器（可选，仅 PyTorch 模型使用）。

    返回:
        字典 {'losses': [...], 'accuracies': [...]}。
    """
    X, y = train_data

    if _is_numpy_model(model):
        return _train_numpy(model, X, y, epochs, lr, batch_size, verbose)
    elif _is_pytorch_model(model):
        return _train_pytorch(
            model, X, y, epochs, lr, batch_size, optimizer, device, verbose, scheduler
        )
    else:
        raise TypeError(
            f"不支持的模型类型: {type(model)}。\n"
            "请提供具有 forward/backward/update 方法的 NumPy 模型，"
            "或 PyTorch nn.Module 模型。"
        )


def _train_numpy(
    model,
    X: np.ndarray,
    y: np.ndarray,
    epochs: int,
    lr: float,
    batch_size: int,
    verbose: bool,
) -> Dict[str, List[float]]:
    """NumPy 手写模型的训练循环。"""
    losses = []
    accuracies = []
    n_samples = X.shape[0]

    iterator = range(epochs)
    if HAS_TQDM and verbose:
        iterator = tqdm(iterator, desc="训练进度", unit="epoch")

    for epoch in iterator:
        # 打乱数据
        indices = np.random.permutation(n_samples)
        X_shuffled = X[indices]
        y_shuffled = y[indices]

        epoch_loss = 0.0
        epoch_correct = 0
        n_batches = 0

        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            X_batch = X_shuffled[start:end]
            y_batch = y_shuffled[start:end]

            # 前向传播
            output = model.forward(X_batch)

            # 计算损失（交叉熵）
            batch_loss = _numpy_cross_entropy_loss(output, y_batch)
            epoch_loss += batch_loss

            # 计算准确率
            if output.ndim > 1 and output.shape[1] > 1:
                preds = np.argmax(output, axis=1)
            else:
                preds = (output > 0.5).astype(int).flatten()
            epoch_correct += np.sum(preds == y_batch)

            # 反向传播 + 参数更新
            model.backward(y_batch)
            model.update(lr)
            n_batches += 1

        avg_loss = epoch_loss / n_batches
        accuracy = epoch_correct / n_samples
        losses.append(avg_loss)
        accuracies.append(accuracy)

        if verbose:
            msg = f"Epoch [{epoch + 1}/{epochs}] Loss: {avg_loss:.4f} Acc: {accuracy:.4f}"
            if HAS_TQDM:
                iterator.set_description(msg)
            else:
                print(msg)

    return {"losses": losses, "accuracies": accuracies}


def _numpy_cross_entropy_loss(output: np.ndarray, y: np.ndarray) -> float:
    """计算 NumPy 交叉熵损失。"""
    # 确保 output 是概率形式
    if output.ndim == 1 or output.shape[1] == 1:
        # 二分类
        output = output.flatten()
        output = np.clip(output, 1e-7, 1 - 1e-7)
        loss = -np.mean(y * np.log(output) + (1 - y) * np.log(1 - output))
    else:
        # 多分类
        n = output.shape[0]
        output_clipped = np.clip(output, 1e-7, 1 - 1e-7)
        loss = -np.sum(np.log(output_clipped[np.arange(n), y.astype(int)])) / n
    return float(loss)


def _train_pytorch(
    model,
    X: np.ndarray,
    y: np.ndarray,
    epochs: int,
    lr: float,
    batch_size: int,
    optimizer_name: str,
    device: str,
    verbose: bool,
    scheduler: Optional[Any] = None,
) -> Dict[str, List[float]]:
    """PyTorch nn.Module 模型的训练循环。"""
    model = model.to(device)

    # 创建优化器
    optimizer_name = optimizer_name.lower()
    if optimizer_name == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=lr)
    elif optimizer_name == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    elif optimizer_name == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=lr)
    else:
        raise ValueError(f"不支持的优化器: {optimizer_name}，可选: sgd, adam, adamw")

    # 损失函数
    if y.ndim == 1 and y.max() > 1:
        criterion = nn.CrossEntropyLoss()
        is_classification = True
    elif y.ndim == 1:
        criterion = nn.CrossEntropyLoss()
        is_classification = True
    else:
        criterion = nn.MSELoss()
        is_classification = False

    # 转换为 Tensor
    X_tensor = torch.FloatTensor(X)
    y_tensor = torch.LongTensor(y) if is_classification else torch.FloatTensor(y)

    losses = []
    accuracies = []
    n_samples = X.shape[0]

    iterator = range(epochs)
    if HAS_TQDM and verbose:
        iterator = tqdm(iterator, desc="训练进度", unit="epoch")

    for epoch in iterator:
        model.train()
        indices = torch.randperm(n_samples)

        epoch_loss = 0.0
        epoch_correct = 0
        n_batches = 0

        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            batch_idx = indices[start:end]

            X_batch = X_tensor[batch_idx].to(device)
            y_batch = y_tensor[batch_idx].to(device)

            opt.zero_grad()
            output = model(X_batch)
            loss = criterion(output, y_batch)
            loss.backward()
            opt.step()

            epoch_loss += loss.item()

            if is_classification:
                preds = output.argmax(dim=1)
                epoch_correct += (preds == y_batch).sum().item()

            n_batches += 1

        avg_loss = epoch_loss / n_batches
        accuracy = epoch_correct / n_samples if is_classification else 0.0
        losses.append(avg_loss)
        accuracies.append(accuracy)

        if scheduler is not None:
            scheduler.step()

        if verbose:
            msg = f"Epoch [{epoch + 1}/{epochs}] Loss: {avg_loss:.4f} Acc: {accuracy:.4f}"
            if HAS_TQDM:
                iterator.set_description(msg)
            else:
                print(msg)

    return {"losses": losses, "accuracies": accuracies}


def evaluate(
    model,
    test_data: Tuple[np.ndarray, np.ndarray],
    device: str = "cpu",
) -> Dict[str, float]:
    """
    评估模型，返回准确率和损失。

    参数:
        model: 模型对象（NumPy 手写模型或 PyTorch 模型）。
        test_data: (X, y) 元组。
        device: 评估设备（仅 PyTorch 模型使用）。

    返回:
        字典 {'accuracy': float, 'loss': float}。
    """
    X, y = test_data

    if _is_numpy_model(model):
        output = model.forward(X)
        loss = _numpy_cross_entropy_loss(output, y)
        if output.ndim > 1 and output.shape[1] > 1:
            preds = np.argmax(output, axis=1)
        else:
            preds = (output > 0.5).astype(int).flatten()
        accuracy = float(np.mean(preds == y))
        return {"accuracy": accuracy, "loss": loss}

    elif _is_pytorch_model(model):
        model = model.to(device)
        model.eval()

        X_tensor = torch.FloatTensor(X).to(device)

        # 自动判断分类/回归
        if y.ndim == 1 and y.max() > 1:
            criterion = nn.CrossEntropyLoss()
            is_classification = True
        elif y.ndim == 1:
            criterion = nn.CrossEntropyLoss()
            is_classification = True
        else:
            criterion = nn.MSELoss()
            is_classification = False

        y_tensor = (
            torch.LongTensor(y).to(device)
            if is_classification
            else torch.FloatTensor(y).to(device)
        )

        with torch.no_grad():
            output = model(X_tensor)
            loss = criterion(output, y_tensor).item()

            if is_classification:
                preds = output.argmax(dim=1)
                accuracy = (preds == y_tensor).float().mean().item()
            else:
                accuracy = 0.0

        return {"accuracy": accuracy, "loss": loss}

    else:
        raise TypeError(f"不支持的模型类型: {type(model)}")


def gradient_check(
    model,
    x: np.ndarray,
    y: np.ndarray,
    eps: float = 1e-5,
) -> Tuple[float, bool]:
    """
    数值梯度检验（中心差分法）。

    对比手写 NumPy 模型的解析梯度和数值梯度，验证反向传播实现是否正确。

    参数:
        model: 具有 forward/backward 方法的 NumPy 手写模型。
        x: 单个输入样本（或一小批样本）。
        y: 对应的标签。
        eps: 数值微分的扰动值。

    返回:
        (max_diff, passed) 元组：
            max_diff: 解析梯度与数值梯度之间的最大差异。
            passed: 是否通过检验（差异 < 1e-4）。

    注意:
        仅支持 NumPy 手写模型，不支持 PyTorch 模型。
    """
    if not _is_numpy_model(model):
        raise TypeError(
            "gradient_check 仅支持具有 forward/backward 方法的 NumPy 手写模型。"
        )

    # 确保 x 是二维数组
    if x.ndim == 1:
        x = x.reshape(1, -1)
    if isinstance(y, (int, float)):
        y = np.array([y])

    # 获取解析梯度
    model.forward(x)
    model.backward(y)

    # 收集所有可训练参数及其梯度
    if hasattr(model, "get_gradients"):
        param_grads = model.get_gradients()
    elif hasattr(model, "grads"):
        param_grads = model.grads
    else:
        raise AttributeError(
            "模型需要具有 get_gradients() 方法或 grads 属性来返回解析梯度。"
        )

    # 收集所有参数引用
    if hasattr(model, "get_parameters"):
        params = model.get_parameters()
    elif hasattr(model, "params"):
        params = model.params
    else:
        raise AttributeError(
            "模型需要具有 get_parameters() 方法或 params 属性来访问参数。"
        )

    max_diff = 0.0

    for key in params:
        param = params[key]
        analytical_grad = param_grads[key]

        # 展平以统一处理
        param_flat = param.flatten()
        grad_flat = analytical_grad.flatten()

        for i in range(len(param_flat)):
            # 保存原始值
            original = param_flat[i]

            # f(θ + ε)
            param_flat[i] = original + eps
            param[:] = param_flat.reshape(param.shape)
            loss_plus = _compute_scalar_loss(model, x, y)

            # f(θ - ε)
            param_flat[i] = original - eps
            param[:] = param_flat.reshape(param.shape)
            loss_minus = _compute_scalar_loss(model, x, y)

            # 恢复原始值
            param_flat[i] = original
            param[:] = param_flat.reshape(param.shape)

            # 中心差分
            numerical_grad = (loss_plus - loss_minus) / (2 * eps)
            diff = abs(grad_flat[i] - numerical_grad)
            max_diff = max(max_diff, diff)

    passed = max_diff < 1e-4
    if passed:
        print(f"[梯度检验] 通过！最大差异: {max_diff:.2e}")
    else:
        print(f"[梯度检验] 失败！最大差异: {max_diff:.2e}（阈值: 1e-4）")

    return max_diff, passed


def _compute_scalar_loss(model, x: np.ndarray, y: np.ndarray) -> float:
    """计算标量损失值（用于梯度检验）。"""
    output = model.forward(x)
    return _numpy_cross_entropy_loss(output, y)


def count_parameters(model) -> int:
    """
    统计模型参数量。

    支持 NumPy 手写模型和 PyTorch nn.Module 模型。

    参数:
        model: 模型对象。

    返回:
        参数总数（整数）。
    """
    if _is_pytorch_model(model):
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[参数量] 总计: {total:,}  可训练: {trainable:,}")
        return total

    # NumPy 手写模型
    if hasattr(model, "get_parameters"):
        params = model.get_parameters()
    elif hasattr(model, "params"):
        params = model.params
    else:
        raise AttributeError(
            "模型需要具有 get_parameters() 方法或 params 属性来统计参数。"
        )

    total = 0
    for key, param in params.items():
        if isinstance(param, np.ndarray):
            total += param.size
        else:
            total += np.prod(np.shape(param))

    print(f"[参数量] 总计: {total:,}")
    return int(total)
