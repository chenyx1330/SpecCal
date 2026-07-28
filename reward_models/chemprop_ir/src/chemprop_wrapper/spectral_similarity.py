from typing import Optional, Sequence

import numpy as np


def _gaussian_kernel1d(sigma: float, radius: Optional[int] = None) -> np.ndarray:
    if sigma <= 0:
        raise ValueError("Gaussian sigma must be > 0.")
    if radius is None:
        radius = max(1, int(4.0 * sigma + 0.5))
    if radius < 1:
        raise ValueError("Gaussian kernel radius must be >= 1.")

    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(x * x) / (2.0 * sigma * sigma))
    kernel /= np.sum(kernel)
    return kernel


def _smooth_spectrum_gaussian(values: Sequence[float], sigma: float, radius: Optional[int] = None) -> np.ndarray:
    arr = np.array(values, dtype=np.float64)
    if sigma <= 0:
        return arr

    kernel = _gaussian_kernel1d(sigma=sigma, radius=radius)
    pad = len(kernel) // 2
    padded = np.pad(arr, (pad, pad), mode="reflect")
    return np.convolve(padded, kernel, mode="valid")

#归一化
def _normalize_spectrum(values: Sequence[float]) -> np.ndarray:
    arr = np.array(values, dtype=np.float64)
    max_val = np.max(arr)
    if max_val > 0:
        arr = arr / max_val
    epsilon = 1e-10
    return np.maximum(arr, epsilon)


def _spectral_information_divergence(
    predicted: Sequence[float],
    target: Sequence[float],
    gaussian_sigma: float = 0.0,
    gaussian_radius: Optional[int] = None,
) -> float:
    if len(predicted) != len(target):
        raise ValueError("Predicted and target IR spectra must have the same length.")

    pred_arr = np.array(predicted, dtype=np.float64)
    targ_arr = np.array(target, dtype=np.float64)
    valid_mask = (~np.isnan(pred_arr)) & (~np.isnan(targ_arr))
    if not np.any(valid_mask):
        raise ValueError("No valid points left for SID after masking.")

    pred = pred_arr[valid_mask]
    targ = targ_arr[valid_mask]

    # Apply optional Gaussian convolution smoothing before SID.
    pred = _smooth_spectrum_gaussian(pred, sigma=gaussian_sigma, radius=gaussian_radius)
    targ = _smooth_spectrum_gaussian(targ, sigma=gaussian_sigma, radius=gaussian_radius)

    pred = _normalize_spectrum(pred)
    targ = _normalize_spectrum(targ)

    p = pred / np.sum(pred)
    q = targ / np.sum(targ)
    sid = np.sum(p * np.log(p / q)) + np.sum(q * np.log(q / p))
    return float(sid)


def calculate_sid_score(
    predicted_ir: Sequence[float],
    target_ir: Sequence[float],
    gaussian_sigma: float = 0.0,
    gaussian_radius: Optional[int] = None,
) -> float:
    """SID 相似度得分，按照 1 / (1 + SID) 映射到 [0, 1]。

    Args:
        predicted_ir: 预测光谱。
        target_ir: 目标光谱。
        gaussian_sigma: 高斯平滑 sigma；<=0 表示不平滑（默认保持旧行为）。
        gaussian_radius: 高斯核半径；None 时根据 sigma 自动计算。
    """
    sid = _spectral_information_divergence(
        predicted_ir,
        target_ir,
        gaussian_sigma=gaussian_sigma,
        gaussian_radius=gaussian_radius,
    )
    return 1.0 / (1.0 + sid)


def calculate_sis(
    predicted_ir: Sequence[float],
    target_ir: Sequence[float],
    gaussian_sigma: float = 0.0,
    gaussian_radius: Optional[int] = None,
) -> float:
    """向后兼容的别名。"""
    return calculate_sid_score(
        predicted_ir,
        target_ir,
        gaussian_sigma=gaussian_sigma,
        gaussian_radius=gaussian_radius,
    )

# 可选：如果想复用 chemprop-IR 的 roundrobin_sid（用于不确定性，但这里是相似度）
# from src.chemprop_wrapper.chemprop_IR.chemprop.train.spectral_loss import roundrobin_sid
# def calculate_sis_with_roundrobin(pred, targ, threshold=0.05):
#     pred_tensor = torch.tensor([pred], dtype=torch.float32)  # 添加批次
#     targ_tensor = torch.tensor([targ], dtype=torch.float32)
#     sid_tensor = roundrobin_sid(pred_tensor, targ_tensor, threshold=threshold)
#     sid = sid_tensor.item()
#     return 1.0 / (1.0 + sid)
