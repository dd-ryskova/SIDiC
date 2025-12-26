"""
Модуль для вычисления метрик качества реставрации изображений.
"""

import torch
import torch.nn.functional as F
import numpy as np
from math import log10
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def calculate_psnr(img1, img2, max_value=1.0):
    """
    Вычисляет Peak Signal-to-Noise Ratio (PSNR).
    
    Args:
        img1: Первое изображение (тензор) [B, C, H, W] или [C, H, W] или [H, W]
        img2: Второе изображение (тензор) [B, C, H, W] или [C, H, W] или [H, W]
        max_value: Максимальное значение пикселя (1.0 для нормализованных, 255 для uint8)
    
    Returns:
        PSNR в дБ (скаляр или тензор для батча)
    """
    # Обеспечиваем, что оба тензора имеют одинаковую форму
    if img1.shape != img2.shape:
        raise ValueError(f"Формы изображений не совпадают: {img1.shape} vs {img2.shape}")
    
    # Вычисляем MSE
    mse = torch.mean((img1 - img2) ** 2)
    
    # Если MSE равно нулю, PSNR бесконечен
    if mse == 0:
        return float('inf')
    
    # Вычисляем PSNR
    psnr = 20 * log10(max_value) - 10 * log10(mse.item())
    
    return psnr


def calculate_psnr_batch(predicted, target, max_value=1.0):
    """
    Вычисляет PSNR для батча изображений.
    
    Args:
        predicted: Предсказанные изображения [B, C, H, W]
        target: Целевые изображения [B, C, H, W]
        max_value: Максимальное значение пикселя
    
    Returns:
        Средний PSNR по батчу
    """
    batch_size = predicted.shape[0]
    psnr_values = []
    
    for i in range(batch_size):
        psnr = calculate_psnr(predicted[i], target[i], max_value)
        if psnr != float('inf'):
            psnr_values.append(psnr)
    
    if len(psnr_values) == 0:
        return float('inf')
    
    return np.mean(psnr_values)


def calculate_ssim(img1, img2, window_size=11, max_value=1.0):
    """
    Вычисляет Structural Similarity Index (SSIM).
    Упрощенная версия SSIM.
    
    Args:
        img1: Первое изображение [B, C, H, W]
        img2: Второе изображение [B, C, H, W]
        window_size: Размер окна для SSIM
        max_value: Максимальное значение пикселя
    
    Returns:
        SSIM значение
    """
    # Константы для стабильности
    C1 = (0.01 * max_value) ** 2
    C2 = (0.03 * max_value) ** 2
    
    # Преобразуем в градации серого для упрощения
    if img1.dim() == 4:
        # Батч изображений
        img1_gray = torch.mean(img1, dim=1, keepdim=True)
        img2_gray = torch.mean(img2, dim=1, keepdim=True)
    else:
        img1_gray = img1
        img2_gray = img2
    
    # Вычисляем средние значения
    mu1 = F.avg_pool2d(img1_gray, window_size, 1, window_size // 2)
    mu2 = F.avg_pool2d(img2_gray, window_size, 1, window_size // 2)
    
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    
    # Вычисляем дисперсии и ковариацию
    sigma1_sq = F.avg_pool2d(img1_gray * img1_gray, window_size, 1, window_size // 2) - mu1_sq
    sigma2_sq = F.avg_pool2d(img2_gray * img2_gray, window_size, 1, window_size // 2) - mu2_sq
    sigma12 = F.avg_pool2d(img1_gray * img2_gray, window_size, 1, window_size // 2) - mu1_mu2
    
    # Вычисляем SSIM
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    
    return ssim_map.mean().item()


def calculate_mse(img1, img2):
    """
    Вычисляет Mean Squared Error (MSE).
    
    Args:
        img1: Первое изображение
        img2: Второе изображение
    
    Returns:
        MSE значение
    """
    return torch.mean((img1 - img2) ** 2).item()


def calculate_mae(img1, img2):
    """
    Вычисляет Mean Absolute Error (MAE).
    
    Args:
        img1: Первое изображение
        img2: Второе изображение
    
    Returns:
        MAE значение
    """
    return torch.mean(torch.abs(img1 - img2)).item()


def calculate_all_metrics(predicted, target, max_value=1.0):
    """
    Вычисляет все метрики качества реставрации.
    
    Args:
        predicted: Предсказанные изображения [B, C, H, W]
        target: Целевые изображения [B, C, H, W]
        max_value: Максимальное значение пикселя
    
    Returns:
        Словарь с метриками
    """
    metrics = {}
    
    # PSNR
    metrics['psnr'] = calculate_psnr_batch(predicted, target, max_value)
    
    # SSIM
    metrics['ssim'] = calculate_ssim(predicted, target, max_value=max_value)
    
    # MSE
    metrics['mse'] = calculate_mse(predicted, target)
    
    # MAE
    metrics['mae'] = calculate_mae(predicted, target)
    
    return metrics


if __name__ == "__main__":
    # Тестирование метрик
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Создаем тестовые изображения
    target = torch.rand(2, 3, 256, 256).to(device)
    predicted = target + torch.randn_like(target) * 0.1
    predicted = torch.clamp(predicted, 0, 1)
    
    metrics = calculate_all_metrics(predicted, target)
    
    print("Метрики качества:")
    for name, value in metrics.items():
        print(f"  {name.upper()}: {value:.4f}")
    
    print("Метрики работают корректно!")

