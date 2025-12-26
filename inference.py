"""
Скрипт для инференса модели реставрации геометрических искажений.
"""

import os
import sys
import argparse
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
from pathlib import Path
from datetime import datetime
import logging
from tqdm import tqdm
import cv2

from model import create_model
from metrics import calculate_all_metrics, calculate_psnr
from torchvision import transforms

# Настройка логирования
def setup_logging(log_dir):
    """Настройка логирования в файл и консоль."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Создаем имя файла с временной меткой
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"inference_{timestamp}.log"
    
    # Настройка форматирования
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Логгер для файла
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    
    # Логгер для консоли
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    
    # Настройка корневого логгера
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)
    
    return log_file


def load_image(image_path, target_size=256):
    """
    Загружает и предобрабатывает изображение.
    
    Args:
        image_path: Путь к изображению
        target_size: Целевой размер изображения
    
    Returns:
        Тензор изображения [1, C, H, W]
    """
    # Загрузка изображения
    img = Image.open(image_path).convert('RGB')
    
    # Изменение размера
    try:
        img = img.resize((target_size, target_size), Image.Resampling.LANCZOS)
    except AttributeError:
        # Для старых версий Pillow
        img = img.resize((target_size, target_size), Image.LANCZOS)
    
    # Преобразование в тензор
    transform = transforms.ToTensor()
    img_tensor = transform(img).unsqueeze(0)  # Добавляем batch dimension
    
    return img_tensor


def save_image(tensor, output_path):
    """
    Сохраняет тензор как изображение.
    
    Args:
        tensor: Тензор изображения [1, C, H, W] или [C, H, W]
        output_path: Путь для сохранения
    """
    # Убираем batch dimension если есть
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)
    
    # Конвертация в numpy
    img_np = tensor.detach().cpu().numpy()
    
    # Транспонирование из [C, H, W] в [H, W, C]
    img_np = np.transpose(img_np, (1, 2, 0))
    
    # Ограничение значений в [0, 1] и масштабирование до [0, 255]
    img_np = np.clip(img_np, 0, 1)
    img_np = (img_np * 255).astype(np.uint8)
    
    # Конвертация RGB в BGR для OpenCV
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    
    # Сохранение
    cv2.imwrite(str(output_path), img_bgr)


def inference_single_image(model, image_path, output_path, device, ground_truth_path=None):
    """
    Выполняет инференс для одного изображения.
    
    Args:
        model: Модель
        image_path: Путь к искаженному изображению
        output_path: Путь для сохранения результата
        device: Устройство
        ground_truth_path: Путь к оригинальному изображению (опционально, для метрик)
    
    Returns:
        Словарь с метриками (если предоставлен ground truth)
    """
    logger = logging.getLogger(__name__)
    
    # Загрузка изображения
    input_tensor = load_image(image_path).to(device)
    
    # Инференс
    model.eval()
    with torch.no_grad():
        output_tensor = model(input_tensor)
        output_tensor = torch.clamp(output_tensor, 0, 1)
    
    # Сохранение результата
    save_image(output_tensor, output_path)
    
    metrics = None
    if ground_truth_path and Path(ground_truth_path).exists():
        # Загрузка ground truth
        gt_tensor = load_image(ground_truth_path).to(device)
        
        # Вычисление метрик
        metrics = calculate_all_metrics(output_tensor, gt_tensor, max_value=1.0)
        logger.info(f"  PSNR: {metrics['psnr']:.2f} dB, SSIM: {metrics['ssim']:.4f}, "
                   f"MSE: {metrics['mse']:.6f}, MAE: {metrics['mae']:.6f}")
    
    return metrics


def inference_directory(model, input_dir, output_dir, device, ground_truth_dir=None):
    """
    Выполняет инференс для всех изображений в директории.
    
    Args:
        model: Модель
        input_dir: Директория с искаженными изображениями
        output_dir: Директория для сохранения результатов
        device: Устройство
        ground_truth_dir: Директория с оригинальными изображениями (опционально)
    
    Returns:
        Средние метрики по всем изображениям
    """
    logger = logging.getLogger(__name__)
    
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Поиск изображений
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    image_files = []
    for ext in image_extensions:
        image_files.extend(input_path.glob(f"*{ext}"))
        image_files.extend(input_path.glob(f"*{ext.upper()}"))
    
    if not image_files:
        logger.error(f"Не найдено изображений в директории: {input_dir}")
        return None
    
    logger.info(f"Найдено {len(image_files)} изображений для обработки")
    
    # Обработка изображений
    all_metrics = {'psnr': [], 'ssim': [], 'mse': [], 'mae': []}
    
    for img_path in tqdm(image_files, desc="Обработка изображений"):
        output_file = output_path / f"{img_path.stem}_restored{img_path.suffix}"
        
        # Поиск соответствующего ground truth
        gt_path = None
        if ground_truth_dir:
            gt_dir = Path(ground_truth_dir)
            # Пробуем найти оригинальное изображение
            for ext in image_extensions:
                gt_candidate = gt_dir / f"{img_path.stem.replace('_distorted', '')}_original{ext}"
                if gt_candidate.exists():
                    gt_path = gt_candidate
                    break
                gt_candidate = gt_dir / f"{img_path.stem}{ext}"
                if gt_candidate.exists():
                    gt_path = gt_candidate
                    break
        
        metrics = inference_single_image(model, img_path, output_file, device, gt_path)
        
        if metrics:
            all_metrics['psnr'].append(metrics['psnr'])
            all_metrics['ssim'].append(metrics['ssim'])
            all_metrics['mse'].append(metrics['mse'])
            all_metrics['mae'].append(metrics['mae'])
    
    # Вычисление средних метрик
    if all_metrics['psnr']:
        avg_metrics = {
            'psnr': np.mean(all_metrics['psnr']),
            'ssim': np.mean(all_metrics['ssim']),
            'mse': np.mean(all_metrics['mse']),
            'mae': np.mean(all_metrics['mae'])
        }
        return avg_metrics
    
    return None


def main():
    parser = argparse.ArgumentParser(description="Инференс модели реставрации геометрических искажений")
    parser.add_argument("--model_path", type=str, required=True, help="Путь к обученной модели")
    parser.add_argument("--input", type=str, required=True, help="Путь к искаженному изображению или директории")
    parser.add_argument("--output", type=str, required=True, help="Путь для сохранения результата")
    parser.add_argument("--ground_truth", type=str, default=None, help="Путь к оригинальному изображению или директории (для метрик)")
    parser.add_argument("--log_dir", type=str, default="./logs", help="Директория для логов")
    
    args = parser.parse_args()
    
    # Настройка логирования
    log_file = setup_logging(args.log_dir)
    logger = logging.getLogger(__name__)
    
    logger.info("=" * 80)
    logger.info("Инференс модели реставрации геометрических искажений")
    logger.info("=" * 80)
    logger.info(f"Модель: {args.model_path}")
    logger.info(f"Вход: {args.input}")
    logger.info(f"Выход: {args.output}")
    if args.ground_truth:
        logger.info(f"Ground truth: {args.ground_truth}")
    logger.info(f"Лог файл: {log_file}")
    
    # Устройство
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Устройство: {device}")
    
    # Загрузка модели
    logger.info("Загрузка модели...")
    try:
        model = create_model(device=device, n_channels=3, n_classes=3)
        checkpoint = torch.load(args.model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        logger.info("Модель успешно загружена")
    except Exception as e:
        logger.error(f"Ошибка загрузки модели: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Определение режима работы (одиночное изображение или директория)
    input_path = Path(args.input)
    output_path = Path(args.output)
    
    if input_path.is_file():
        # Одиночное изображение
        logger.info("Режим: одиночное изображение")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        gt_path = args.ground_truth if args.ground_truth else None
        metrics = inference_single_image(model, input_path, output_path, device, gt_path)
        
        if metrics:
            logger.info("=" * 80)
            logger.info("Метрики качества:")
            logger.info(f"  PSNR: {metrics['psnr']:.2f} dB")
            logger.info(f"  SSIM: {metrics['ssim']:.4f}")
            logger.info(f"  MSE: {metrics['mse']:.6f}")
            logger.info(f"  MAE: {metrics['mae']:.6f}")
            logger.info("=" * 80)
    else:
        # Директория
        logger.info("Режим: директория")
        gt_dir = args.ground_truth if args.ground_truth else None
        avg_metrics = inference_directory(model, input_path, output_path, device, gt_dir)
        
        if avg_metrics:
            logger.info("=" * 80)
            logger.info("Средние метрики качества по всем изображениям:")
            logger.info(f"  PSNR: {avg_metrics['psnr']:.2f} dB")
            logger.info(f"  SSIM: {avg_metrics['ssim']:.4f}")
            logger.info(f"  MSE: {avg_metrics['mse']:.6f}")
            logger.info(f"  MAE: {avg_metrics['mae']:.6f}")
            logger.info("=" * 80)
    
    logger.info("Инференс завершен!")


if __name__ == "__main__":
    main()

