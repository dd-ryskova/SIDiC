"""
Скрипт для обучения модели реставрации геометрических искажений.
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import logging
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

from model import create_model
from dataset import create_data_loaders
from metrics import calculate_all_metrics, calculate_psnr_batch

# Настройка логирования
def setup_logging(log_dir):
    """Настройка логирования в файл и консоль."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Создаем имя файла с временной меткой
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"train_{timestamp}.log"
    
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


def train_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """Обучение на одной эпохе."""
    model.train()
    running_loss = 0.0
    running_psnr = 0.0
    num_batches = 0
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch} [Train]')
    
    for batch_idx, (distorted, original) in enumerate(pbar):
        distorted = distorted.to(device)
        original = original.to(device)
        
        # Прямой проход
        optimizer.zero_grad()
        output = model(distorted)
        
        # Вычисление потерь
        loss = criterion(output, original)
        
        # Обратный проход
        loss.backward()
        optimizer.step()
        
        # Метрики
        with torch.no_grad():
            psnr = calculate_psnr_batch(output, original, max_value=1.0)
            running_psnr += psnr
        
        running_loss += loss.item()
        num_batches += 1
        
        # Обновление прогресс-бара
        pbar.set_postfix({
            'Loss': f'{loss.item():.4f}',
            'PSNR': f'{psnr:.2f} dB'
        })
    
    avg_loss = running_loss / num_batches
    avg_psnr = running_psnr / num_batches
    
    return avg_loss, avg_psnr


def validate(model, val_loader, criterion, device, epoch):
    """Валидация модели."""
    model.eval()
    running_loss = 0.0
    running_psnr = 0.0
    all_metrics = {'ssim': 0.0, 'mse': 0.0, 'mae': 0.0}
    num_batches = 0
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc=f'Epoch {epoch} [Val]')
        
        for distorted, original in pbar:
            distorted = distorted.to(device)
            original = original.to(device)
            
            # Прямой проход
            output = model(distorted)
            
            # Вычисление потерь
            loss = criterion(output, original)
            
            # Метрики
            metrics = calculate_all_metrics(output, original, max_value=1.0)
            psnr = metrics['psnr']
            
            running_loss += loss.item()
            running_psnr += psnr
            all_metrics['ssim'] += metrics['ssim']
            all_metrics['mse'] += metrics['mse']
            all_metrics['mae'] += metrics['mae']
            num_batches += 1
            
            # Обновление прогресс-бара
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'PSNR': f'{psnr:.2f} dB'
            })
    
    avg_loss = running_loss / num_batches
    avg_psnr = running_psnr / num_batches
    avg_metrics = {k: v / num_batches for k, v in all_metrics.items()}
    
    return avg_loss, avg_psnr, avg_metrics


def main():
    parser = argparse.ArgumentParser(description="Обучение модели реставрации геометрических искажений")
    parser.add_argument("--dataset_dir", type=str, required=True, help="Директория с датасетом")
    parser.add_argument("--output_dir", type=str, default="./checkpoints", help="Директория для сохранения чекпоинтов")
    parser.add_argument("--log_dir", type=str, default="./logs", help="Директория для логов")
    parser.add_argument("--batch_size", type=int, default=16, help="Размер батча")
    parser.add_argument("--epochs", type=int, default=100, help="Количество эпох")
    parser.add_argument("--lr", type=float, default=0.001, help="Начальная скорость обучения")
    parser.add_argument("--num_workers", type=int, default=4, help="Количество воркеров для загрузки данных")
    parser.add_argument("--resume", type=str, default=None, help="Путь к чекпоинту для возобновления обучения")
    
    args = parser.parse_args()
    
    # Настройка логирования
    log_file = setup_logging(args.log_dir)
    logger = logging.getLogger(__name__)
    
    logger.info("=" * 80)
    logger.info("Начало обучения модели реставрации геометрических искажений")
    logger.info("=" * 80)
    logger.info(f"Параметры обучения:")
    logger.info(f"  Датасет: {args.dataset_dir}")
    logger.info(f"  Размер батча: {args.batch_size}")
    logger.info(f"  Количество эпох: {args.epochs}")
    logger.info(f"  Скорость обучения: {args.lr}")
    logger.info(f"  Лог файл: {log_file}")
    
    # Устройство
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Устройство: {device}")
    if torch.cuda.is_available():
        logger.info(f"  GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"  CUDA версия: {torch.version.cuda}")
    
    # Создание даталоадеров
    logger.info("Загрузка датасета...")
    try:
        train_loader, val_loader, test_loader = create_data_loaders(
            args.dataset_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers
        )
        logger.info(f"  Train батчей: {len(train_loader)}")
        logger.info(f"  Val батчей: {len(val_loader)}")
        logger.info(f"  Test батчей: {len(test_loader)}")
    except Exception as e:
        logger.error(f"Ошибка загрузки датасета: {e}")
        return
    
    # Создание модели
    logger.info("Создание модели...")
    model = create_model(device=device, n_channels=3, n_classes=3)
    
    # Функция потерь
    criterion = nn.MSELoss()  # Можно использовать L1Loss или комбинацию
    
    # Оптимизатор
    optimizer = optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
    
    # Планировщик скорости обучения
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)
    
    # Начальная эпоха
    start_epoch = 0
    best_val_psnr = 0.0
    
    # Возобновление обучения
    if args.resume:
        logger.info(f"Загрузка чекпоинта: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_psnr = checkpoint.get('best_val_psnr', 0.0)
        logger.info(f"Возобновление с эпохи {start_epoch}, лучший PSNR: {best_val_psnr:.2f} dB")
    
    # Создание директории для чекпоинтов
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("Начало обучения...")
    logger.info("-" * 80)
    
    # Цикл обучения
    for epoch in range(start_epoch, args.epochs):
        logger.info(f"\nЭпоха {epoch + 1}/{args.epochs}")
        
        # Обучение
        train_loss, train_psnr = train_epoch(model, train_loader, criterion, optimizer, device, epoch + 1)
        logger.info(f"Train - Loss: {train_loss:.6f}, PSNR: {train_psnr:.2f} dB")
        
        # Валидация
        val_loss, val_psnr, val_metrics = validate(model, val_loader, criterion, device, epoch + 1)
        logger.info(f"Val - Loss: {val_loss:.6f}, PSNR: {val_psnr:.2f} dB")
        logger.info(f"Val - SSIM: {val_metrics['ssim']:.4f}, MSE: {val_metrics['mse']:.6f}, MAE: {val_metrics['mae']:.6f}")
        
        # Обновление скорости обучения
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        logger.info(f"Текущая скорость обучения: {current_lr:.6f}")
        
        # Сохранение лучшей модели
        if val_psnr > best_val_psnr:
            best_val_psnr = val_psnr
            best_model_path = output_dir / "best_model.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_psnr': val_psnr,
                'val_loss': val_loss,
                'best_val_psnr': best_val_psnr,
            }, best_model_path)
            logger.info(f"✓ Сохранена лучшая модель (PSNR: {best_val_psnr:.2f} dB) -> {best_model_path}")
        
        # Сохранение последнего чекпоинта
        last_checkpoint_path = output_dir / "last_checkpoint.pth"
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_psnr': val_psnr,
            'val_loss': val_loss,
            'best_val_psnr': best_val_psnr,
        }, last_checkpoint_path)
        
        logger.info("-" * 80)
    
    logger.info("\n" + "=" * 80)
    logger.info("Обучение завершено!")
    logger.info(f"Лучший PSNR на валидации: {best_val_psnr:.2f} dB")
    logger.info(f"Чекпоинты сохранены в: {output_dir}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()

