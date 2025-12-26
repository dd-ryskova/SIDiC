"""
Модуль для загрузки датасета с парами изображений (искаженное + оригинальное).
"""

import os
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GeometricDistortionDataset(Dataset):
    """Датасет для пар изображений: искаженное и оригинальное."""
    
    def __init__(self, distorted_dir, original_dir, transform=None):
        """
        Args:
            distorted_dir: Директория с искаженными изображениями
            original_dir: Директория с оригинальными изображениями
            transform: Трансформации для применения к изображениям
        """
        self.distorted_dir = Path(distorted_dir)
        self.original_dir = Path(original_dir)
        self.transform = transform
        
        # Поиск пар изображений
        self.image_pairs = self._find_image_pairs()
        
        if len(self.image_pairs) == 0:
            logger.warning(f"Не найдено пар изображений в {distorted_dir} и {original_dir}")
    
    def _find_image_pairs(self):
        """Находит пары искаженных и оригинальных изображений."""
        pairs = []
        
        # Получаем список искаженных изображений
        distorted_files = sorted(self.distorted_dir.glob("*.jpg")) + \
                         sorted(self.distorted_dir.glob("*.jpeg")) + \
                         sorted(self.distorted_dir.glob("*.png")) + \
                         sorted(self.distorted_dir.glob("*.bmp"))
        
        for distorted_path in distorted_files:
            # Ищем соответствующее оригинальное изображение
            # Формат имени: {name}_distorted.{ext} -> {name}_original.{ext}
            name = distorted_path.stem.replace("_distorted", "")
            ext = distorted_path.suffix
            
            original_path = self.original_dir / f"{name}_original{ext}"
            
            # Если не найдено, пробуем без суффикса
            if not original_path.exists():
                original_path = self.original_dir / f"{name}{ext}"
            
            if original_path.exists():
                pairs.append((distorted_path, original_path))
            else:
                logger.warning(f"Не найдено оригинальное изображение для {distorted_path.name}")
        
        return pairs
    
    def __len__(self):
        return len(self.image_pairs)
    
    def __getitem__(self, idx):
        """
        Возвращает пару изображений: искаженное и оригинальное.
        
        Returns:
            tuple: (distorted_image, original_image) в формате тензоров [C, H, W]
        """
        distorted_path, original_path = self.image_pairs[idx]
        
        # Загрузка изображений
        try:
            distorted_img = Image.open(distorted_path).convert('RGB')
            original_img = Image.open(original_path).convert('RGB')
        except Exception as e:
            logger.error(f"Ошибка загрузки изображений: {e}")
            # Возвращаем черные изображения в случае ошибки
            distorted_img = Image.new('RGB', (256, 256), (0, 0, 0))
            original_img = Image.new('RGB', (256, 256), (0, 0, 0))
        
        # Применение трансформаций
        if self.transform:
            distorted_img = self.transform(distorted_img)
            original_img = self.transform(original_img)
        else:
            # Стандартная трансформация: конвертация в тензор и нормализация
            to_tensor = transforms.ToTensor()
            distorted_img = to_tensor(distorted_img)
            original_img = to_tensor(original_img)
        
        return distorted_img, original_img


def create_data_loaders(dataset_dir, batch_size=16, num_workers=4, train_ratio=0.85, val_ratio=0.10, test_ratio=0.05):
    """
    Создает DataLoader'ы для train, validation и test наборов.
    
    Args:
        dataset_dir: Корневая директория датасета (содержит папки 'distorted' и 'original')
        batch_size: Размер батча
        num_workers: Количество воркеров для загрузки данных
        train_ratio: Доля обучающей выборки (по умолчанию 0.85)
        val_ratio: Доля валидационной выборки (по умолчанию 0.10)
        test_ratio: Доля тестовой выборки (по умолчанию 0.05)
    
    Returns:
        tuple: (train_loader, val_loader, test_loader)
    """
    dataset_path = Path(dataset_dir)
    distorted_dir = dataset_path / "distorted"
    original_dir = dataset_path / "original"
    
    if not distorted_dir.exists() or not original_dir.exists():
        raise ValueError(f"Директории не найдены: {distorted_dir} или {original_dir}")
    
    # Проверка соотношения
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Сумма соотношений должна быть равна 1.0, получено: {total_ratio}")
    
    # Создание полного датасета
    transform = transforms.Compose([
        transforms.ToTensor(),  # Конвертация в тензор и нормализация в [0, 1]
    ])
    
    full_dataset = GeometricDistortionDataset(distorted_dir, original_dir, transform=transform)
    
    if len(full_dataset) == 0:
        raise ValueError("Датасет пуст!")
    
    # Разделение на train/val/test
    dataset_size = len(full_dataset)
    train_size = int(train_ratio * dataset_size)
    val_size = int(val_ratio * dataset_size)
    test_size = dataset_size - train_size - val_size
    
    logger.info(f"Размер датасета: {dataset_size}")
    logger.info(f"Train: {train_size} ({train_ratio*100:.1f}%)")
    logger.info(f"Val: {val_size} ({val_ratio*100:.1f}%)")
    logger.info(f"Test: {test_size} ({test_ratio*100:.1f}%)")
    
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)  # Для воспроизводимости
    )
    
    # Создание DataLoader'ов
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Тестирование датасета
    import sys
    
    if len(sys.argv) < 2:
        print("Использование: python dataset.py <dataset_dir>")
        sys.exit(1)
    
    dataset_dir = sys.argv[1]
    
    try:
        train_loader, val_loader, test_loader = create_data_loaders(
            dataset_dir,
            batch_size=4,
            num_workers=0
        )
        
        print(f"Train batches: {len(train_loader)}")
        print(f"Val batches: {len(val_loader)}")
        print(f"Test batches: {len(test_loader)}")
        
        # Проверка загрузки одного батча
        for distorted, original in train_loader:
            print(f"Distorted shape: {distorted.shape}")
            print(f"Original shape: {original.shape}")
            break
        
        print("Датасет успешно загружен!")
    except Exception as e:
        logger.error(f"Ошибка: {e}")
        import traceback
        traceback.print_exc()

