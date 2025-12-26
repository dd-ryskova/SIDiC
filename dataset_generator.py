"""
Модуль для генерации датасета с геометрическими искажениями.
Имитирует искажения спутниковых изображений земной поверхности.
"""

import os
import cv2
import numpy as np
from PIL import Image
import argparse
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GeometricDistortionGenerator:
    """Генератор геометрических искажений для имитации спутниковых искажений."""
    
    def __init__(self, image_size=256):
        """
        Args:
            image_size: Размер выходного изображения (256x256)
        """
        self.image_size = image_size
    
    def apply_perspective_transform(self, image, strength=0.3):
        """
        Применяет перспективное преобразование (имитация наклона камеры).
        
        Args:
            image: Входное изображение (numpy array)
            strength: Сила искажения (0.0 - 1.0)
        
        Returns:
            Искаженное изображение
        """
        h, w = image.shape[:2]
        
        # Точки исходного изображения
        src_points = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        
        # Случайное смещение точек для перспективного искажения
        offset = strength * min(w, h) * 0.1
        dst_points = src_points + np.random.uniform(-offset, offset, src_points.shape).astype(np.float32)
        
        # Вычисление матрицы перспективного преобразования
        matrix = cv2.getPerspectiveTransform(src_points, dst_points)
        distorted = cv2.warpPerspective(image, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
        
        return distorted
    
    def apply_affine_transform(self, image, strength=0.2):
        """
        Применяет аффинное преобразование (имитация вращения и масштабирования).
        
        Args:
            image: Входное изображение
            strength: Сила искажения
        
        Returns:
            Искаженное изображение
        """
        h, w = image.shape[:2]
        center = (w / 2, h / 2)
        
        # Случайный угол поворота
        angle = np.random.uniform(-strength * 15, strength * 15)
        
        # Случайное масштабирование
        scale = np.random.uniform(1.0 - strength * 0.1, 1.0 + strength * 0.1)
        
        # Случайный сдвиг
        tx = np.random.uniform(-strength * w * 0.05, strength * w * 0.05)
        ty = np.random.uniform(-strength * h * 0.05, strength * h * 0.05)
        
        # Матрица аффинного преобразования
        matrix = cv2.getRotationMatrix2D(center, angle, scale)
        matrix[0, 2] += tx
        matrix[1, 2] += ty
        
        distorted = cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
        
        return distorted
    
    def apply_barrel_distortion(self, image, strength=0.3):
        """
        Применяет бочкообразное искажение (имитация оптических искажений объектива).
        
        Args:
            image: Входное изображение
            strength: Сила искажения
        
        Returns:
            Искаженное изображение
        """
        h, w = image.shape[:2]
        
        # Параметры искажения
        k1 = np.random.uniform(-strength * 0.1, strength * 0.1)
        k2 = np.random.uniform(-strength * 0.05, strength * 0.05)
        
        # Координаты центра
        cx, cy = w / 2, h / 2
        
        # Создание карты искажений
        map_x = np.zeros((h, w), dtype=np.float32)
        map_y = np.zeros((h, w), dtype=np.float32)
        
        for y in range(h):
            for x in range(w):
                # Нормализованные координаты относительно центра
                nx = (x - cx) / cx
                ny = (y - cy) / cy
                
                # Радиус от центра
                r2 = nx * nx + ny * ny
                
                # Применение искажения
                factor = 1 + k1 * r2 + k2 * r2 * r2
                new_x = nx * factor * cx + cx
                new_y = ny * factor * cy + cy
                
                map_x[y, x] = new_x
                map_y[y, x] = new_y
        
        distorted = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        
        return distorted
    
    def apply_wave_distortion(self, image, strength=0.2):
        """
        Применяет волновое искажение (имитация атмосферных искажений).
        
        Args:
            image: Входное изображение
            strength: Сила искажения
        
        Returns:
            Искаженное изображение
        """
        h, w = image.shape[:2]
        
        # Параметры волны
        amplitude = strength * min(w, h) * 0.05
        frequency = np.random.uniform(0.02, 0.08)
        phase = np.random.uniform(0, 2 * np.pi)
        
        # Создание карты искажений
        map_x = np.zeros((h, w), dtype=np.float32)
        map_y = np.zeros((h, w), dtype=np.float32)
        
        for y in range(h):
            for x in range(w):
                # Вертикальная волна
                offset_x = amplitude * np.sin(2 * np.pi * frequency * y + phase)
                # Горизонтальная волна
                offset_y = amplitude * np.sin(2 * np.pi * frequency * x + phase)
                
                map_x[y, x] = x + offset_x
                map_y[y, x] = y + offset_y
        
        distorted = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        
        return distorted
    
    def apply_combined_distortion(self, image):
        """
        Применяет комбинацию различных геометрических искажений.
        
        Args:
            image: Входное изображение
        
        Returns:
            Искаженное изображение
        """
        distorted = image.copy()
        
        # Случайный выбор комбинации искажений
        distortions = []
        
        if np.random.random() > 0.3:
            distortions.append(('perspective', np.random.uniform(0.2, 0.4)))
        if np.random.random() > 0.3:
            distortions.append(('affine', np.random.uniform(0.15, 0.3)))
        if np.random.random() > 0.5:
            distortions.append(('barrel', np.random.uniform(0.2, 0.35)))
        if np.random.random() > 0.5:
            distortions.append(('wave', np.random.uniform(0.15, 0.25)))
        
        # Применение искажений в случайном порядке
        np.random.shuffle(distortions)
        
        for dist_type, strength in distortions:
            if dist_type == 'perspective':
                distorted = self.apply_perspective_transform(distorted, strength)
            elif dist_type == 'affine':
                distorted = self.apply_affine_transform(distorted, strength)
            elif dist_type == 'barrel':
                distorted = self.apply_barrel_distortion(distorted, strength)
            elif dist_type == 'wave':
                distorted = self.apply_wave_distortion(distorted, strength)
        
        return distorted
    
    def process_image(self, image_path, output_distorted_path, output_original_path):
        """
        Обрабатывает одно изображение: создает искаженную версию и сохраняет обе.
        
        Args:
            image_path: Путь к исходному изображению
            output_distorted_path: Путь для сохранения искаженного изображения
            output_original_path: Путь для сохранения оригинального изображения
        """
        # Загрузка изображения
        img = cv2.imread(str(image_path))
        if img is None:
            logger.warning(f"Не удалось загрузить изображение: {image_path}")
            return False
        
        # Конвертация в RGB если нужно
        if len(img.shape) == 3 and img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Изменение размера до 256x256
        img_resized = cv2.resize(img, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        
        # Применение искажений
        img_distorted = self.apply_combined_distortion(img_resized)
        
        # Ограничение значений в диапазоне [0, 255]
        img_distorted = np.clip(img_distorted, 0, 255).astype(np.uint8)
        img_resized = np.clip(img_resized, 0, 255).astype(np.uint8)
        
        # Сохранение изображений
        cv2.imwrite(str(output_distorted_path), cv2.cvtColor(img_distorted, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(output_original_path), cv2.cvtColor(img_resized, cv2.COLOR_RGB2BGR))
        
        return True


def generate_dataset(input_dir, output_dir, num_images=None):
    """
    Генерирует датасет из исходных изображений.
    
    Args:
        input_dir: Директория с исходными изображениями
        output_dir: Директория для сохранения датасета
        num_images: Количество изображений для обработки (None = все)
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    # Создание структуры директорий
    distorted_dir = output_path / "distorted"
    original_dir = output_path / "original"
    
    distorted_dir.mkdir(parents=True, exist_ok=True)
    original_dir.mkdir(parents=True, exist_ok=True)
    
    # Поддерживаемые форматы изображений
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    
    # Поиск всех изображений
    image_files = []
    for ext in image_extensions:
        image_files.extend(input_path.glob(f"*{ext}"))
        image_files.extend(input_path.glob(f"*{ext.upper()}"))
    
    if not image_files:
        logger.error(f"Не найдено изображений в директории: {input_dir}")
        return
    
    # Ограничение количества если указано
    if num_images:
        image_files = image_files[:num_images]
    
    logger.info(f"Найдено {len(image_files)} изображений для обработки")
    
    # Инициализация генератора
    generator = GeometricDistortionGenerator(image_size=256)
    
    # Обработка изображений
    success_count = 0
    for idx, img_path in enumerate(image_files):
        output_distorted = distorted_dir / f"{img_path.stem}_distorted{img_path.suffix}"
        output_original = original_dir / f"{img_path.stem}_original{img_path.suffix}"
        
        if generator.process_image(img_path, output_distorted, output_original):
            success_count += 1
        
        if (idx + 1) % 10 == 0:
            logger.info(f"Обработано {idx + 1}/{len(image_files)} изображений")
    
    logger.info(f"Датасет успешно создан: {success_count}/{len(image_files)} изображений обработано")
    logger.info(f"Искаженные изображения: {distorted_dir}")
    logger.info(f"Оригинальные изображения: {original_dir}")


def main():
    parser = argparse.ArgumentParser(description="Генерация датасета с геометрическими искажениями")
    parser.add_argument("--input_dir", type=str, required=True, help="Директория с исходными изображениями")
    parser.add_argument("--output_dir", type=str, required=True, help="Директория для сохранения датасета")
    parser.add_argument("--num_images", type=int, default=None, help="Количество изображений для обработки")
    
    args = parser.parse_args()
    
    generate_dataset(args.input_dir, args.output_dir, args.num_images)


if __name__ == "__main__":
    main()

