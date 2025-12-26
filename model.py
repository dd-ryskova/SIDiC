"""
Архитектура нейронной сети для реставрации геометрических искажений.
Используется U-Net архитектура с улучшениями для задачи реставрации изображений.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DoubleConv(nn.Module):
    """Двойная свертка с нормализацией и активацией."""
    
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """Нисходящий блок (downsampling)."""
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )
    
    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Восходящий блок (upsampling)."""
    
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)
    
    def forward(self, x1, x2):
        x1 = self.up(x1)
        # Разница в размерах из-за padding
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]
        
        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2,
                        diff_y // 2, diff_y - diff_y // 2])
        
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """
    U-Net архитектура для реставрации изображений.
    
    Вход: искаженное изображение [B, 3, 256, 256]
    Выход: отреставрированное изображение [B, 3, 256, 256]
    """
    
    def __init__(self, n_channels=3, n_classes=3, bilinear=False):
        """
        Args:
            n_channels: Количество входных каналов (3 для RGB)
            n_classes: Количество выходных каналов (3 для RGB)
            bilinear: Использовать билинейную интерполяцию вместо транспонированной свертки
        """
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        
        # Входной слой
        self.inc = DoubleConv(n_channels, 64)
        
        # Нисходящий путь (encoder)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)
        
        # Восходящий путь (decoder)
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        
        # Выходной слой
        self.outc = nn.Conv2d(64, n_classes, kernel_size=1)
        
        # Инициализация весов
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Инициализация весов сети."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        Прямой проход через сеть.
        
        Args:
            x: Входной тензор [B, C, H, W]
        
        Returns:
            Выходной тензор [B, C, H, W]
        """
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        
        logits = self.outc(x)
        
        # Применяем сигмоиду для ограничения значений в [0, 1]
        # Но для реставрации изображений лучше использовать tanh и затем нормализовать
        # Или просто ограничить значения
        return torch.clamp(logits, 0, 1)
    
    def count_parameters(self):
        """Подсчет количества параметров модели."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_model(device='cuda', n_channels=3, n_classes=3):
    """
    Создает и инициализирует модель.
    
    Args:
        device: Устройство для размещения модели
        n_channels: Количество входных каналов
        n_classes: Количество выходных каналов
    
    Returns:
        Модель на указанном устройстве
    """
    model = UNet(n_channels=n_channels, n_classes=n_classes, bilinear=False)
    model = model.to(device)
    
    num_params = model.count_parameters()
    logger.info(f"Создана модель U-Net с {num_params:,} параметрами")
    logger.info(f"Модель размещена на устройстве: {device}")
    
    return model


if __name__ == "__main__":
    # Тестирование модели
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = create_model(device=device)
    
    # Тестовый вход
    test_input = torch.randn(1, 3, 256, 256).to(device)
    
    with torch.no_grad():
        output = model(test_input)
    
    print(f"Входной размер: {test_input.shape}")
    print(f"Выходной размер: {output.shape}")
    print(f"Диапазон выходных значений: [{output.min():.3f}, {output.max():.3f}]")
    print("Модель работает корректно!")

