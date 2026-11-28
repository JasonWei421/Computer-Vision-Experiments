from __future__ import annotations
import os, random, math, time, copy
from pathlib import Path
from dataclasses import dataclass
from typing import Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset, random_split
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

import torch.nn.init as init

def psnr(original, noisy):
    # 1. 确保输入是 numpy 数组并转换为浮点型
    original = np.asarray(original, dtype=np.float64)
    noisy = np.asarray(noisy, dtype=np.float64)
    
    # 2. 计算均方误差 (MSE)
    mse = np.mean((original - noisy) ** 2)
    
    # 3. 处理特殊情况 (MSE为0)
    if mse == 0:
        return float('inf')
    
    # 4. 计算 PSNR
    max_pixel = 1.0
    psnr_score = 10 * np.log10((max_pixel ** 2) / mse)
    
    return psnr_score

class DenoiseNetwork(nn.Module):
    def __init__(self, depth=12, n_channels=64):
        super(DenoiseNetwork, self).__init__()
        layers = []
        
        # 第一层：卷积 + ReLU (输入通道为1，即灰度图)
        layers.append(nn.Conv2d(in_channels=1, out_channels=n_channels, kernel_size=3, padding=1, bias=True))
        layers.append(nn.ReLU(inplace=True))
        
        # 中间层：卷积 + BN + ReLU
        for _ in range(depth - 2):
            layers.append(nn.Conv2d(in_channels=n_channels, out_channels=n_channels, kernel_size=3, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(n_channels))
            layers.append(nn.ReLU(inplace=True))
        
        # 最后一层：只做卷积，还原到1个通道
        layers.append(nn.Conv2d(in_channels=n_channels, out_channels=1, kernel_size=3, padding=1, bias=False))
        
        self.cnn_network = nn.Sequential(*layers)
        self._initialize_weights()

    @property
    def device(self):
        return next(self.parameters()).device
    
    def _initialize_weights(self):
        # 使用正交初始化和偏置归零
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.orthogonal_(m.weight)
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)

    def forward(self, x):
        predicted_original_image = self.cnn_network(x)
        noise = x - predicted_original_image
        return noise

def add_speckle_noise(img, sigma=0.1):
    noise = torch.randn(img.size(), device=img.device) * sigma + 1.0
    noisy_img = img * noise
    noisy_img.clamp_(0, 1)
    return noisy_img
