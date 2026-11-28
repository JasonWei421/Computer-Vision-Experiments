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

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(
            out_channels, out_channels,
            kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels,
                    kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out, inplace=True)

        out = self.conv2(out)
        out = self.bn2(out)

        out += identity
        out = F.relu(out, inplace=True)
        return out

class CIFARLightResNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()

        # Stem
        self.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=24,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False
        )
        self.bn1 = nn.BatchNorm2d(24)

        # Stage 1: 24 channels
        self.layer1 = self._make_layer(24, 24, num_blocks=2, stride=1)

        # Stage 2: 48 channels
        self.layer2 = self._make_layer(24, 48, num_blocks=2, stride=2)

        # Stage 3: 96 channels
        self.layer3 = self._make_layer(48, 96, num_blocks=2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(96, num_classes)

    def _make_layer(self, in_channels, out_channels, num_blocks, stride):
        layers = [ResidualBlock(in_channels, out_channels, stride=stride)]
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x, inplace=True)

        x = self.layer1(x)   # [B, 24, 32, 32]
        x = self.layer2(x)   # [B, 48, 16, 16]
        x = self.layer3(x)   # [B, 96, 8, 8]

        x = self.avgpool(x)  # [B, 96, 1, 1]
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x

def train_only_for_60s_stable(model, train_loader, criterion, optimizer, scheduler, device, max_seconds=60.0,
                    safety_margin=0.2, deterministic=False, grad_clip_norm=1.0, seed=42):
    # Fix random seed for better reproducibility
    set_seed(seed)

    use_amp = (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if device.type == "cuda":
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        else:
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True

        torch.cuda.synchronize()

    model.train()

    start_time = time.perf_counter()
    stop_time = max_seconds - safety_margin

    step_count = 0
    epoch_count = 0

    while True:
        epoch_count += 1

        for images, labels in train_loader:
            elapsed = time.perf_counter() - start_time
            if elapsed >= stop_time:
                if device.type == "cuda":
                    torch.cuda.synchronize()

                final_elapsed = time.perf_counter() - start_time

                print(f"Training time: {final_elapsed:.2f} seconds")
                print(f"Completed epochs: {epoch_count - 1}")
                print(f"Completed steps: {step_count}")

                return {
                    "elapsed_time": final_elapsed,
                    "completed_epochs": epoch_count - 1,
                    "completed_steps": step_count,
                }

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            if use_amp:
                with torch.amp.autocast("cuda", enabled=True):
                    outputs = model(images)
                    loss = criterion(outputs, labels)

                scaler.scale(loss).backward()

                if grad_clip_norm is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)

                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()

                if grad_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)

                optimizer.step()

            if scheduler is not None:
                if hasattr(scheduler, "total_steps"):
                    if step_count < scheduler.total_steps:
                        scheduler.step()
                else:
                    scheduler.step()

            step_count += 1
