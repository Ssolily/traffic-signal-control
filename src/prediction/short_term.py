"""ShortTermPredictor — 短期交通流预测 (LSTM)

输入: 历史 60 分钟流量序列 (12个5分钟窗口)
输出: 未来 15 分钟流量预测 (3个5分钟窗口)
用途: 即时信号调整

使用 PyTorch nn.LSTM (PyTorch 内置，已安装)
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Optional


class LSTMPredictor(nn.Module):
    """LSTM 预测网络

    架构:
      Linear(12) -> LSTM(hidden=64, layers=2) -> Linear(64, 3)
    """

    def __init__(self, input_dim: int = 12, hidden_dim: int = 64,
                 num_layers: int = 2, output_dim: int = 3,
                 dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Linear(1, input_dim)
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
        )
        self.output_proj = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, 1) 历史流量序列, T=12
        Returns:
            (B, 3) 未来3个5分钟的预测流量
        """
        x = self.input_proj(x)          # (B, T, input_dim)
        out, _ = self.lstm(x)           # (B, T, hidden_dim)
        last = out[:, -1, :]            # (B, hidden_dim)
        pred = self.output_proj(last)   # (B, 3)
        return pred


class ShortTermPredictor:
    """短期交通流预测器 (5-15分钟)

    输入: 历史 60 分钟流量数据 (12个5分钟窗口)
    输出: 未来 15 分钟流量预测 (3个5分钟窗口)

    Args:
        input_window: 输入窗口数, 默认 12 (60分钟)
        output_window: 输出窗口数, 默认 3 (15分钟)
        interval_min: 每个窗口的分钟数, 默认 5
        hidden_dim: LSTM 隐藏层维度
        device: 计算设备
    """

    def __init__(self, input_window: int = 12, output_window: int = 3,
                 interval_min: int = 5, hidden_dim: int = 64,
                 device: str = "cpu"):
        self.input_window = input_window
        self.output_window = output_window
        self.interval_min = interval_min
        self.device = torch.device(device)

        self.model = LSTMPredictor(
            input_dim=12, hidden_dim=hidden_dim,
            num_layers=2, output_dim=output_window,
        ).to(self.device)
        self.model.eval()

    def predict(self, history: np.ndarray) -> np.ndarray:
        """预测未来流量

        Args:
            history: (T,) 或 (N, T) 历史流量, T=input_window

        Returns:
            (output_window,) 或 (N, output_window) 预测流量
        """
        was_1d = history.ndim == 1
        if was_1d:
            history = history.reshape(1, -1)

        # 归一化
        mean = history.mean(axis=1, keepdims=True)
        std = history.std(axis=1, keepdims=True) + 1e-7
        hist_norm = (history - mean) / std

        tensor = torch.FloatTensor(hist_norm).unsqueeze(-1).to(self.device)  # (B, T, 1)
        with torch.no_grad():
            pred_norm = self.model(tensor).cpu().numpy()  # (B, 3)

        # 反归一化
        pred = pred_norm * std + mean

        return pred.flatten() if was_1d else pred

    def train_step(self, x: np.ndarray, y: np.ndarray,
                   lr: float = 0.001) -> float:
        """单步训练

        Args:
            x: (B, T) 输入
            y: (B, O) 目标
            lr: 学习率

        Returns:
            loss
        """
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        x_t = torch.FloatTensor(x).unsqueeze(-1).to(self.device)
        y_t = torch.FloatTensor(y).to(self.device)
        pred = self.model(x_t)
        loss = nn.MSELoss()(pred, y_t)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        self.model.eval()
        return loss.item()
