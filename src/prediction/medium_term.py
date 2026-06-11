"""MediumTermPredictor — 中期交通流预测 (Informer Transformer)

使用 github_src/Informer2020 (Zhou et al., AAAI 2021) 的 ProbSparse Transformer:
  Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting

输入: 历史 120 分钟流量 (24个5分钟窗口) + 时间特征
输出: 未来 60 分钟流量 (12个5分钟窗口)
用途: 绿波协调优化 / 信号配时预案

参考:
  Zhou, H., et al. (2021). Informer: Beyond Efficient Transformer
  for Long Sequence Time-Series Forecasting. AAAI.
  https://github.com/zhouhaoyi/Informer2020
"""

import sys, os
import numpy as np
import torch
from typing import Dict, List, Optional

# 将 Informer 加入路径
INFORMER_SRC = os.path.normpath(os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "..", "..", "github_src", "Informer2020"))
if INFORMER_SRC not in sys.path:
    sys.path.insert(0, INFORMER_SRC)


# ============================================================
#  Informer 适配器
# ============================================================

class MediumTermPredictor:
    """中期交通流预测器 (15-60分钟)

    使用 Informer Transformer 模型捕获长程时序依赖。

    Args:
        seq_len: 输入序列长度, 默认 24 (120分钟, 5分钟间隔)
        pred_len: 预测序列长度, 默认 12 (60分钟)
        label_len: 标签序列长度 (teacher forcing), 默认 6
        d_model: 模型维度, 默认 128
        n_heads: 注意力头数, 默认 4
        e_layers: 编码器层数, 默认 2
        d_layers: 解码器层数, 默认 1
        n_features: 输入特征数, 默认 1 (仅流量)
        device: 计算设备
    """

    def __init__(self, seq_len: int = 24, pred_len: int = 12,
                 label_len: int = 6, d_model: int = 128,
                 n_heads: int = 4, e_layers: int = 2,
                 d_layers: int = 1, n_features: int = 1,
                 interval_min: int = 5,
                 device: str = "cpu"):
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.label_len = label_len
        self.interval_min = interval_min
        self.device = torch.device(device)

        # Informer 时间特征编码维度 (hour + day + month + weekday = 4)
        self.n_time_features = 4

        try:
            from models.model import Informer
            self.model = Informer(
                enc_in=n_features,
                dec_in=n_features,
                c_out=1,
                seq_len=seq_len,
                label_len=label_len,
                out_len=pred_len,
                factor=3,
                d_model=d_model,
                n_heads=n_heads,
                e_layers=e_layers,
                d_layers=d_layers,
                d_ff=d_model * 4,
                dropout=0.05,
                attn='prob',        # ProbSparse self-attention
                activation='gelu',
                output_attention=False,
                distil=True,
                mix=True,
            ).to(self.device)
            self.model.eval()
            print(f"[MediumTermPredictor] Informer loaded. "
                  f"Param: {sum(p.numel() for p in self.model.parameters()):,}")
        except ImportError as e:
            print(f"[MediumTermPredictor] Informer not available: {e}")
            self.model = None

    def predict(self, history: np.ndarray) -> np.ndarray:
        """预测未来流量

        Args:
            history: (T,) 历史流量, T=seq_len

        Returns:
            (pred_len,) 预测流量
        """
        if self.model is None:
            return self._fallback_predict(history)

        if history.ndim == 1:
            history = history.reshape(1, -1, 1)  # (1, T, 1)

        B, T, F = history.shape

        # 归一化
        mean = history.mean(axis=1, keepdims=True)
        std = history.std(axis=1, keepdims=True) + 1e-7
        hist_norm = (history - mean) / std

        # 构造时间特征
        x_mark = np.zeros((B, T, self.n_time_features), dtype=np.float32)
        x_dec_mark = np.zeros((B, self.label_len + self.pred_len, self.n_time_features), dtype=np.float32)

        # 解码器输入 (用历史最后 label_len 个值填充)
        x_dec = np.zeros((B, self.label_len + self.pred_len, F), dtype=np.float32)
        x_dec[:, :self.label_len, :] = hist_norm[:, -self.label_len:, :]

        # 转换为张量
        to_tensor = lambda x: torch.FloatTensor(x).to(self.device)
        s_enc = to_tensor(hist_norm)
        s_enc_mark = to_tensor(x_mark)
        s_dec = to_tensor(x_dec)
        s_dec_mark = to_tensor(x_dec_mark)

        with torch.no_grad():
            output = self.model(s_enc, s_enc_mark, s_dec, s_dec_mark)  # (B, pred_len, 1)
            pred_norm = output.cpu().numpy()

        # 反归一化
        pred = pred_norm * std + mean
        return pred[0, :, 0]

    def _fallback_predict(self, history: np.ndarray) -> np.ndarray:
        """模型未加载时的兜底预测 (使用简单趋势外推)"""
        if len(history) < 2:
            return np.zeros(self.pred_len)
        # 最近趋势
        trend = history[-1] - history[-2]
        pred = np.array([history[-1] + trend * (i + 1) for i in range(self.pred_len)])
        return np.clip(pred, 0, None)
