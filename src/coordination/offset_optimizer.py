"""OffsetOptimizer — 相位差自适应调整器

基于实时路段占用率动态调整路口间相位差:
  delta_t = t_travel + k · (occupancy_ratio - 0.5) · C

逻辑:
  - 当路段占用率高时，增加相位差（让更多车辆通过）
  - 当路段占用率低时，减少相位差（减少空放时间）
  - 使用指数平滑防止相位差突变

可与 Max-Band 优化器配合使用:
  1. Max-Band 计算理论最优相位差 (离线/周期执行)
  2. OffsetOptimizer 根据实时交通流微调 (在线/每个周期执行)
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import deque


class OffsetOptimizer:
    """相位差自适应调整器

    Args:
        k: 占用率反馈系数, 默认 0.3
        smooth_factor: 指数平滑系数 (0-1), 默认 0.3
        max_adjustment: 单次最大调整量 (s), 默认 10s
        min_offset: 最小相位差 (s), 默认 0s
        max_offset: 最大相位差 (s), 默认 120s
        history_len: 历史记录长度, 默认 5
    """

    def __init__(self, k: float = 0.3, smooth_factor: float = 0.3,
                 max_adjustment: float = 10.0, min_offset: float = 0.0,
                 max_offset: float = 120.0, history_len: int = 5):
        self.k = k
        self.smooth_factor = smooth_factor
        self.max_adjustment = max_adjustment
        self.min_offset = min_offset
        self.max_offset = max_offset
        self.history_len = history_len

        # 历史状态
        self._offset_history: Dict[Tuple[int, int], deque] = {}
        self._travel_time_history: Dict[Tuple[int, int], deque] = {}

    def update(self, base_offsets: Dict[int, float],
               travel_times: Dict[Tuple[int, int], float],
               occupancies: Dict[Tuple[int, int], float],
               cycle: float) -> Dict[int, float]:
        """更新各路口相位差

        Args:
            base_offsets: {intersection_id: offset(s)} — Max-Band 基础相位差
            travel_times: {(from_id, to_id): travel_time(s)} — 实时行程时间
            occupancies: {(from_id, to_id): occupancy(0-1)} — 路段占用率
            cycle: 当前信号周期 (s)

        Returns:
            {intersection_id: adjusted_offset(s)}
        """
        adjusted = {}

        for (from_id, to_id), travel in travel_times.items():
            base_offset = base_offsets.get(to_id, 0.0)
            occ = occupancies.get((from_id, to_id), 0.5)

            # ---- 计算自适应调整量 ----
            # delta_t = t_travel + k * (occ - 0.5) * C
            correction = self.k * (occ - 0.5) * cycle

            # 限幅
            correction = np.clip(correction, -self.max_adjustment, self.max_adjustment)

            # 新的相位差
            new_offset = (base_offset + correction) % cycle
            new_offset = np.clip(new_offset, self.min_offset, self.max_offset)

            # ---- 指数平滑 ----
            key = (from_id, to_id)
            if key not in self._offset_history:
                self._offset_history[key] = deque(maxlen=self.history_len)
            self._offset_history[key].append(new_offset)

            # 平滑
            if len(self._offset_history[key]) >= 2:
                smoothed = (self.smooth_factor * new_offset +
                            (1 - self.smooth_factor) * self._offset_history[key][-2])
            else:
                smoothed = new_offset

            adjusted[to_id] = round(smoothed, 1)

        return adjusted

    def get_phase_difference(self, offsets: Dict[int, float],
                             intersection_a: int, intersection_b: int) -> float:
        """计算两个路口间的相位差

        Returns:
            offset_diff: 相位差 (s), [0, C) 范围
        """
        oa = offsets.get(intersection_a, 0.0)
        ob = offsets.get(intersection_b, 0.0)
        return (ob - oa) % 120.0  # 默认周期 120s

    def reset(self):
        """重置历史状态"""
        self._offset_history.clear()
        self._travel_time_history.clear()
