"""WebsterSignalTimer — 基于 Webster 公式的动态信号配时器

核心公式 (Webster 1958):
  C0 = (1.5 * L + 5) / (1 - Y)
  gi = (yi / Y) * (C0 - L)

其中:
  C0 = 最优信号周期 (s)
  L  = 各相位总损失时间 (s) = sum(l_i), l_i ≈ 3-4s (黄灯 3s + 全红清空 1s)
  Y  = 各相位关键车道流量比之和 = sum(yi)
  yi = qi / Si = 第 i 相位关键车道流量 / 饱和流率
  qi = max(该相位所有车道流量)
  Si = 1800 veh/h (标准饱和流率，一条车道)

输入: LaneFlowCounter 的车道流量数据
输出: 各相位绿灯时长 {phase_id: green_time(s)}

参考:
  Webster, F. V. (1958). Traffic signal settings. Road Research Technical Paper No. 39.
"""

import numpy as np
from typing import Dict, List, Optional


# ============================================================
#  Webster 信号配时器
# ============================================================

class WebsterSignalTimer:
    """基于 Webster 公式的动态信号配时器

    Args:
        phases: 相位定义列表 [{id, name, approach_mask, turn_types}]
        sat_flow_rate: 饱和流率 (veh/h/车道), 默认 1800
        lost_time_per_phase: 每相位损失时间 (s), 默认 4s (黄灯3s+全红清空1s)
        min_green: 最小绿灯时间 (s), 默认 15s
        max_green: 最大绿灯时间 (s), 默认 120s
        min_cycle: 最小周期 (s), 默认 30s
        max_cycle: 最大周期 (s), 默认 180s
        num_lanes_per_approach: 每个方向的车道数
    """

    def __init__(self, phases: Optional[List[Dict]] = None,
                 sat_flow_rate: float = 1800.0,
                 lost_time_per_phase: float = 4.0,
                 min_green: float = 15.0,
                 max_green: float = 120.0,
                 min_cycle: float = 30.0,
                 max_cycle: float = 180.0,
                 num_lanes_per_approach: int = 3):
        # 默认四相位 (南北直行/左转, 东西直行/左转)
        self.phases = phases or [
            {"id": 0, "name": "南北直行+右转", "approach_mask": [0, 2],
             "turn_types": ["straight", "right"]},
            {"id": 1, "name": "南北左转", "approach_mask": [0, 2],
             "turn_types": ["left"]},
            {"id": 2, "name": "东西直行+右转", "approach_mask": [1, 3],
             "turn_types": ["straight", "right"]},
            {"id": 3, "name": "东西左转", "approach_mask": [1, 3],
             "turn_types": ["left"]},
        ]
        self.sat_flow_rate = sat_flow_rate
        self.lost_time_per_phase = lost_time_per_phase
        self.min_green = min_green
        self.max_green = max_green
        self.min_cycle = min_cycle
        self.max_cycle = max_cycle
        self.num_lanes_per_approach = num_lanes_per_approach

        # 历史周期记录，用于平滑
        self._last_cycle = 60.0
        self._last_greens: Dict[int, float] = {p["id"]: 20.0 for p in self.phases}

    def compute_cycle(self, lane_flows: Dict[int, Dict]) -> float:
        """计算最优信号周期 C0

        Args:
            lane_flows: {lane_id: {"volume": float, "speed": float, ...}}
                来自 LaneFlowCounter.update() 的输出

        Returns:
            C0: 最优周期 (s)
        """
        # Step 1: 计算每相位关键车道流量比 yi
        Y = 0.0
        for phase in self.phases:
            yi = self._compute_flow_ratio(phase, lane_flows)
            Y += yi

        # Step 2: 总损失时间
        L = self.lost_time_per_phase * len(self.phases)

        # Step 3: Webster 公式
        if Y >= 0.95:
            # 流量接近饱和，使用最大周期
            C0 = self.max_cycle
        elif Y <= 0.05:
            # 流量极低，使用最小周期
            C0 = self.min_cycle
        else:
            C0 = (1.5 * L + 5) / (1 - Y)

        # 限幅
        C0 = np.clip(C0, self.min_cycle, self.max_cycle)

        # 指数平滑，防止突变
        smooth_factor = 0.3
        C0 = smooth_factor * C0 + (1 - smooth_factor) * self._last_cycle
        self._last_cycle = C0

        return round(C0, 1)

    def split_splits(self, lane_flows: Dict[int, Dict],
                     cycle: float) -> Dict[int, float]:
        """分配各相位绿信比

        Args:
            lane_flows: {lane_id: stats}
            cycle: 信号周期 (s)

        Returns:
            {phase_id: green_time(s)}
        """
        # Step 1: 计算各相位流量比
        phase_y = {}
        total_Y = 0.0
        for phase in self.phases:
            yi = self._compute_flow_ratio(phase, lane_flows)
            phase_y[phase["id"]] = yi
            total_Y += yi

        # Step 2: 有效绿灯时间
        L = self.lost_time_per_phase * len(self.phases)
        total_green = cycle - L

        # Step 3: 分配各相位绿灯时间
        greens = {}
        for phase in self.phases:
            pid = phase["id"]
            if total_Y > 0.01:
                gi = (phase_y[pid] / total_Y) * total_green
            else:
                # 流量极低时均匀分配
                gi = total_green / len(self.phases)

            # 限幅
            gi = np.clip(gi, self.min_green, self.max_green)
            greens[pid] = round(gi, 1)

        # Step 4: 归一化保证总周期不变
        total_assigned = sum(greens.values())
        if total_assigned > 0 and abs(total_assigned - total_green) > 1.0:
            scale = total_green / total_assigned
            for pid in greens:
                greens[pid] = round(np.clip(greens[pid] * scale,
                                            self.min_green, self.max_green), 1)

        # 平滑
        for pid in greens:
            old = self._last_greens.get(pid, greens[pid])
            greens[pid] = round(0.3 * greens[pid] + 0.7 * old, 1)

        self._last_greens = greens.copy()
        return greens

    def adjust_phase_order(self, flows: Dict[int, Dict]) -> List[int]:
        """动态调整相位顺序（基于流量权重）

        流量大的相位优先放行，减少空放。

        Args:
            flows: 车道流量数据

        Returns:
            [phase_id, ...] 按优先级排序的相位 ID 列表
        """
        phase_weights = []
        for phase in self.phases:
            yi = self._compute_flow_ratio(phase, flows)
            volume = self._get_phase_volume(phase, flows)
            # 综合权重 = 流量比 + 绝对流量
            weight = yi * 0.6 + min(volume / 1000, 1.0) * 0.4
            phase_weights.append((phase["id"], weight))

        # 按权重降序排序
        phase_weights.sort(key=lambda x: x[1], reverse=True)
        return [p[0] for p in phase_weights]

    def _compute_flow_ratio(self, phase: Dict,
                            lane_flows: Dict[int, Dict]) -> float:
        """计算相位的关键车道流量比 yi = qi / Si

        qi = 相位覆盖方向上各车道流量的最大值
        Si = 饱和流率 (veh/h)
        """
        if not lane_flows:
            return 0.05  # 无数据时默认最低流量

        max_volume = 0.0
        for approach_idx in phase["approach_mask"]:
            # 该方向所有车道的流量
            for lane_id, stats in lane_flows.items():
                # 简化的车道-方向映射
                lane_approach = lane_id % 4
                if lane_approach == approach_idx:
                    volume = stats.get("volume", 0.0)
                    max_volume = max(max_volume, volume)

        if max_volume < 10:
            return 0.05

        # 按车道数计算总饱和流率
        sat_total = self.sat_flow_rate * len(phase["approach_mask"])
        return max_volume / sat_total

    def _get_phase_volume(self, phase: Dict,
                          lane_flows: Dict[int, Dict]) -> float:
        """获取相位的总车流量"""
        total = 0.0
        for approach_idx in phase["approach_mask"]:
            for lane_id, stats in lane_flows.items():
                lane_approach = lane_id % 4
                if lane_approach == approach_idx:
                    total += stats.get("volume", 0.0)
        return total

    def get_parameters(self) -> Dict:
        """获取当前参数配置"""
        return {
            "sat_flow_rate": self.sat_flow_rate,
            "lost_time_per_phase": self.lost_time_per_phase,
            "min_green": self.min_green,
            "max_green": self.max_green,
            "min_cycle": self.min_cycle,
            "max_cycle": self.max_cycle,
            "num_lanes_per_approach": self.num_lanes_per_approach,
        }

    def reset(self):
        """重置历史状态"""
        self._last_cycle = 60.0
        self._last_greens = {p["id"]: 20.0 for p in self.phases}
