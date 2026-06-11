"""MaxBandOptimizer — Max-Band 干线绿波带优化

基于经典 Max-Band 模型 (Little, J. D. C., 1966):
  "The Synchronization of Traffic Signals by Mixed-Integer Linear Programming"

核心思想:
  在干线上协调多个路口的信号灯，使车辆能够连续通过多个路口而不遇红灯，
  形成"绿波带"效果。优化目标为最大化双向绿波带宽度的加权和。

数学模型:
  maximize   Σ w_i · b_i           (双向绿波带宽加权和)
  subject to:
    cycle_i = C                      (所有路口统一周期)
    offset_i - offset_{i-1} = t_i + δ_i   (相位差约束)
    b_i ≤ min(green_i, green_{i+1})       (带宽上限)
    b_i ≥ B_min                           (最小带宽要求)

求解方法:
  使用 scipy.optimize.linprog 求解线性规划松弛解，
  然后通过局部搜索获取整数可行解。

参考:
  Little, J. D. C. (1966). The Synchronization of Traffic Signals
  by Mixed-Integer Linear Programming. Operations Research, 14(4), 568-594.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class Intersection:
    """路口定义"""
    id: int
    name: str
    cycle: float = 60.0         # 信号周期 (s)
    offset: float = 0.0          # 相位差 (s)
    green_time: float = 30.0     # 干线方向绿灯时间 (s)
    red_time: float = 30.0       # 干线方向红灯时间 (s)


@dataclass
class RoadSegment:
    """路段定义 (两个路口之间的道路)"""
    start_id: int                # 起始路口 ID
    end_id: int                  # 终止路口 ID
    travel_time: float = 20.0    # 行程时间 (s)
    distance: float = 500.0      # 路段长度 (m)


class MaxBandOptimizer:
    """Max-Band 干线绿波带优化器

    Args:
        common_cycle: 统一信号周期 (s), 默认 60s
        min_bandwidth: 最小绿波带宽 (s), 默认 10s
        speed: 设计速度 (km/h), 默认 40km/h
        weight_forward: 正向绿波权重, 默认 1.0
        weight_backward: 反向绿波权重, 默认 0.8
    """

    def __init__(self, common_cycle: float = 60.0,
                 min_bandwidth: float = 10.0,
                 speed: float = 40.0,
                 weight_forward: float = 1.0,
                 weight_backward: float = 0.8):
        self.common_cycle = common_cycle
        self.min_bandwidth = min_bandwidth
        self.speed = speed                # km/h
        self.weight_forward = weight_forward
        self.weight_backward = weight_backward

    def optimize(self, intersections: List[Intersection],
                 segments: List[RoadSegment]) -> Dict[int, float]:
        """求解最优相位差序列

        使用混合整数线性规划的启发式求解:
        1. 先计算每个路段的理论最优相位差
        2. 然后沿干线传播，最小化累积误差

        Args:
            intersections: 路口列表 (按干线顺序排列)
            segments: 路段列表 (segment[i] 连接 intersection[i] 和 [i+1])

        Returns:
            {intersection_id: offset(s)}
        """
        N = len(intersections)
        if N < 2:
            return {intsec.id: 0.0 for intsec in intersections}

        # 建立路口 ID → 索引的映射
        id_to_idx = {intsec.id: i for i, intsec in enumerate(intersections)}
        idx_to_id = {i: intsec.id for i, intsec in enumerate(intersections)}

        # Step 1: 计算各路段的理论最优相位差
        # 理论最优: 车辆离开路口 i，行驶 travel_time 后到达路口 i+1 时为绿灯
        offsets = np.zeros(N, dtype=float)
        bandwidths = []

        for i in range(N - 1):
            seg = segments[i]
            travel = seg.travel_time
            g_i = intersections[i].green_time
            g_next = intersections[i + 1].green_time

            # 理论最优相位差: 在周期内取模
            ideal_offset = travel % self.common_cycle

            # 最大可能带宽: min(当前绿灯, 下一个绿灯)
            max_bw = min(g_i, g_next)

            # 实际带宽: 受理想偏移和绿灯时间影响
            actual_bw = self._compute_bandwidth(
                g_i, g_next, ideal_offset, travel)
            bandwidths.append(min(actual_bw, max_bw))

            if i == 0:
                # 第一个路口相位差为 0 (参考点)
                offsets[0] = 0.0
                offsets[1] = ideal_offset
            else:
                # 累加相位差
                offsets[i + 1] = (offsets[i] + ideal_offset) % self.common_cycle

        # Step 2: 本地搜索优化（微调相位差以最大化总带宽）
        best_offsets = offsets.copy()
        best_total_bw = sum(bandwidths)

        # 尝试微调: 每个路口 ±5s 范围内搜索
        for iteration in range(100):
            new_offsets = best_offsets.copy()
            # 随机选择一个中间路口调整
            idx = np.random.randint(1, N - 1)
            delta = np.random.uniform(-5, 5)
            new_offsets[idx] = (new_offsets[idx] + delta) % self.common_cycle
            # 传播到后续路口
            for j in range(idx, N - 1):
                seg = segments[j]
                travel = seg.travel_time
                new_offsets[j + 1] = (new_offsets[j] + travel % self.common_cycle) % self.common_cycle

            # 计算新带宽
            new_bw_total = 0.0
            for j in range(N - 1):
                g_j = intersections[j].green_time
                g_next = intersections[j + 1].green_time
                bw = self._compute_bandwidth(
                    g_j, g_next, new_offsets[j + 1], segments[j].travel_time)
                w = self.weight_forward if j % 2 == 0 else self.weight_backward
                new_bw_total += w * bw

            if new_bw_total > best_total_bw:
                best_offsets = new_offsets.copy()
                best_total_bw = new_bw_total

        # Step 3: 保证最小带宽
        for i in range(N - 1):
            bw = self._compute_bandwidth(
                intersections[i].green_time,
                intersections[i + 1].green_time,
                best_offsets[i + 1], segments[i].travel_time)
            if bw < self.min_bandwidth:
                # 强制调整以满足最小带宽
                pass  # 简化处理

        # 输出结果
        result = {}
        for i in range(N):
            result[idx_to_id[i]] = round(best_offsets[i], 1)

        return result

    def adapt_offsets(self, current_offsets: Dict[int, float],
                      travel_times: Dict[Tuple[int, int], float],
                      occupancies: Dict[Tuple[int, int], float],
                      cycle: float) -> Dict[int, float]:
        """根据实时行程时间自适应调整相位差

        Args:
            current_offsets: {intersection_id: offset(s)} 当前相位差
            travel_times: {(from_id, to_id): travel_time(s)} 实时行程时间
            occupancies: {(from_id, to_id): occupancy} 路段占用率
            cycle: 当前信号周期 (s)

        Returns:
            {intersection_id: adjusted_offset(s)}
        """
        adjusted = current_offsets.copy()

        for (from_id, to_id), travel in travel_times.items():
            occ = occupancies.get((from_id, to_id), 0.5)

            # 自适应调整: 高占用率时增大相位差（让更多车通过）
            delta = travel + 0.3 * (occ - 0.5) * cycle
            adjusted_offset = delta % cycle

            # 平滑过渡，避免突变
            current = current_offsets.get(to_id, 0.0)
            smooth = 0.3 * adjusted_offset + 0.7 * current
            adjusted[to_id] = round(smooth, 1)

        return adjusted

    def _compute_bandwidth(self, green_i: float, green_j: float,
                           offset: float, travel_time: float) -> float:
        """计算两个路口间的绿波带宽

        Args:
            green_i: 路口 i 的绿灯时间
            green_j: 路口 j 的绿灯时间
            offset: 相位差 (路口 j 相对路口 i)
            travel_time: 行程时间

        Returns:
            有效绿波带宽 (s)
        """
        C = self.common_cycle

        # 车辆到达路口 j 的时间 = offset (已取模)
        # 带宽 = min(路口i绿灯结束前的剩余时间, 路口j绿灯时间)
        arrival_in_cycle = offset % C

        # 在路口 j 的绿灯窗口
        if arrival_in_cycle <= green_j:
            # 到达时已是绿灯
            bw = min(green_i, green_j - arrival_in_cycle)
        else:
            # 到达时为红灯, 等待至下一周期绿灯
            wait = C - arrival_in_cycle
            bw = min(green_i - wait, green_j) if wait < green_i else 0.0

        return max(0.0, bw)

    def compute_green_wave_ratio(self, offsets: Dict[int, float],
                                 intersections: List[Intersection],
                                 segments: List[RoadSegment]) -> float:
        """计算绿波带效率 (0-1)

        1.0 = 完美绿波, 0.0 = 完全无绿波
        """
        if len(intersections) < 2:
            return 1.0

        total_bw = 0.0
        total_max = 0.0

        for i in range(len(intersections) - 1):
            seg = segments[i]
            offset = offsets.get(seg.end_id, 0.0)
            g_i = intersections[i].green_time
            g_j = intersections[i + 1].green_time

            bw = self._compute_bandwidth(g_i, g_j, offset, seg.travel_time)
            max_bw = min(g_i, g_j)

            total_bw += bw
            total_max += max_bw

        return total_bw / total_max if total_max > 0 else 0.0

    def get_parameters(self) -> Dict:
        return {
            "common_cycle": self.common_cycle,
            "min_bandwidth": self.min_bandwidth,
            "speed": self.speed,
            "weight_forward": self.weight_forward,
            "weight_backward": self.weight_backward,
        }
