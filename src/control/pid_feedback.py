"""PIDFeedbackController — PID 流量反馈修正

对 Webster 输出的基础绿灯时长进行实时微调:
  g_adjusted(t) = gi + kp * e(t) + ki * integral(e) + kd * de/dt

e(t) = q_target - q_current
  q_target: 目标通行能力 (veh/h)
  q_current: 当前检测实际通行量

输入: Webster 计算的相位绿灯时间 + 实时流量检测
输出: PID 修正后的绿灯时间
"""

import numpy as np
from typing import Dict


class PIDFeedbackController:
    """PID 流量反馈修正器

    Args:
        kp: 比例系数 — 对当前误差即时响应
        ki: 积分系数 — 消除稳态误差
        kd: 微分系数 — 抑制超调
        target_occupancy: 目标车道占用率 (0-1), 默认 0.8
        output_limits: 修正幅度限幅 (秒), 默认 [-10, 10]
    """

    def __init__(self, kp: float = 0.3, ki: float = 0.05, kd: float = 0.1,
                 target_occupancy: float = 0.8,
                 output_limits: tuple = (-10.0, 10.0)):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.target_occupancy = target_occupancy
        self.output_limits = output_limits

        # 内部状态
        self._integral: Dict[int, float] = {}      # 每相位的积分项
        self._prev_error: Dict[int, float] = {}     # 每相位的上次误差
        self._timestep: float = 1.0                  # 时间步长 (s)

    def update(self, phase_greens: Dict[int, float],
               lane_flows: Dict[int, Dict],
               phase_occupancy: Dict[int, float]) -> Dict[int, float]:
        """计算 PID 修正后的绿灯时长

        Args:
            phase_greens: {phase_id: green_time(s)} — Webster 原始输出
            lane_flows: {lane_id: {volume, occupancy, ...}}
            phase_occupancy: {phase_id: 车道占用率}

        Returns:
            {phase_id: adjusted_green_time(s)}
        """
        adjusted = {}

        for phase_id, base_green in phase_greens.items():
            # 计算当前相位的误差
            occ = phase_occupancy.get(phase_id, 0.0)
            error = self.target_occupancy - occ

            # 积分项
            if phase_id not in self._integral:
                self._integral[phase_id] = 0.0
            self._integral[phase_id] += error * self._timestep
            self._integral[phase_id] = np.clip(self._integral[phase_id], -5.0, 5.0)

            # 微分项
            if phase_id not in self._prev_error:
                self._prev_error[phase_id] = error
            derivative = (error - self._prev_error[phase_id]) / max(self._timestep, 0.01)
            self._prev_error[phase_id] = error

            # PID 输出
            correction = self.kp * error + self.ki * self._integral[phase_id] + self.kd * derivative

            # 限幅
            correction = np.clip(correction, self.output_limits[0], self.output_limits[1])

            adjusted[phase_id] = round(base_green + correction, 1)

        return adjusted

    def reset(self):
        """重置 PID 状态"""
        self._integral.clear()
        self._prev_error.clear()
