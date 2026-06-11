"""PhaseController — 信号相位切换控制器

管理 NEMA 标准 8 相位 (简化版 4 相位):
  Phase 0: 南北直行+右转
  Phase 1: 南北左转
  Phase 2: 东西直行+右转
  Phase 3: 东西左转

功能:
  - 相位顺序管理
  - 黄灯 + 全红清空时间
  - 最小绿灯时间保护
  - 最大绿灯时间限制
  - 动态相位排序
"""

import numpy as np
from typing import Dict, List, Optional


class PhaseState:
    """单个相位状态"""
    def __init__(self, phase_id: int, name: str):
        self.id = phase_id
        self.name = name
        self.green_time = 0.0       # 当前周期分配的绿灯时长 (s)
        self.elapsed = 0.0           # 已运行时间 (s)
        self.is_active = False       # 是否正在运行
        self.yellow_time = 3.0       # 黄灯时长 (s)
        self.all_red_time = 1.0      # 全红清空时间 (s)
        self.min_green = 15.0        # 最小绿灯时间
        self.max_green = 120.0       # 最大绿灯时间
        self.phase_type = "vehicle"  # vehicle / pedestrian

    def reset(self):
        self.elapsed = 0.0
        self.is_active = False

    def tick(self, dt: float = 1.0):
        """计时更新"""
        self.elapsed += dt


class PhaseController:
    """信号相位切换控制器

    Args:
        phase_defs: 相位定义列表 [{id, name, type, ...}]
        yellow_time: 黄灯时长 (s), 默认 3s
        all_red_time: 全红清空时间 (s), 默认 1s
        min_green: 最小绿灯时间 (s), 默认 15s
        max_green: 最大绿灯时间 (s), 默认 120s
    """

    # 相位状态常量
    STATE_INIT = "init"
    STATE_GREEN = "green"
    STATE_YELLOW = "yellow"
    STATE_ALL_RED = "all_red"
    STATE_RED = "red"

    def __init__(self, phase_defs: Optional[List[Dict]] = None,
                 yellow_time: float = 3.0, all_red_time: float = 1.0,
                 min_green: float = 15.0, max_green: float = 120.0):
        # 默认四相位
        self.phase_defs = phase_defs or [
            {"id": 0, "name": "南北直行+右转", "type": "vehicle"},
            {"id": 1, "name": "南北左转", "type": "vehicle"},
            {"id": 2, "name": "东西直行+右转", "type": "vehicle"},
            {"id": 3, "name": "东西左转", "type": "vehicle"},
        ]

        # 初始化相位状态
        self.phases: Dict[int, PhaseState] = {}
        for p in self.phase_defs:
            state = PhaseState(p["id"], p["name"])
            state.yellow_time = yellow_time
            state.all_red_time = all_red_time
            state.min_green = min_green
            state.max_green = max_green
            state.phase_type = p.get("type", "vehicle")
            self.phases[p["id"]] = state

        # 相位顺序 (默认 0-1-2-3)
        self.phase_order: List[int] = [p["id"] for p in self.phase_defs]
        self._order_index = 0

        # 当前状态
        self.current_phase_id: int = self.phase_order[0]
        self.current_state: str = self.STATE_RED
        self.state_timer: float = 0.0

        # 黄灯/全红计时
        self._yellow_remaining: float = 0.0
        self._all_red_remaining: float = 0.0

        # 非机动车提前标记
        self._ebike_early_phase: Optional[int] = None
        self._ebike_early_duration: float = 0.0

    def set_green_times(self, greens: Dict[int, float]):
        """设置各相位绿灯时长

        Args:
            greens: {phase_id: green_time(s)}
        """
        for pid, gt in greens.items():
            if pid in self.phases:
                self.phases[pid].green_time = np.clip(
                    gt, self.phases[pid].min_green, self.phases[pid].max_green)

    def set_phase_order(self, order: List[int]):
        """设置相位运行顺序

        Args:
            order: 相位 ID 列表
        """
        valid = [oid for oid in order if oid in self.phases]
        if len(valid) == len(self.phases):
            self.phase_order = valid

    def set_ebike_early(self, phase_id: int, duration: float):
        """设置非机动车提前放行"""
        self._ebike_early_phase = phase_id
        self._ebike_early_duration = duration

    def tick(self, dt: float = 1.0) -> Dict:
        """时间步进，返回当前信号状态

        Args:
            dt: 时间步长 (s), 默认 1s

        Returns:
            {phase_id: {"state": str, "remaining": float,
                        "is_yellow": bool, "is_green": bool}}
        """
        self.state_timer += dt

        # ---- 非机动车提前放行 ----
        if self._ebike_early_phase is not None and self._ebike_early_duration > 0:
            # 在切换到下一相位前，提前放行非机动车相位
            self._ebike_early_duration -= dt
            if self._ebike_early_duration <= 0:
                self._ebike_early_phase = None

        # ---- 更新当前相位状态 ----
        current = self.phases[self.current_phase_id]
        current.tick(dt)

        # ---- 状态机 ----
        if self.current_state == self.STATE_GREEN:
            # 检查是否该切换
            green_end = current.green_time
            if self._ebike_early_phase is not None and self._ebike_early_phase == self.current_phase_id:
                green_end += self._ebike_early_duration  # 非机动车提前结束

            if current.elapsed >= green_end:
                # 进入黄灯
                self.current_state = self.STATE_YELLOW
                self._yellow_remaining = current.yellow_time
                self.state_timer = 0.0

        elif self.current_state == self.STATE_YELLOW:
            self._yellow_remaining -= dt
            if self._yellow_remaining <= 0:
                # 进入全红清空
                self.current_state = self.STATE_ALL_RED
                self._all_red_remaining = current.all_red_time
                self.state_timer = 0.0

        elif self.current_state == self.STATE_ALL_RED:
            self._all_red_remaining -= dt
            if self._all_red_remaining <= 0:
                # 切换到下一相位
                self._advance_phase()

        elif self.current_state == self.STATE_RED:
            # 初始状态，直接进入第一个相位的绿灯
            self.current_state = self.STATE_GREEN
            current.is_active = True
            current.elapsed = 0.0
            self.state_timer = 0.0

        # ---- 生成输出 ----
        output = {}
        for pid, phase in self.phases.items():
            if pid == self.current_phase_id:
                output[pid] = {
                    "state": self.current_state,
                    "remaining": self._get_remaining(pid),
                    "is_green": self.current_state == self.STATE_GREEN,
                    "is_yellow": self.current_state == self.STATE_YELLOW,
                    "is_red": self.current_state in (self.STATE_RED, self.STATE_ALL_RED),
                    "elapsed": phase.elapsed,
                    "green_time": phase.green_time,
                }
            else:
                # 其他相位均为红灯
                output[pid] = {
                    "state": self.STATE_RED,
                    "remaining": 0.0,
                    "is_green": False,
                    "is_yellow": False,
                    "is_red": True,
                    "elapsed": 0.0,
                    "green_time": phase.green_time,
                }

        # 非机动车提前放行标记
        if self._ebike_early_phase is not None:
            output["_ebike_early"] = {
                "phase_id": self._ebike_early_phase,
                "remaining": self._ebike_early_duration,
            }

        return output

    def _advance_phase(self):
        """切换到下一相位"""
        # 重置当前相位
        self.phases[self.current_phase_id].is_active = False

        # 切换到下一个
        self._order_index = (self._order_index + 1) % len(self.phase_order)
        self.current_phase_id = self.phase_order[self._order_index]

        # 激活新相位
        new_phase = self.phases[self.current_phase_id]
        new_phase.is_active = True
        new_phase.elapsed = 0.0

        self.current_state = self.STATE_GREEN
        self.state_timer = 0.0

    def _get_remaining(self, phase_id: int) -> float:
        """获取当前状态剩余时间"""
        if self.current_phase_id != phase_id:
            return 0.0
        if self.current_state == self.STATE_GREEN:
            current = self.phases[phase_id]
            return max(0, current.green_time - current.elapsed)
        elif self.current_state == self.STATE_YELLOW:
            return max(0, self._yellow_remaining)
        elif self.current_state == self.STATE_ALL_RED:
            return max(0, self._all_red_remaining)
        return 0.0

    def get_output(self) -> Dict:
        """获取当前所有相位的信号状态

        Returns:
            {phase_id: {
                "state": "green"/"yellow"/"red",
                "remaining": float,  # 剩余时间 (s)
            }}
        """
        output = {}
        for pid, phase in self.phases.items():
            if pid == self.current_phase_id:
                output[pid] = {
                    "state": self.current_state,
                    "remaining": self._get_remaining(pid),
                }
            else:
                output[pid] = {
                    "state": self.STATE_RED,
                    "remaining": 0.0,
                }
        return output

    def get_current_green_phase(self) -> int:
        """获取当前绿灯相位 ID"""
        if self.current_state == self.STATE_GREEN:
            return self.current_phase_id
        return -1

    def reset(self):
        """重置控制器"""
        for phase in self.phases.values():
            phase.reset()
        self._order_index = 0
        self.current_phase_id = self.phase_order[0]
        self.current_state = self.STATE_RED
        self.state_timer = 0.0
        self._yellow_remaining = 0.0
        self._all_red_remaining = 0.0
        self._ebike_early_phase = None
        self._ebike_early_duration = 0.0
