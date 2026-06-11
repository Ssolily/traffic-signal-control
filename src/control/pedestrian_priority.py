"""PedestrianPriorityController — 行人/非机动车优先控制器

逻辑:
  1. 行人优先: 等待人数 > threshold 时，触发行人相位
  2. 非机动车优先: 等待人数 > threshold 时，提前放行 3s
  3. 紧急车辆优先: 检测到特种车辆时，立即切换至其方向绿灯
"""

from typing import Dict, Optional


class PedestrianPriorityController:
    """行人及非机动车优先控制器

    Args:
        ped_threshold: 行人等待触发阈值 (人), 默认 10
        ebike_threshold: 非机动车等待触发阈值 (辆), 默认 8
        min_ped_green: 行人最小绿灯时间 (s), 默认 15
        ped_green_ratio: 行人绿灯与同向机动车绿灯的比例, 默认 0.4
        ebike_early_start: 非机动车提前放行时间 (s), 默认 3
        emer_preempt_duration: 紧急车辆优先通行时长 (s), 默认 30
    """

    def __init__(self, ped_threshold: int = 10,
                 ebike_threshold: int = 8,
                 min_ped_green: float = 15.0,
                 ped_green_ratio: float = 0.4,
                 ebike_early_start: float = 3.0,
                 emer_preempt_duration: float = 30.0):
        self.ped_threshold = ped_threshold
        self.ebike_threshold = ebike_threshold
        self.min_ped_green = min_ped_green
        self.ped_green_ratio = ped_green_ratio
        self.ebike_early_start = ebike_early_start
        self.emer_preempt_duration = emer_preempt_duration

        # 内部状态
        self._emergency_mode = False
        self._emergency_phase = -1
        self._emergency_timer = 0.0
        self._ped_phase_active = False

    def apply_priority(self, greens: Dict[int, float],
                       traffic_state: Dict) -> Dict[int, float]:
        """应用优先逻辑，返回调整后的绿灯时长

        Args:
            greens: {phase_id: green_time(s)} — 当前绿灯方案
            traffic_state: {
                "pedestrian_waiting": int,      # 等待行人数量
                "ebike_waiting": int,            # 等待非机动车数量
                "pedestrian_phase_id": int,      # 行人相位 ID
                "current_phase": int,            # 当前运行相位
                "phase_elapsed": float,          # 当前相位已运行时间
                "emergency_events": list,        # 紧急车辆事件列表
                "pedestrian_locations": list,    # 行人位置
            }

        Returns:
            {phase_id: adjusted_green_time(s)}
        """
        adjusted = greens.copy()
        ts = traffic_state

        # ---- 1. 紧急车辆优先 (最高优先级) ----
        emer_events = ts.get("emergency_events", [])
        if emer_events and not self._emergency_mode:
            # 进入紧急模式
            self._emergency_mode = True
            self._emergency_timer = self.emer_preempt_duration
            # 查找特种车辆所在方向
            for event in emer_events:
                if event.get("event_type") == "emergency_vehicle":
                    details = event.get("details", {})
                    if details.get("near_intersection"):
                        self._emergency_phase = 0  # 默认为相位0
                        break

        if self._emergency_mode:
            # 紧急模式: 只保留紧急车辆方向的绿灯
            for pid in adjusted:
                if pid == self._emergency_phase:
                    adjusted[pid] = self._emergency_timer
                else:
                    adjusted[pid] = 0.0
            self._emergency_timer -= 1.0  # 每秒递减
            if self._emergency_timer <= 0:
                self._emergency_mode = False
                self._emergency_phase = -1
            return adjusted

        # ---- 2. 行人优先 ----
        ped_waiting = ts.get("pedestrian_waiting", 0)
        ped_phase_id = ts.get("pedestrian_phase_id", None)

        if ped_waiting >= self.ped_threshold and ped_phase_id is not None:
            self._ped_phase_active = True
            # 行人绿灯 = max(min_ped_green, 同向机动车绿灯 * ratio)
            veh_green = adjusted.get(ped_phase_id, self.min_ped_green)
            ped_green = max(self.min_ped_green, veh_green * self.ped_green_ratio)
            adjusted[ped_phase_id] = max(adjusted.get(ped_phase_id, 0), ped_green)
        else:
            self._ped_phase_active = False

        # ---- 3. 非机动车优先 ----
        ebike_waiting = ts.get("ebike_waiting", 0)
        ebike_phase_id = ts.get("ebike_phase_id", None)

        if ebike_waiting >= self.ebike_threshold and ebike_phase_id is not None:
            # 非机动车相位提前 3s 放行: 通过相位顺序调整实现
            # 这里返回标记，由 PhaseController 处理
            adjusted["_ebike_early_start"] = self.ebike_early_start
            adjusted["_ebike_phase_id"] = ebike_phase_id

        return adjusted

    def is_emergency_mode(self) -> bool:
        """是否处于紧急车辆优先模式"""
        return self._emergency_mode

    def is_ped_phase_active(self) -> bool:
        """行人相位是否激活"""
        return self._ped_phase_active

    def reset(self):
        """重置优先控制器"""
        self._emergency_mode = False
        self._emergency_phase = -1
        self._emergency_timer = 0.0
        self._ped_phase_active = False
