"""TrafficMetrics — 通行效率指标计算器

计算城市交通控制系统综合性能指标:
  - average_delay: 平均延误 (s/veh)
  - queue_length: 各车道排队长度 (veh)
  - throughput: 通行能力 (veh/h)
  - ped_wait_time: 行人等待时间 (s)
  - emer_delay: 紧急车辆延误 (s)
  - green_wave_bandwidth: 绿波带宽 (s)

输入: 视觉感知数据 + 控制日志 + 仿真输出
输出: 结构化指标报告 (JSON)
"""

import numpy as np
from typing import Dict, List, Optional
from collections import deque, defaultdict
from datetime import datetime
import json


class TrafficMetrics:
    """通行效率指标计算器

    Args:
        window_size: 统计窗口 (周期数), 默认 10
        history_len: 历史记录长度, 默认 100
    """

    def __init__(self, window_size: int = 10, history_len: int = 100):
        self.window_size = window_size
        self.history_len = history_len

        # 历史数据
        self._delays: deque = deque(maxlen=history_len)
        self._throughputs: deque = deque(maxlen=history_len)
        self._queue_lengths: deque = deque(maxlen=history_len)
        self._ped_wait_times: deque = deque(maxlen=history_len)
        self._emer_delays: deque = deque(maxlen=history_len)
        self._green_wave_ratios: deque = deque(maxlen=history_len)
        self._cycle_times: deque = deque(maxlen=history_len)
        self._occupancies: deque = deque(maxlen=history_len)

        # 累计
        self._total_vehicles = 0
        self._total_emergency = 0

    def update(self, perception_data: Dict, control_log: Dict,
               coordination_data: Optional[Dict] = None) -> Dict:
        """更新指标 (每周期调用)

        Args:
            perception_data: {
                "lane_flows": {lane_id: {volume, speed, occupancy, queue_length}},
                "events": [{event_type, ...}],
            }
            control_log: {
                "phases": {phase_id: {green_time, elapsed}},
                "cycle": float,
                "pedestrian_waiting": int,
            }
            coordination_data: {
                "green_wave_ratio": float,
                "offsets": {intersection_id: offset},
            }

        Returns:
            {metric_name: value}
        """
        # ---- 1. 平均延误 ----
        avg_delay = self._compute_delay(perception_data, control_log)
        self._delays.append(avg_delay)

        # ---- 2. 通行能力 ----
        throughput = self._compute_throughput(perception_data)
        self._throughputs.append(throughput)

        # ---- 3. 排队长度 ----
        queue = self._compute_queue(perception_data)
        self._queue_lengths.append(queue)

        # ---- 4. 行人等待时间 ----
        ped_wait = self._compute_ped_wait(control_log)
        self._ped_wait_times.append(ped_wait)

        # ---- 5. 紧急车辆延误 ----
        emer_delay = self._compute_emer_delay(perception_data)
        self._emer_delays.append(emer_delay)

        # ---- 6. 绿波带宽 ----
        if coordination_data:
            gw_ratio = coordination_data.get("green_wave_ratio", 0)
            self._green_wave_ratios.append(gw_ratio)

        # ---- 7. 周期 ----
        cycle = control_log.get("cycle", 60)
        self._cycle_times.append(cycle)

        # ---- 8. 平均占用率 ----
        occ = self._compute_occupancy(perception_data)
        self._occupancies.append(occ)

        # 累计
        lane_flows = perception_data.get("lane_flows", {})
        for lid, data in lane_flows.items():
            self._total_vehicles += data.get("vehicles", 0)

        events = perception_data.get("events", [])
        for e in events:
            if e.get("event_type") == "emergency_vehicle":
                self._total_emergency += 1

        # 返回当前指标
        return self.get_current_metrics()

    def get_current_metrics(self) -> Dict:
        """获取当前周期指标"""
        return {
            "average_delay": round(np.mean(self._delays) if self._delays else 0, 1),
            "average_delay_max": round(max(self._delays) if self._delays else 0, 1),
            "throughput": round(np.mean(self._throughputs) if self._throughputs else 0, 0),
            "queue_length": round(np.mean(self._queue_lengths) if self._queue_lengths else 0, 1),
            "queue_length_max": round(max(self._queue_lengths) if self._queue_lengths else 0, 0),
            "ped_wait_time": round(np.mean(self._ped_wait_times) if self._ped_wait_times else 0, 1),
            "emer_delay": round(np.mean(self._emer_delays) if self._emer_delays else 0, 1),
            "green_wave_ratio": round(np.mean(self._green_wave_ratios) if self._green_wave_ratios else 0, 3),
            "avg_cycle": round(np.mean(self._cycle_times) if self._cycle_times else 60, 1),
            "avg_occupancy": round(np.mean(self._occupancies) if self._occupancies else 0, 3),
            "total_vehicles_processed": self._total_vehicles,
            "total_emergency_events": self._total_emergency,
        }

    def get_summary_report(self) -> Dict:
        """获取综合评估报告"""
        metrics = self.get_current_metrics()

        # 等级评定
        levels = {}
        if metrics["average_delay"] < 30:
            levels["delay_level"] = "A (优)"
        elif metrics["average_delay"] < 50:
            levels["delay_level"] = "B (良)"
        elif metrics["average_delay"] < 80:
            levels["delay_level"] = "C (中)"
        else:
            levels["delay_level"] = "D (差)"

        if metrics["green_wave_ratio"] > 0.7:
            levels["green_wave_level"] = "A (优)"
        elif metrics["green_wave_ratio"] > 0.5:
            levels["green_wave_level"] = "B (良)"
        elif metrics["green_wave_ratio"] > 0.3:
            levels["green_wave_level"] = "C (中)"
        else:
            levels["green_wave_level"] = "D (差)"

        if metrics["avg_occupancy"] < 0.5:
            levels["occupancy_level"] = "A (低负载)"
        elif metrics["avg_occupancy"] < 0.75:
            levels["occupancy_level"] = "B (适中)"
        elif metrics["avg_occupancy"] < 0.9:
            levels["occupancy_level"] = "C (高负载)"
        else:
            levels["occupancy_level"] = "D (饱和)"

        return {
            "timestamp": datetime.now().isoformat(),
            "metrics": metrics,
            "levels": levels,
            "total_cycles_analyzed": len(self._delays),
        }

    def _compute_delay(self, perception: Dict, control: Dict) -> float:
        """计算平均延误 (s/veh)"""
        lane_flows = perception.get("lane_flows", {})
        queue = sum(s.get("queue_length", 0) for s in lane_flows.values())
        cycle = control.get("cycle", 60)
        # 简单估算: 每辆车平均等待半个红灯时长
        red_ratio = 0.5  # 假设红绿灯各半
        return queue * cycle * red_ratio / max(1, len(lane_flows))

    def _compute_throughput(self, perception: Dict) -> float:
        """计算通行能力 (veh/h)"""
        lane_flows = perception.get("lane_flows", {})
        total = sum(s.get("volume", 0) for s in lane_flows.values())
        return total

    def _compute_queue(self, perception: Dict) -> float:
        """计算平均排队长度"""
        lane_flows = perception.get("lane_flows", {})
        queues = [s.get("queue_length", 0) for s in lane_flows.values()]
        return np.mean(queues) if queues else 0

    def _compute_ped_wait(self, control: Dict) -> float:
        """计算行人等待时间"""
        # 行人等待人数 * 红灯时间 / 2 (平均等待)
        ped_waiting = control.get("pedestrian_waiting", 0)
        cycle = control.get("cycle", 60)
        return ped_waiting * cycle * 0.25

    def _compute_emer_delay(self, perception: Dict) -> float:
        """计算紧急车辆延误"""
        events = perception.get("events", [])
        emer_events = [e for e in events if e.get("event_type") == "emergency_vehicle"]
        if not emer_events:
            return 0.0
        # 简化为固定值
        return 5.0 * len(emer_events)

    def _compute_occupancy(self, perception: Dict) -> float:
        """计算平均占用率"""
        lane_flows = perception.get("lane_flows", {})
        occs = [s.get("occupancy", 0) for s in lane_flows.values()]
        return np.mean(occs) if occs else 0

    def reset(self):
        """重置所有统计"""
        self._delays.clear()
        self._throughputs.clear()
        self._queue_lengths.clear()
        self._ped_wait_times.clear()
        self._emer_delays.clear()
        self._green_wave_ratios.clear()
        self._cycle_times.clear()
        self._occupancies.clear()
        self._total_vehicles = 0
        self._total_emergency = 0

    def export_json(self, path: str):
        """导出指标报告为 JSON"""
        report = self.get_summary_report()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
