"""EventDetector — 异常交通事件检测

检测类型:
  1. 事故检测 (Accident):
     - 车辆轨迹异常 + 突然静止 + 其他车辆绕行
     - 多个车辆长时间静止且距离过近
  2. 闯红灯检测 (Red Light Running):
     - 检测框在红灯相位进入路口区域
  3. 特种车辆识别 (Emergency Vehicle):
     - 基于视觉特征的救护车/消防车/警车检测

输入: 跟踪轨迹 + 当前相位状态
输出: {event_type, timestamp, location, confidence, details}
"""

import numpy as np
from collections import deque, defaultdict
from typing import List, Dict, Optional, Tuple
import time


class EventDetector:
    """异常交通事件检测器

    Args:
        intersection_zone: 路口区域 [x1, y1, x2, y2] (图像坐标)
        speed_anomaly_thresh: 异常速度阈值 (m/s)
        stop_time_thresh: 静止判定时间 (秒)
        accident_vehicle_min: 事故至少涉及车辆数
    """

    # 类别映射
    CLASS_VEHICLE = 0
    CLASS_PEDESTRIAN = 1
    CLASS_CYCLIST = 2
    CLASS_EMERGENCY = 3

    def __init__(self, intersection_zone: Optional[List[int]] = None,
                 speed_anomaly_thresh: float = 0.5,
                 stop_time_thresh: float = 3.0,
                 accident_vehicle_min: int = 2):
        # 路口区域 (图像坐标)
        self.intersection_zone = intersection_zone or [200, 200, 440, 440]
        self.speed_anomaly_thresh = speed_anomaly_thresh
        self.stop_time_thresh = stop_time_thresh
        self.accident_vehicle_min = accident_vehicle_min

        # 轨迹状态缓存 {track_id: {"positions": deque, "last_motion": float}}
        self.track_cache: Dict[int, Dict] = defaultdict(
            lambda: {"positions": deque(maxlen=100),
                     "stopped_since": None,
                     "last_speed": 0.0})

        # 检测到的事件列表
        self.detected_events: deque = deque(maxlen=50)

        # 信号灯相位状态
        self.current_phase: str = "red"  # "red", "green", "yellow"

        # 事件 ID 计数器
        self._event_id = 0

    def update(self, tracks: List[Dict], phase: Optional[str] = None,
               timestamp: Optional[float] = None) -> List[Dict]:
        """更新事件检测

        Args:
            tracks: ByteTrack 跟踪结果
                [{"track_id": int, "bbox": (x1,y1,x2,y2), "score": float,
                  "label": int, "velocity": (vx, vy)}, ...]
            phase: 当前信号灯相位 ("red"/"green"/"yellow")
            timestamp: 时间戳

        Returns:
            list of dict: 检测到的事件
                [{"event_id": int, "event_type": str, "timestamp": float,
                  "location": (x, y), "confidence": float,
                  "details": dict, "tracks_involved": [int, ...]}, ...]
        """
        if phase is not None:
            self.current_phase = phase
        now = timestamp or time.time()

        events = []

        # ---- Step 1: 更新轨迹缓存 ----
        self._update_cache(tracks, now)

        # ---- Step 2: 事件检测 ----
        # 2.1 事故检测
        accident_events = self._detect_accidents(tracks, now)
        events.extend(accident_events)

        # 2.2 闯红灯检测
        redlight_events = self._detect_red_light_running(tracks, now)
        events.extend(redlight_events)

        # 2.3 特种车辆检测
        emergency_events = self._detect_emergency_vehicles(tracks, now)
        events.extend(emergency_events)

        # ---- Step 3: 记录事件 ----
        for event in events:
            event["event_id"] = self._next_event_id()
            event["timestamp"] = now
            self.detected_events.append(event)

        return events

    def _update_cache(self, tracks: List[Dict], now: float):
        """更新轨迹缓存"""
        seen_ids = set()
        for track in tracks:
            track_id = track["track_id"]
            seen_ids.add(track_id)
            bbox = track["bbox"]
            x_center = (bbox[0] + bbox[2]) / 2
            y_center = (bbox[1] + bbox[3]) / 2

            cache = self.track_cache[track_id]
            cache["positions"].append((now, x_center, y_center))

            # 计算速度
            pos_list = list(cache["positions"])
            if len(pos_list) >= 2:
                t0, x0, y0 = pos_list[-2]
                t1, x1, y1 = pos_list[-1]
                dt = t1 - t0
                if dt > 0:
                    speed = np.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2) / dt
                    cache["last_speed"] = speed
                else:
                    speed = cache.get("last_speed", 0.0)
            else:
                speed = cache.get("last_speed", 0.0)

            # 静止状态判断
            if speed < self.speed_anomaly_thresh:
                if cache["stopped_since"] is None:
                    cache["stopped_since"] = now
            else:
                cache["stopped_since"] = None

        # 清理过期轨迹
        for tid in list(self.track_cache.keys()):
            if tid not in seen_ids and now - self.track_cache[tid]["positions"][-1][0] > 10.0:
                del self.track_cache[tid]

    def _detect_accidents(self, tracks: List[Dict], now: float) -> List[Dict]:
        """事故检测

        检测逻辑:
          1. 查找路口区域内静止车辆
          2. 检查是否有多个车辆同时静止
          3. 静止时间超过阈值
        """
        events = []
        stopped_vehicles = []

        for track in tracks:
            track_id = track["track_id"]
            if track["label"] != self.CLASS_VEHICLE and track["label"] != self.CLASS_EMERGENCY:
                continue

            cache = self.track_cache.get(track_id)
            if cache is None:
                continue

            # 检查是否在路口区域
            bbox = track["bbox"]
            x_center = (bbox[0] + bbox[2]) / 2
            y_center = (bbox[1] + bbox[3]) / 2

            in_zone = (self.intersection_zone[0] <= x_center <= self.intersection_zone[2] and
                       self.intersection_zone[1] <= y_center <= self.intersection_zone[3])

            if not in_zone:
                continue

            # 检查静止时间
            if cache["stopped_since"] is not None:
                stop_duration = now - cache["stopped_since"]
                if stop_duration >= self.stop_time_thresh:
                    stopped_vehicles.append((track_id, stop_duration, (x_center, y_center)))

        # 如果多个车辆同时静止在路口区域，判定为事故
        if len(stopped_vehicles) >= self.accident_vehicle_min:
            location = tuple(np.mean([s[2] for s in stopped_vehicles], axis=0))
            max_stop = max(s[1] for s in stopped_vehicles)
            confidence = min(1.0, 0.5 + 0.1 * (max_stop - self.stop_time_thresh))
            events.append({
                "event_type": "accident",
                "location": location,
                "confidence": confidence,
                "details": {
                    "stopped_count": len(stopped_vehicles),
                    "max_stop_duration": max_stop,
                    "vehicles": [s[0] for s in stopped_vehicles],
                },
                "tracks_involved": [s[0] for s in stopped_vehicles],
            })

        return events

    def _detect_red_light_running(self, tracks: List[Dict], now: float) -> List[Dict]:
        """闯红灯检测

        检测逻辑:
          1. 当前相位为红灯
          2. 车辆从停车线附近进入路口区域
          3. 速度不为零（不是停止在路口内）
        """
        events = []

        if self.current_phase != "red":
            return events

        # 停车线: 路口区域上边界扩展
        stop_line_y = self.intersection_zone[1]

        for track in tracks:
            if track["label"] != self.CLASS_VEHICLE:
                continue

            bbox = track["bbox"]
            x_center = (bbox[0] + bbox[2]) / 2
            y_bottom = bbox[3]  # 车辆底部

            # 车辆底部刚通过停车线，进入路口区域
            passed_stop = (self.intersection_zone[0] <= x_center <= self.intersection_zone[2] and
                           stop_line_y - 20 <= y_bottom <= stop_line_y + 30)

            # 且车辆是运动的
            track_id = track["track_id"]
            cache = self.track_cache.get(track_id)
            speed = cache.get("last_speed", 0.0) if cache else 0.0

            if passed_stop and speed > self.speed_anomaly_thresh:
                confidence = min(1.0, 0.5 + speed * 0.05)
                events.append({
                    "event_type": "red_light_running",
                    "location": (x_center, y_bottom),
                    "confidence": confidence,
                    "details": {
                        "track_id": track_id,
                        "speed": speed,
                        "phase": "red",
                    },
                    "tracks_involved": [track_id],
                })

        return events

    def _detect_emergency_vehicles(self, tracks: List[Dict], now: float) -> List[Dict]:
        """特种车辆检测

        检测逻辑:
          1. 检测 emergency_vehicle 类别
          2. 特种车辆出现触发事件
        """
        events = []

        for track in tracks:
            if track["label"] != self.CLASS_EMERGENCY:
                continue

            track_id = track["track_id"]
            bbox = track["bbox"]
            x_center = (bbox[0] + bbox[2]) / 2
            y_center = (bbox[1] + bbox[3]) / 2

            # 检查是否在路口附近
            near_intersection = (self.intersection_zone[0] - 50 <= x_center <= self.intersection_zone[2] + 50 and
                                 self.intersection_zone[1] - 50 <= y_center <= self.intersection_zone[3] + 50)

            events.append({
                "event_type": "emergency_vehicle",
                "location": (x_center, y_center),
                "confidence": track.get("score", 0.0),
                "details": {
                    "track_id": track_id,
                    "near_intersection": near_intersection,
                },
                "tracks_involved": [track_id],
            })

        return events

    def set_phase(self, phase: str):
        """设置当前相位"""
        self.current_phase = phase

    def get_recent_events(self, seconds: float = 10.0) -> List[Dict]:
        """获取最近的事件"""
        now = time.time()
        return [e for e in self.detected_events
                if now - e.get("timestamp", now) < seconds]

    def _next_event_id(self) -> int:
        self._event_id += 1
        return self._event_id - 1

    def reset(self):
        """重置检测器状态"""
        self.track_cache.clear()
        self.detected_events.clear()
        self._event_id = 0
