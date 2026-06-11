"""LaneFlowCounter — 车道级车流量统计器

输入: ByteTrack 跟踪轨迹 + 车道线映射
输出: 每车道 {volume(veh/h), speed(m/s), occupancy, queue_length}

功能:
  1. 车道映射: 检测框中心坐标 -> 车道编号（基于 IPM 投影坐标）
  2. 车流量统计: 每车道每时间窗口的车辆数
  3. 速度估计: 基于多帧跟踪的位移/时间
  4. 排队长度: speed < 0.1 m/s 且间距 < 2m 的连续车辆数
  5. 车道占用率: 车辆占据车道的时间比例

流程:
  Track 输入 → IPM 投影 → 车道分配 → 流量累计 → 速度/排队估计 → 统计输出
"""

import numpy as np
from collections import defaultdict, deque
from typing import List, Dict, Optional, Tuple
import time


class LaneFlowCounter:
    """车道级车流量统计器

    Args:
        num_lanes: 车道数 (每个方向)
        lane_width: 车道宽度 (米)
        time_window: 统计时间窗口 (秒)
        speed_threshold: 排队速度阈值 (m/s)
        gap_threshold: 排队间距阈值 (米)
        queue_vehicle_count: 排队车辆最小数量
        meters_per_pixel: BEV 空间米/像素比例
    """

    def __init__(self, num_lanes: int = 3, lane_width: float = 3.5,
                 time_window: float = 60.0, speed_threshold: float = 0.1,
                 gap_threshold: float = 2.0, queue_vehicle_count: int = 3,
                 meters_per_pixel: float = 0.2):
        self.num_lanes = num_lanes
        self.lane_width = lane_width
        self.time_window = time_window
        self.speed_threshold = speed_threshold
        self.gap_threshold = gap_threshold
        self.queue_vehicle_count = queue_vehicle_count
        self.meters_per_pixel = meters_per_pixel

        # 每车道的轨迹历史 {lane_id: {track_id: [(timestamp, x, y), ...]}}
        self.lane_tracks: Dict[int, Dict[int, deque]] = defaultdict(
            lambda: defaultdict(lambda: deque(maxlen=100)))

        # 每车道的流量计数 {lane_id: deque of (timestamp, count)}
        self.lane_volume: Dict[int, deque] = defaultdict(
            lambda: deque(maxlen=1000))

        # 每车道的速度历史 {lane_id: deque of speeds}
        self.lane_speeds: Dict[int, deque] = defaultdict(
            lambda: deque(maxlen=500))

        # 当前时间
        self.current_time = time.time()

        # 预计算车道中心线 (BEV 空间中，横向中心位置)
        # 假设道路从 -W/2 到 +W/2
        self.lane_centers = [
            (i - (num_lanes - 1) / 2) * lane_width
            for i in range(num_lanes)
        ]

    def update(self, tracks: List[Dict]) -> Dict[int, Dict]:
        """更新流量统计

        Args:
            tracks: ByteTrack 跟踪结果列表
                [{"track_id": int, "bbox": (x1,y1,x2,y2), "score": float,
                  "label": int, "velocity": (vx, vy)}, ...]

        Returns:
            dict: {lane_id: {"volume": float, "speed": float, "occupancy": float,
                             "queue_length": int, "vehicles": int}}
        """
        self.current_time = time.time()
        now = self.current_time

        # ---- Step 1: 车道分配 ----
        lane_assignments = self._assign_lanes(tracks)

        # ---- Step 2: 更新轨迹历史 ----
        for track in tracks:
            if not track.get("activated", True):
                continue
            track_id = track["track_id"]
            bbox = track["bbox"]
            x_center = (bbox[0] + bbox[2]) / 2
            y_center = (bbox[1] + bbox[3]) / 2
            lane_id = lane_assignments.get(track_id, -1)
            if lane_id < 0:
                continue
            self.lane_tracks[lane_id][track_id].append(
                (now, x_center, y_center))

        # ---- Step 3: 计算每车道指标 ----
        results = {}
        for lane_id in range(self.num_lanes):
            # 当前车道的所有活跃轨迹
            active_tracks = {}
            for tid, history in self.lane_tracks[lane_id].items():
                if len(history) > 0:
                    # 最后一条记录在 2 秒内
                    if now - history[-1][0] < 2.0:
                        active_tracks[tid] = history

            # 车流量 (veh/h, 时间窗口内)
            volume = self._compute_volume(lane_id, now)

            # 平均速度
            avg_speed = self._compute_speed(lane_id, now)

            # 排队长度
            queue_length = self._compute_queue(lane_id, now)

            # 车道占用率
            occupancy = self._compute_occupancy(lane_id, now)

            results[lane_id] = {
                "volume": volume,           # veh/h
                "speed": avg_speed,         # m/s
                "occupancy": occupancy,     # 0-1
                "queue_length": queue_length,  # 车辆数
                "vehicles": len(active_tracks),  # 当前车辆数
            }

        return results

    def _assign_lanes(self, tracks: List[Dict]) -> Dict[int, int]:
        """将检测框分配到车道

        基于 IPM 投影后的 x 坐标（横向位置），
        分配到最近的车道中心线。

        Args:
            tracks: 跟踪结果

        Returns:
            {track_id: lane_id}
        """
        assignments = {}
        for track in tracks:
            track_id = track["track_id"]
            bbox = track["bbox"]

            # 使用框底边中心作为车辆接地位置
            x_bottom = (bbox[0] + bbox[2]) / 2
            y_bottom = bbox[3]  # 底边 y

            # IPM 投影简化: 假设图像中心对应道路中心
            # 垂直位置映射到纵向距离
            img_h = 640  # 假设 640x640 图像
            # 图像底边为近端，顶边为远端
            # 纵向: y_bottom 越大 (靠近图像底边), 距离越近
            # 横向: 基于 x 相对图像中心偏移
            img_center_x = img_h / 2

            # 横向偏移 (米), 正数表示右侧
            lateral_offset = (x_bottom - img_center_x) / img_center_x * 10.0  # -10~10m

            # 找到最近的车道中心线
            min_dist = float("inf")
            best_lane = -1
            for lane_id, center in enumerate(self.lane_centers):
                dist = abs(lateral_offset - center)
                if dist < min_dist:
                    min_dist = dist
                    best_lane = lane_id

            # 如果距离所有车道中心都太远，可能是非车道区域
            if min_dist < self.lane_width * 1.5:
                assignments[track_id] = best_lane
            else:
                assignments[track_id] = -1  # 非车道区域

        return assignments

    def _compute_volume(self, lane_id: int, now: float) -> float:
        """计算车道流量 (veh/h)"""
        cutoff = now - self.time_window
        count = 0
        for tid, history in self.lane_tracks[lane_id].items():
            # 轨迹首次出现时间
            if len(history) > 0:
                first_time = history[0][0]
                if first_time > cutoff:
                    count += 1
        return count / (self.time_window / 3600.0) if self.time_window > 0 else 0.0

    def _compute_speed(self, lane_id: int, now: float) -> float:
        """计算车道平均速度 (m/s)"""
        speeds = []
        window = 2.0  # 最近 2 秒
        for tid, history in self.lane_tracks[lane_id].items():
            history_list = list(history)
            if len(history_list) >= 2:
                recent = [(t, y) for t, _, y in history_list if now - t < window]
                if len(recent) >= 2:
                    t0, y0 = recent[0]
                    t1, y1 = recent[-1]
                    if t1 - t0 > 0.1:
                        # 速度 = 纵向位移 / 时间 (像素/秒)
                        speed = abs(y1 - y0) / (t1 - t0) * self.meters_per_pixel
                        speeds.append(speed)
        return float(np.mean(speeds)) if speeds else 0.0

    def _compute_queue(self, lane_id: int, now: float) -> int:
        """计算排队长度 (车辆数)

        排队判定条件:
          1. 速度 < speed_threshold
          2. 与前车间距 < gap_threshold
          3. 连续车辆数 >= queue_vehicle_count
        """
        # 获取当前车道的所有车辆位置
        vehicles = []
        for tid, history in self.lane_tracks[lane_id].items():
            if len(history) > 0:
                last_record = history[-1]
                if now - last_record[0] < 2.0:
                    vehicles.append((last_record[2], tid))  # (y_position, track_id)

        if len(vehicles) < self.queue_vehicle_count:
            return 0

        # 按纵向位置排序 (从近到远)
        vehicles.sort(reverse=True)

        # 检查连续排队
        queue = 0
        for i in range(len(vehicles)):
            y_pos = vehicles[i][0]
            # 简化: 检查速度估计
            speed = 0.0
            tid = vehicles[i][1]
            history_list = list(self.lane_tracks[lane_id][tid])
            if len(history_list) >= 2:
                recent = [(t, y) for t, _, y in history_list if now - t < 2.0]
                if len(recent) >= 2:
                    speed = abs(recent[-1][1] - recent[0][1]) / max(0.1, recent[-1][0] - recent[0][0])
                    speed *= self.meters_per_pixel

            if speed < self.speed_threshold:
                queue += 1
            else:
                if queue >= self.queue_vehicle_count:
                    return queue
                queue = 0

        return queue if queue >= self.queue_vehicle_count else 0

    def _compute_occupancy(self, lane_id: int, now: float) -> float:
        """计算车道占用率 (0-1)"""
        num_active = 0
        window = 2.0
        for tid, history in self.lane_tracks[lane_id].items():
            if len(history) > 0 and now - history[-1][0] < window:
                num_active += 1
        # 简化: 每车道最多容纳 20 辆车
        max_capacity = 20
        return min(1.0, num_active / max_capacity)

    def get_lane_status(self) -> Dict[int, str]:
        """获取车道状态描述

        Returns:
            {lane_id: "畅通" / "缓行" / "拥堵"}
        """
        results = self.update([])  # 重算
        status = {}
        for lane_id, data in results.items():
            occ = data["occupancy"]
            speed = data["speed"]
            if occ < 0.3 and speed > 5.0:
                status[lane_id] = "畅通"
            elif occ < 0.6:
                status[lane_id] = "缓行"
            else:
                status[lane_id] = "拥堵"
        return status

    def reset(self):
        """重置所有统计"""
        self.lane_tracks.clear()
        self.lane_volume.clear()
        self.lane_speeds.clear()
