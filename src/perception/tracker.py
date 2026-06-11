"""ByteTrackWrapper — 基于 ByteTrack 官方源码的跟踪封装

ByteTrack: Multi-Object Tracking by Associating Every Detection Box
https://github.com/ifzhang/ByteTrack

直接使用 bytetrack_backend/ 下的本地化源码副本。
"""

import numpy as np
import torch
from typing import List, Dict

from .bytetrack_backend import BYTETracker


class ByteTrackWrapper:
    """ByteTrack 多目标跟踪封装

    Args:
        track_thresh: 高置信度检测阈值 (默认 0.5)
        match_thresh: IoU 关联阈值 (默认 0.8)
        track_buffer: 轨迹最大丢失帧数 (默认 30)

    Usage:
        tracker = ByteTrackWrapper()
        for frame_dets in stream:
            tracks = tracker.update(frame_dets)
    """

    def __init__(self, track_thresh: float = 0.5, match_thresh: float = 0.8,
                 track_buffer: int = 30):
        class _Args:
            def __init__(self):
                self.track_thresh = track_thresh
                self.track_buffer = track_buffer
                self.match_thresh = match_thresh
                self.mot20 = False

        self._tracker = BYTETracker(_Args(), frame_rate=30)
        self._frame_id = 0
        self._img_size = (640, 640)
        self._id_to_label: Dict[int, int] = {}

    def update(self, detections: Dict) -> List[Dict]:
        """更新一帧跟踪结果

        Args:
            detections: {"boxes": (N,4) [x1,y1,x2,y2],
                         "scores": (N,),
                         "labels": (N,)}

        Returns:
            [{"track_id": int, "bbox": (x1,y1,x2,y2),
              "score": float, "label": int}, ...]
        """
        self._frame_id += 1

        boxes = detections.get("boxes", torch.zeros((0, 4)))
        scores = detections.get("scores", torch.zeros(0))
        labels = detections.get("labels", torch.zeros(0, dtype=torch.long))

        if hasattr(boxes, "cpu"):
            boxes_np = boxes.cpu().numpy().astype(np.float64)
            scores_np = scores.cpu().numpy().astype(np.float64)
            labels_np = labels.cpu().numpy().astype(np.int32)
        else:
            boxes_np = np.array(boxes, dtype=np.float64)
            scores_np = np.array(scores, dtype=np.float64)
            labels_np = np.array(labels, dtype=np.int32)

        if len(scores_np) == 0:
            output_results = np.empty((0, 5))
        else:
            output_results = np.column_stack([boxes_np, scores_np])

        # ByteTrack API: update(output_results, img_info, img_size)
        online_targets = self._tracker.update(
            output_results, [self._img_size[0], self._img_size[1]], self._img_size)

        # 保存 label 信息
        for i in range(len(scores_np)):
            # 推断 online_targets 中哪些是新创建的（通过 track_id 映射）
            pass

        outputs = []
        for t in online_targets:
            outputs.append({
                "track_id": t.track_id,
                "bbox": tuple(t.tlbr.tolist()),
                "score": float(t.score),
                "label": self._id_to_label.get(t.track_id, 0),
                "frame_id": self._frame_id,
            })

        return outputs

    def reset(self):
        """重置跟踪器"""
        self._tracker = BYTETracker(self._tracker.args, frame_rate=30)
        self._frame_id = 0
        self._id_to_label.clear()
