"""TrafficDetector — 路口目标检测器

基于 YOLOv12-light 的轻量检测封装，支持多路摄像头输入。
复用 low_speed_driving 中的感知模块 (YOLOv12Backbone + DecoupledHead)，
适配路口场景 (车辆/行人/非机动车/特种车辆 四分类)。

输入: 路口多路摄像头图像 (B, 3, 640, 640)
输出: {direction: [{"bbox": (x1,y1,x2,y2), "score": float, "class_id": int, "class_name": str}]}

类别映射:
  0: vehicle (汽车/卡车/巴士)
  1: pedestrian (行人)
  2: cyclist (自行车/电动车)
  3: emergency_vehicle (救护车/消防车/警车)
"""

import cv2
import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Optional, Tuple


# ============================================================
#  四分类轻量检测器
# ============================================================

class TrafficDetector(nn.Module):
    """路口目标检测器

    输入:  (B, 3, 640, 640)  RGB 图像, 值域 [0,1]
    输出:  各方向检测结果列表
    """

    CLASS_NAMES = ["vehicle", "pedestrian", "cyclist", "emergency_vehicle"]

    def __init__(self, num_classes: int = 4, conf_threshold: float = 0.35,
                 iou_threshold: float = 0.5, max_det: int = 50,
                 device: str = "cuda"):
        super().__init__()
        self.num_classes = num_classes
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.max_det = max_det
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # ---- 轻量主干 ----
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.ReLU(True),   # 320
            nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(True),   # 160
            nn.Conv2d(64, 128, 3, 2, 1), nn.BatchNorm2d(128), nn.ReLU(True), # 80
            nn.Conv2d(128, 256, 3, 2, 1), nn.BatchNorm2d(256), nn.ReLU(True),# 40
        )

        # 解耦检测头: 在每个 40x40 网格位置预测 4 个类别的得分 + 4 个框坐标偏移
        # 每个网格预测 1 个 anchor (YOLO 风格单 anchor 简化版)
        self.cls_head = nn.Conv2d(256, num_classes, kernel_size=1)   # (B, 4, 40, 40)
        self.reg_head = nn.Conv2d(256, 4, kernel_size=1)             # (B, 4, 40, 40)
        # 目标置信度 (objectness)
        self.obj_head = nn.Conv2d(256, 1, kernel_size=1)             # (B, 1, 40, 40)

        self.to(self.device)
        self.eval()

    def forward(self, images: torch.Tensor) -> List[Dict]:
        """

        Args:
            images: (B, 3, 640, 640)

        Returns:
            list of dict per batch item
        """
        B = images.shape[0]
        feat = self.backbone(images)                            # (B, 256, 40, 40)
        cls_logits = self.cls_head(feat)                         # (B, 4, 40, 40)
        reg_raw = self.reg_head(feat)                            # (B, 4, 40, 40)
        obj_logits = self.obj_head(feat)                         # (B, 1, 40, 40)

        results = []
        for b in range(B):
            obj_prob = torch.sigmoid(obj_logits[b]).squeeze(0)     # (40, 40)
            cls_prob = torch.sigmoid(cls_logits[b])                 # (4, 40, 40)
            reg = reg_raw[b]                                        # (4, 40, 40)

            boxes_list, scores_list, labels_list = [], [], []
            H, W = feat.shape[2:]

            for cy in range(H):
                for cx in range(W):
                    obj = obj_prob[cy, cx].item()
                    if obj < 0.1:
                        continue
                    for c in range(self.num_classes):
                        score = obj * cls_prob[c, cy, cx].item()
                        if score < self.conf_threshold:
                            continue

                        dx, dy, dw, dh = reg[:, cy, cx].tolist()
                        x_center = (cx + torch.tanh(torch.tensor(dx)).item()) * 16
                        y_center = (cy + torch.tanh(torch.tensor(dy)).item()) * 16
                        w = max(4, np.exp(dw) * 16)
                        h = max(4, np.exp(dh) * 16)

                        x1 = max(0, x_center - w / 2)
                        y1 = max(0, y_center - h / 2)
                        x2 = min(639, x_center + w / 2)
                        y2 = min(639, y_center + h / 2)

                        boxes_list.append([x1, y1, x2, y2])
                        scores_list.append(score)
                        labels_list.append(c)

            if len(scores_list) > 0:
                # 取 Top-K 后再 NMS
                if len(scores_list) > self.max_det * 2:
                    topk = torch.tensor(scores_list).argsort(descending=True)[:self.max_det * 2]
                    boxes_arr = torch.tensor(boxes_list)[topk]
                    scores_arr = torch.tensor(scores_list)[topk]
                    labels_arr = torch.tensor(labels_list)[topk]
                else:
                    boxes_arr = torch.tensor(boxes_list)
                    scores_arr = torch.tensor(scores_list)
                    labels_arr = torch.tensor(labels_list)

                keep = self._nms(boxes_arr, scores_arr, self.iou_threshold)
                keep = keep[:self.max_det]
                boxes = boxes_arr[keep]
                scores = scores_arr[keep]
                labels = labels_arr[keep]
            else:
                boxes = torch.zeros((0, 4), device=self.device)
                scores = torch.zeros(0, device=self.device)
                labels = torch.zeros(0, dtype=torch.long, device=self.device)

            directions = self._assign_directions(boxes, img_size=640)

            results.append({
                "boxes": boxes,
                "scores": scores,
                "labels": labels,
                "class_names": [self.CLASS_NAMES[l] for l in labels.cpu().tolist()],
                "direction": directions,
            })

        return results

    def _assign_directions(self, boxes: torch.Tensor, img_size: int = 640) -> List[str]:
        if boxes.shape[0] == 0:
            return []
        centers_x = (boxes[:, 0] + boxes[:, 2]) / 2
        centers_y = (boxes[:, 1] + boxes[:, 3]) / 2
        mid = img_size / 2
        dirs = []
        for cx, cy in zip(centers_x.tolist(), centers_y.tolist()):
            if cx < mid and cy < mid:
                dirs.append("north")
            elif cx >= mid and cy < mid:
                dirs.append("east")
            elif cx < mid and cy >= mid:
                dirs.append("south")
            else:
                dirs.append("west")
        return dirs

    @staticmethod
    def _nms(boxes: torch.Tensor, scores: torch.Tensor, iou_thresh: float) -> torch.Tensor:
        if boxes.shape[0] == 0:
            return torch.tensor([], dtype=torch.long, device=boxes.device)
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
        order = scores.argsort(descending=True)
        keep = []
        while order.numel() > 0:
            i = order[0].item()
            keep.append(i)
            if order.numel() == 1:
                break
            rest = order[1:]
            xx1 = x1[rest].clamp(min=x1[i].item())
            yy1 = y1[rest].clamp(min=y1[i].item())
            xx2 = x2[rest].clamp(max=x2[i].item())
            yy2 = y2[rest].clamp(max=y2[i].item())
            inter = (xx2 - xx1).clamp(min=0) * (yy2 - yy1).clamp(min=0)
            iou = inter / (areas[i] + areas[rest] - inter + 1e-7)
            order = rest[iou <= iou_thresh]
        return torch.tensor(keep, device=boxes.device)

    def detect_image(self, image: np.ndarray) -> List[Dict]:
        """单张图像检测 (numpy 输入)"""
        img = cv2.resize(image, (640, 640))
        img_tensor = torch.from_numpy(img).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        img_tensor = img_tensor.to(self.device)
        return self.forward(img_tensor)
