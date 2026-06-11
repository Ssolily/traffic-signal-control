"""VMSContentGenerator — 诱导屏内容生成器

Variable Message Sign (VMS) / 交通诱导屏内容生成。
基于实时交通状态 + 预测结果 + 事件检测，自动生成诱导屏显示内容。

生成规则:
  - 饱和度 > 0.8 → 拥堵预警
  - 事故检测 → 事故提醒 + 绕行建议
  - 行程时间异常 → 路径建议
  - 正常状态 → 常规路况信息

输入: 实时交通状态 + 预测结果 + 异常事件
输出: 诱导屏显示内容 (拥堵预警/行程时间/路径建议)
"""

from typing import Dict, List, Optional, Tuple
from datetime import datetime
from enum import Enum


class VMSDisplayType(Enum):
    """诱导屏显示类型"""
    NORMAL = "normal"               # 常规路况
    CONGESTION_WARNING = "warning"  # 拥堵预警
    INCIDENT_ALERT = "incident"     # 事故提醒
    ROUTE_SUGGESTION = "route"      # 路径建议
    TRAVEL_TIME = "travel_time"     # 行程时间


class VMSContentGenerator:
    """诱导屏内容生成器

    Args:
        congestion_threshold: 拥堵判定阈值 (饱和度), 默认 0.8
        heavy_congestion_threshold: 严重拥堵阈值, 默认 0.95
        display_refresh_interval: 刷新间隔 (秒), 默认 30
    """

    # 诱导屏典型内容模板
    DISPLAY_TEMPLATES = {
        VMSDisplayType.NORMAL: {
            "zh": "前方路况：畅通 | 行程时间: {travel_time}",
            "en": "Ahead: Clear | Travel time: {travel_time}",
        },
        VMSDisplayType.CONGESTION_WARNING: {
            "zh": "⚠ 前方{road}拥堵 {level} | 预计延误 {delay}分钟 | 建议绕行{bypass}",
            "en": "Congestion ahead {level} | Delay {delay}min | Use {bypass}",
        },
        VMSDisplayType.INCIDENT_ALERT: {
            "zh": "🚧 {road}发生{event_type} | {lane_count}车道封闭 | 请提前绕行",
            "en": "{event_type} on {road} | {lane_count} lanes closed | Detour",
        },
        VMSDisplayType.ROUTE_SUGGESTION: {
            "zh": "→ {from_area} 至 {to_area} | 推荐路线: {route_name} | 预计节省 {saving}分钟",
            "en": "{from_area} to {to_area} | Suggested: {route_name} | Save {saving}min",
        },
        VMSDisplayType.TRAVEL_TIME: {
            "zh": "→ {destination} | 当前 {time}分钟 | 较平时 {status} {diff}分钟",
            "en": "To {destination} | Now {time}min | {status} {diff}min vs normal",
        },
    }

    def __init__(self, congestion_threshold: float = 0.8,
                 heavy_congestion_threshold: float = 0.95,
                 display_refresh_interval: float = 30.0):
        self.congestion_threshold = congestion_threshold
        self.heavy_congestion_threshold = heavy_congestion_threshold
        self.display_refresh_interval = display_refresh_interval
        self._last_display: Dict[str, Dict] = {}
        self._last_update: Dict[str, float] = {}

    def generate(self, road_id: str, traffic_state: Dict,
                 prediction: Optional[Dict] = None,
                 events: Optional[List[Dict]] = None,
                 language: str = "zh") -> Dict:
        """生成诱导屏显示内容

        Args:
            road_id: 路段 ID
            traffic_state: {
                "occupancy": float,      # 车道占用率 0-1
                "speed": float,          # 平均速度 km/h
                "volume": float,         # 车流量 veh/h
                "travel_time": float,    # 当前行程时间 min
            }
            prediction: 预测结果 (来自 Step 4 预测模块)
            events: 异常事件列表 (来自 Step 1 EventDetector)
            language: 显示语言 ("zh" / "en")

        Returns:
            {
                "display_type": str,
                "priority": int,          # 显示优先级 1-5
                "content": str,          # 显示文本
                "duration": float,       # 建议显示时长 (s)
                "effective_time": str,   # 生效时间
            }
        """
        now = datetime.now()
        occ = traffic_state.get("occupancy", 0.0)
        speed = traffic_state.get("speed", 0.0)
        travel_time = traffic_state.get("travel_time", 0.0)

        # ---- Step 1: 判断显示优先级 ----
        # 1=最高 (事故), 5=最低 (常规)
        display_type = VMSDisplayType.NORMAL
        priority = 5
        template_data = {
            "travel_time": f"{travel_time:.0f}",
        }

        # 检查异常事件 (最高优先级)
        if events:
            for event in events:
                etype = event.get("event_type", "")
                if etype == "accident":
                    display_type = VMSDisplayType.INCIDENT_ALERT
                    priority = 1
                    template_data.update({
                        "road": road_id,
                        "event_type": "交通事故",
                        "lane_count": event.get("details", {}).get("stopped_count", 2),
                    })
                    break
                elif etype == "emergency_vehicle":
                    display_type = VMSDisplayType.INCIDENT_ALERT
                    priority = 1
                    template_data.update({
                        "road": road_id,
                        "event_type": "特种车辆通行",
                        "lane_count": "请避让",
                    })
                    break

        # 检查拥堵 (次高优先级)
        if priority > 1:
            if occ >= self.heavy_congestion_threshold:
                display_type = VMSDisplayType.CONGESTION_WARNING
                priority = 2
                template_data.update({
                    "road": road_id,
                    "level": "严重拥堵",
                    "delay": f"{travel_time * 1.5:.0f}",
                    "bypass": self._get_default_bypass(road_id),
                })
            elif occ >= self.congestion_threshold:
                display_type = VMSDisplayType.CONGESTION_WARNING
                priority = 3
                template_data.update({
                    "road": road_id,
                    "level": "拥堵",
                    "delay": f"{travel_time * 0.8:.0f}",
                    "bypass": self._get_default_bypass(road_id),
                })

        # 检查预测异常
        if priority > 3 and prediction:
            pred_trend = prediction.get("trend", 0)
            if pred_trend > 0.2:
                display_type = VMSDisplayType.CONGESTION_WARNING
                priority = 3
                template_data.update({
                    "road": road_id,
                    "level": "即将拥堵",
                    "delay": "15",
                    "bypass": self._get_default_bypass(road_id),
                })

        # 常规显示
        if priority >= 4:
            display_type = VMSDisplayType.TRAVEL_TIME
            priority = 4
            normal_time = traffic_state.get("normal_travel_time", travel_time)
            diff = travel_time - normal_time
            if abs(diff) < 2:
                status = "持平"
            elif diff > 0:
                status = "多"
            else:
                status = "少"
            template_data.update({
                "destination": road_id,
                "time": f"{travel_time:.0f}",
                "status": status,
                "diff": f"{abs(diff):.0f}",
            })

        # ---- Step 2: 生成内容 ----
        template = self.DISPLAY_TEMPLATES[display_type].get(
            language, self.DISPLAY_TEMPLATES[display_type]["zh"])
        try:
            content = template.format(**template_data)
        except KeyError:
            content = template

        # ---- Step 3: 决定刷新 ----
        duration = self.display_refresh_interval
        if display_type in (VMSDisplayType.INCIDENT_ALERT,):
            duration = 60.0  # 事故信息显示更久

        result = {
            "display_type": display_type.value,
            "priority": priority,
            "content": content,
            "duration": duration,
            "effective_time": now.strftime("%H:%M:%S"),
        }

        self._last_display[road_id] = result
        self._last_update[road_id] = now.timestamp()
        return result

    def _get_default_bypass(self, road_id: str) -> str:
        """获取默认绕行路线"""
        bypass_routes = {
            "南北快速路": "周边地面道路",
            "东西高架": "地面辅路",
            "绕城高速": "城区主干道",
        }
        return bypass_routes.get(road_id, "周边道路")

    def generate_multi_road(self, roads_status: Dict[str, Dict],
                            events: Optional[List[Dict]] = None) -> Dict[str, Dict]:
        """为多个路段生成诱导屏内容

        Args:
            roads_status: {road_id: traffic_state}
            events: 事件列表

        Returns:
            {road_id: display_content}
        """
        results = {}
        for road_id, state in roads_status.items():
            results[road_id] = self.generate(road_id, state, events=events)
        return results

    def need_refresh(self, road_id: str) -> bool:
        """检查是否需要刷新该路段的显示"""
        last = self._last_update.get(road_id, 0)
        return (datetime.now().timestamp() - last) >= self.display_refresh_interval
