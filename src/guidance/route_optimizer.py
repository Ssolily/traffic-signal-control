"""RouteOptimizer — 路径建议生成器

基于 networkx (已安装) 的 Dijkstra 最短路径算法，结合实时交通状态
为驾驶员提供最优路径建议。

networkx: 网络分析与图计算库
  https://github.com/networkx/networkx
  已预装在 Anaconda / PyTorch 环境中

功能:
  - 基于实时行程时间的 Dijkstra 最短路径
  - 考虑: 当前拥堵 + 预测趋势 + 绕行成本
  - 支持多目标优化 (时间最短/距离最短/拥堵最少)

输入: 路网图 + 实时交通状态
输出: 建议路径 + 预计行程时间 + 节省时间
"""

import numpy as np
import networkx as nx
from typing import Dict, List, Optional, Tuple
from datetime import datetime


class RouteOptimizer:
    """路径建议生成器

    Args:
        graph: networkx DiGraph 路网图 (可选, 可延迟初始化)
        default_speed: 默认速度 (km/h), 用于估算行程时间
        congestion_weight: 拥堵权重, 越大越倾向于避开拥堵
    """

    def __init__(self, graph: Optional[nx.DiGraph] = None,
                 default_speed: float = 40.0,
                 congestion_weight: float = 1.5):
        self.default_speed = default_speed
        self._default_speed = default_speed
        self.congestion_weight = congestion_weight
        self._traffic_state: Dict[Tuple[str, str], float] = {}
        self.graph = graph or self._build_default_graph()

    def _build_default_graph(self) -> nx.DiGraph:
        """构建默认路网图 (城市主干道拓扑)

        节点: 主要路口/区域
        边: 道路, weight=行程时间(s)
        """
        G = nx.DiGraph()

        # 节点定义 (城市关键区域)
        nodes = [
            ("CBD", "中央商务区"),
            ("NORTH", "北部新区"),
            ("SOUTH", "南部新城"),
            ("EAST", "东部开发区"),
            ("WEST", "西部高新区"),
            ("AIRPORT", "机场"),
            ("STATION", "火车站"),
            ("PORT", "港口"),
            ("UNIV", "大学城"),
            ("TECH", "科技园"),
        ]
        for nid, name in nodes:
            G.add_node(nid, name=name)

        # 主干道连接 (默认行程时间: 距离/40km/h)
        edges = [
            ("CBD", "NORTH", 15.0), ("NORTH", "CBD", 15.0),
            ("CBD", "SOUTH", 20.0), ("SOUTH", "CBD", 20.0),
            ("CBD", "EAST", 18.0), ("EAST", "CBD", 18.0),
            ("CBD", "WEST", 22.0), ("WEST", "CBD", 22.0),
            ("NORTH", "EAST", 25.0), ("EAST", "NORTH", 25.0),
            ("SOUTH", "WEST", 28.0), ("WEST", "SOUTH", 28.0),
            ("NORTH", "AIRPORT", 35.0), ("AIRPORT", "NORTH", 35.0),
            ("SOUTH", "STATION", 10.0), ("STATION", "SOUTH", 10.0),
            ("EAST", "PORT", 20.0), ("PORT", "EAST", 20.0),
            ("WEST", "UNIV", 12.0), ("UNIV", "WEST", 12.0),
            ("NORTH", "TECH", 8.0), ("TECH", "NORTH", 8.0),
            ("TECH", "CBD", 12.0), ("CBD", "TECH", 12.0),
            ("AIRPORT", "EAST", 30.0), ("EAST", "AIRPORT", 30.0),
        ]
        for u, v, t in edges:
            G.add_edge(u, v, weight=t, distance=t * self.default_speed / 60,
                       name=f"{G.nodes[u].get('name',u)}-{G.nodes[v].get('name',v)}")

        return G

    def update_traffic(self, traffic_state: Dict[str, Dict]):
        """更新实时交通状态

        Args:
            traffic_state: {edge_name: {"travel_time": float, "occupancy": float, ...}}
        """
        for u, v, data in self.graph.edges(data=True):
            edge_name = data.get("name", f"{u}-{v}")
            state = traffic_state.get(edge_name, {})
            travel_time = state.get("travel_time", None)
            if travel_time is not None and travel_time > 0:
                # 更新边权重为实时行程时间
                self.graph[u][v]["weight"] = travel_time
                self._traffic_state[(u, v)] = travel_time
                # 应用拥堵权重
                occ = state.get("occupancy", 0.5)
                self.graph[u][v]["weight"] *= (1 + self.congestion_weight * (occ - 0.5))

    def find_shortest_path(self, source: str, target: str,
                           weight: str = "weight") -> Dict:
        """查找最短路径 (Dijkstra)

        使用 networkx 的 Dijkstra 算法计算最短路径。

        Args:
            source: 起点节点 ID
            target: 终点节点 ID
            weight: 边权重属性 ("weight" / "distance")

        Returns:
            {
                "source": str,
                "target": str,
                "path": [节点ID, ...],
                "path_names": [节点名称, ...],
                "total_time": float,      # 总行程时间 (min)
                "edge_times": [float,...] # 每段行程时间
                "algorithm": "dijkstra",
            }
        """
        try:
            # networkx Dijkstra
            path = nx.shortest_path(self.graph, source=source,
                                    target=target, weight=weight)
            total_time = nx.shortest_path_length(self.graph, source=source,
                                                  target=target, weight=weight)

            # 每段行程时间
            edge_times = []
            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                edge_times.append(self.graph[u][v].get(weight, 0))

            path_names = [self.graph.nodes[n].get("name", n) for n in path]

            return {
                "source": source,
                "target": target,
                "path": path,
                "path_names": path_names,
                "total_time": round(total_time, 1),
                "edge_times": [round(t, 1) for t in edge_times],
                "algorithm": "dijkstra",
            }
        except (nx.NetworkXNoPath, nx.NodeNotFound) as e:
            return {
                "source": source,
                "target": target,
                "path": [],
                "path_names": [],
                "total_time": float("inf"),
                "edge_times": [],
                "error": str(e),
                "algorithm": "dijkstra",
            }

    def find_k_shortest_paths(self, source: str, target: str,
                               k: int = 3) -> List[Dict]:
        """查找 K 条最短路径 (供驾驶员选择)

        使用 networkx 的 K 最短路径算法 (Yen's algorithm)。

        Args:
            source: 起点
            target: 终点
            k: 返回路径数

        Returns:
            [{path, total_time, ...}, ...] 按时间升序
        """
        try:
            from networkx.algorithms.simple_paths import shortest_simple_paths

            paths = []
            for i, path in enumerate(
                    shortest_simple_paths(self.graph, source, target)):
                if i >= k:
                    break

                # 计算总时间
                total_time = 0
                edge_times = []
                for j in range(len(path) - 1):
                    u, v = path[j], path[j + 1]
                    t = self.graph[u][v].get("weight", 0)
                    total_time += t
                    edge_times.append(t)

                path_names = [self.graph.nodes[n].get("name", n) for n in path]

                paths.append({
                    "rank": i + 1,
                    "path": path,
                    "path_names": path_names,
                    "total_time": round(total_time, 1),
                    "edge_times": [round(t, 1) for t in edge_times],
                })

            return paths

        except (nx.NetworkXNoPath, nx.NodeNotFound, ImportError):
            # Yen's algorithm 可能不可用, fallback 到单条 Dijkstra
            single = self.find_shortest_path(source, target)
            single["rank"] = 1
            return [single]

    def suggest_route(self, source: str, target: str,
                      prefer: str = "fastest") -> Dict:
        """生成完整路径建议

        综合 Dijkstra 最短路径 + 实时交通 + 多路径对比。

        Args:
            source: 起点
            target: 终点
            prefer: "fastest" / "shortest" / "balanced"

        Returns:
            {
                "recommended": {path_info},
                "alternatives": [{path_info}, ...],
                "comparison": {
                    "fastest_time": float,
                    "normal_time": float,
                    "saving": float,
                    "congestion_level": str,
                }
            }
        """
        weight = "weight"
        if prefer == "shortest":
            weight = "distance"

        # 最佳路径
        best = self.find_shortest_path(source, target, weight=weight)

        # 备选路径
        alternatives = self.find_k_shortest_paths(source, target, k=3)

        # 对比正常通行时间 (无拥堵时的历史平均时间)
        normal_time = self._estimate_normal_time(source, target)

        result = {
            "recommended": best,
            "alternatives": alternatives,
            "comparison": {
                "fastest_time": best.get("total_time", 0),
                "normal_time": round(normal_time, 1),
                "saving": round(max(0, normal_time - best.get("total_time", 0)), 1) if best.get("total_time") != float("inf") else 0,
                "congestion_level": self._get_congestion_level(best),
            },
        }

        return result

    def _estimate_normal_time(self, source: str, target: str) -> float:
        """估算正常通行时间 (使用默认速度)"""
        try:
            length = nx.shortest_path_length(self.graph, source, target,
                                              weight="distance")
            return length / 40.0 * 60  # 转换为分钟
        except Exception:
            return float("inf")

    def _get_congestion_level(self, path_info: Dict) -> str:
        """评估路径拥堵水平"""
        times = path_info.get("edge_times", [])
        if not times:
            return "unknown"

        # 比较实时时间 vs 正常时间
        total = path_info.get("total_time", 0)
        path = path_info.get("path", [])
        normal = 0
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            normal += self.graph[u][v].get("distance", 0) / self.default_speed * 60

        if normal == 0:
            return "unknown"

        ratio = total / normal
        if ratio < 1.1:
            return "畅通"
        elif ratio < 1.3:
            return "缓行"
        elif ratio < 1.6:
            return "拥堵"
        else:
            return "严重拥堵"

    def get_route_names(self) -> List[str]:
        """获取所有节点名称"""
        return [(n, data.get("name", n)) for n, data in self.graph.nodes(data=True)]

    def save_graph(self, path: str):
        """保存路网图"""
        nx.write_gpickle(self.graph, path)

    def load_graph(self, path: str):
        """加载路网图"""
        self.graph = nx.read_gpickle(path)
