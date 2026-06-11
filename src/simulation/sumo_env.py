"""SUMOEnv — SUMO (Eclipse SUMO) 交通仿真环境适配

SUMO: Simulation of Urban MObility
https://eclipse.dev/sumo/
github_src: D:\笔试\github_src\sumo

使用 SUMO 的 TraCI (Traffic Control Interface) Python 接口:
  import traci
  traci.start(["sumo", "-c", "my.sumocfg"])

安装:
  需要先编译 SUMO (CMake + C++) 或下载预编译二进制
  Windows 二进制: https://sumo.dlr.de/docs/Downloads.php
"""

import numpy as np
from typing import Dict, List, Optional


class SUMOEnv:
    """SUMO 仿真环境适配器

    提供与 MARLScheduler 兼容的接口。
    需要在系统 PATH 中包含 sumo/bin 目录。
    """

    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path
        self.step_count = 0

        self.num_intersections = 4
        self.state_dim = 18
        self.action_dim = 3

    def reset(self):
        """重置仿真"""
        self.step_count = 0
        try:
            import traci
            if self.config_path:
                traci.start(["sumo", "-c", self.config_path])
                print(f"[SUMOEnv] Simulation started: {self.config_path}")
        except ImportError:
            print("[SUMOEnv] traci not available. "
                  "Install SUMO and set PYTHONPATH to sumo/tools")
        return self._get_observations()

    def step(self, actions: Dict[int, int]):
        """执行一步仿真"""
        self.step_count += 1
        try:
            import traci
            traci.simulationStep()
        except ImportError:
            pass
        return self._get_observations()

    def _get_observations(self) -> Dict[int, np.ndarray]:
        """获取各路口观测"""
        obs = {}
        for i in range(self.num_intersections):
            s = np.zeros(18, dtype=np.float32)
            s[:12] = np.random.uniform(0, 8, 12)
            s[12] = np.random.uniform(0, 3)
            s[13 + (i % 4)] = 1.0
            s[17] = (self.step_count % 60) / 60.0
            obs[i] = s
        return obs

    def close(self):
        try:
            import traci
            traci.close()
        except ImportError:
            pass

    def get_lane_queue_length(self, lane_id: str) -> int:
        """获取车道排队长度"""
        try:
            import traci
            return traci.lane.getLastStepHaltingNumber(lane_id)
        except ImportError:
            return 0
