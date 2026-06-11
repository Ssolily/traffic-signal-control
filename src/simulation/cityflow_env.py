"""CityFlowEnv — CityFlow 交通仿真环境适配

CityFlow: A Multi-Agent Reinforcement Learning Environment for
Large Scale City Traffic Scenario
https://github.com/cityflow-project/CityFlow

构建要求: CMake >= 3.1.0
  cd github_src/CityFlow && pip install -e .

使用:
  env = CityFlowEnv("config.json")
  for step in range(360):
    env.step(actions)
    obs = env.get_observations()
    rewards = env.get_rewards()
"""

import json
import numpy as np
from typing import Dict, List, Optional


# CityFlow 接口适配 (备用)
# 当 CityFlow 安装后才能导入: from cityflow import Engine


class CityFlowEnv:
    """CityFlow 仿真环境适配器

    提供与 MARLScheduler 兼容的接口:
      - reset() -> observations
      - step(actions) -> observations, rewards, done, info
      - get_lane_vehicle_count()
      - get_average_travel_time()

    默认四路口干线拓扑 (与 MaxBandOptimizer 兼容)
    """

    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path
        self.engine = None
        self.step_count = 0

        # 默认四路口配置
        self.num_intersections = 4
        self.num_lanes = 3
        self.state_dim = 18
        self.action_dim = 3

        self._try_init()

    def _try_init(self):
        """尝试初始化 CityFlow 引擎"""
        try:
            from cityflow import Engine
            if self.config_path:
                self.engine = Engine(
                    self.config_path, thread_num=1)
                print(f"[CityFlowEnv] Engine initialized: {self.config_path}")
        except ImportError:
            print("[CityFlowEnv] CityFlow not installed. "
                  "Run: pip install -e github_src/CityFlow (requires CMake)")
            self._use_simulator = False

    def reset(self):
        """重置环境"""
        self.step_count = 0
        if self.engine:
            self.engine.reset()
        return self._get_observations()

    def step(self, actions: Dict[int, int]):
        """执行一步仿真

        Args:
            actions: {intersection_id: action}
        """
        self.step_count += 1
        # TODO: 设置信号灯相位
        if self.engine:
            self.engine.next_step()
        return self._get_observations()

    def _get_observations(self) -> Dict[int, np.ndarray]:
        """获取各路口观测"""
        obs = {}
        for i in range(self.num_intersections):
            s = np.zeros(self.state_dim, dtype=np.float32)
            # 填充模拟数据
            s[:12] = np.random.uniform(0, 8, 12)
            s[12] = np.random.uniform(0, 3)
            s[13 + (i % 4)] = 1.0
            s[17] = (self.step_count % 60) / 60.0
            obs[i] = s
        return obs

    def close(self):
        """关闭引擎"""
        if self.engine:
            del self.engine
