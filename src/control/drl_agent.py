"""TrafficSignalDQN — 基于 DQN 的交通信号控制强化学习智能体

使用 Stable-Baselines3 (来自 github_src/stable-baselines3) 的 DQN 算法，
结合自定义 Gymnasium 环境实现红绿灯动态控制。

架构:
  状态空间 (12维):
    - 各方向排队长度 (4个方向 × 3车道 = 12维)
    - 行人等待人数 (1维)
    - 当前相位 ID (1维, one-hot 编码为4维)
    - 当前相位已运行时间 (1维)

  动作空间 (3维离散):
    - 0: 保持当前相位
    - 1: 切换到下一相位（含黄灯+全红过渡）
    - 2: 延长当前相位 Δt 秒

  奖励函数:
    R = w1 * throughput - w2 * delay - w3 * ped_wait - w4 * emer_delay
    - throughput: 通行量 (veh, 归一化)
    - delay: 平均延误 (s/veh, 归一化)
    - ped_wait: 行人等待 (归一化)
    - emer_delay: 紧急车辆延误 (归一化)

参考:
  - Wei, H., et al. (2019). CoLight: Learning Network-level Cooperation for Traffic Signal Control.
  - van der Pol, E., & Oliehoek, F. A. (2016). Coordinated Deep Reinforcement Learners for Traffic Light Control.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, List, Optional, Tuple, Union
import importlib.util


# ============================================================
#  自定义 Gymnasium 环境 — 交通信号控制
# ============================================================

class TrafficSignalEnv(gym.Env):
    """交通信号控制 Gymnasium 环境

    用于训练 DRL 智能体，模拟单路口信号控制过程。
    """

    def __init__(self, config: Optional[Dict] = None):
        super().__init__()

        self.config = config or {}

        # ---- 状态空间 ----
        # 4方向 × 3车道 = 12维排队长度
        # + 1 行人等待 + 4 相位one-hot + 1 相位已运行时间
        self.observation_space = spaces.Box(
            low=0, high=50, shape=(18,), dtype=np.float32)

        # ---- 动作空间 ----
        # 0: 保持, 1: 切换相位, 2: 延长
        self.action_space = spaces.Discrete(3)

        # ---- 内部状态 ----
        self.num_directions = 4
        self.num_lanes = 3
        self.current_phase = 0
        self.phase_elapsed = 0
        self.queue_lengths = np.zeros((self.num_directions, self.num_lanes), dtype=np.float32)
        self.pedestrian_waiting = 0

        # 相位定义 (4相位)
        self.phases = [0, 1, 2, 3]
        self.min_green = 15
        self.max_green = 120
        self.yellow_time = 3

        # 奖励权重
        self.w_throughput = 1.0
        self.w_delay = -0.5
        self.w_ped = -0.3
        self.w_emer = -1.0

        # 统计
        self.step_count = 0
        self.total_throughput = 0

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None
              ) -> Tuple[np.ndarray, Dict]:
        """重置环境"""
        super().reset(seed=seed)
        self.current_phase = 0
        self.phase_elapsed = 0
        self.queue_lengths = np.random.randint(0, 5, size=(4, 3)).astype(np.float32)
        self.pedestrian_waiting = np.random.randint(0, 5)
        self.step_count = 0
        self.total_throughput = 0
        return self._get_state(), {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """执行动作

        Args:
            action: 0=保持, 1=切换相位, 2=延长

        Returns:
            state, reward, terminated, truncated, info
        """
        self.step_count += 1
        self.phase_elapsed += 1  # 模拟 1 秒步长

        # ---- 执行动作 ----
        if action == 1:
            # 切换相位：黄灯 + 全红过渡
            self.phase_elapsed = 0
            self.current_phase = (self.current_phase + 1) % len(self.phases)
        elif action == 2:
            # 延长当前相位
            pass  # phase_elapsed 继续增长
        # action == 0: 保持，什么都不做

        # ---- 模拟交通流 ----
        # 到达车辆 (泊松分布模拟)
        arrivals = np.random.poisson(lam=2.0, size=(4, 3)).astype(np.float32)
        self.queue_lengths = np.clip(self.queue_lengths + arrivals, 0, 50)

        # 离开车辆 (当前相位覆盖的方向)
        if action != 1:  # 切换相位时不放行
            if self.current_phase == 0:  # 南北直行
                self.queue_lengths[0] = np.clip(self.queue_lengths[0] - 2, 0, 50)
                self.queue_lengths[2] = np.clip(self.queue_lengths[2] - 2, 0, 50)
            elif self.current_phase == 1:  # 南北左转
                self.queue_lengths[0] = np.clip(self.queue_lengths[0] - 1, 0, 50)
                self.queue_lengths[2] = np.clip(self.queue_lengths[2] - 1, 0, 50)
            elif self.current_phase == 2:  # 东西直行
                self.queue_lengths[1] = np.clip(self.queue_lengths[1] - 2, 0, 50)
                self.queue_lengths[3] = np.clip(self.queue_lengths[3] - 2, 0, 50)
            elif self.current_phase == 3:  # 东西左转
                self.queue_lengths[1] = np.clip(self.queue_lengths[1] - 1, 0, 50)
                self.queue_lengths[3] = np.clip(self.queue_lengths[3] - 1, 0, 50)

        # 行人随机到达
        self.pedestrian_waiting += np.random.poisson(lam=0.5)
        if action != 1 and self.phase_elapsed > 30:
            # 长时间绿灯时行人通过
            self.pedestrian_waiting = max(0, self.pedestrian_waiting - 2)

        # ---- 计算奖励 ----
        total_queue = self.queue_lengths.sum()
        throughput = arrivals.sum()  # 到达车辆数
        delay = total_queue * 0.5  # 模拟延误
        ped_penalty = self.pedestrian_waiting * 0.1

        reward = (self.w_throughput * throughput / 20.0 +
                  self.w_delay * delay / 30.0 +
                  self.w_ped * ped_penalty)

        # ---- 终止条件 ----
        terminated = (total_queue > 80 or self.step_count >= 360)
        truncated = (self.step_count >= 360)

        info = {
            "phase": self.current_phase,
            "phase_elapsed": self.phase_elapsed,
            "total_queue": total_queue,
            "throughput": throughput,
            "pedestrian_waiting": self.pedestrian_waiting,
        }

        return self._get_state(), reward, terminated, truncated, info

    def _get_state(self) -> np.ndarray:
        """构造状态向量"""
        # 排队长度 (12维)
        queue_flat = self.queue_lengths.flatten()
        # 行人等待 (1维)
        ped = np.array([self.pedestrian_waiting], dtype=np.float32)
        # 相位 one-hot (4维)
        phase_onehot = np.zeros(len(self.phases), dtype=np.float32)
        phase_onehot[self.current_phase] = 1.0
        # 相位已运行时间 (1维)
        elapsed = np.array([self.phase_elapsed / 60.0], dtype=np.float32)

        state = np.concatenate([queue_flat, ped, phase_onehot, elapsed])
        return state.astype(np.float32)


# ============================================================
#  TrafficSignalDQN — 使用 Stable-Baselines3 训练好的 DQN
# ============================================================

class TrafficSignalDQN:
    """基于 DQN 的交通信号控制智能体

    使用 Stable-Baselines3 DQN 算法，支持训练和推理。

    训练:
        agent = TrafficSignalDQN(env)
        agent.learn(total_timesteps=10000)

    推理:
        action = agent.act(state)
    """

    def __init__(self, env: Optional[gym.Env] = None,
                 learning_rate: float = 0.0003,
                 buffer_size: int = 50000,
                 batch_size: int = 32,
                 exploration_fraction: float = 0.1,
                 model_path: Optional[str] = None,
                 device: str = "auto"):
        """
        Args:
            env: Gymnasium 环境
            learning_rate: 学习率
            buffer_size: 经验回放池大小
            batch_size: 批大小
            exploration_fraction: 探索比率 (epsilon)
            model_path: 预训练模型路径
            device: "auto", "cpu", "cuda"
        """
        self.env = env or TrafficSignalEnv()
        self.model = None
        self.device = device

        if model_path:
            self.load(model_path)
        else:
            self._build_model(learning_rate, buffer_size, batch_size,
                            exploration_fraction)

    def _build_model(self, lr: float, buffer_size: int,
                     batch_size: int, expl_frac: float):
        """构建 DQN 模型"""
        try:
            from stable_baselines3 import DQN
            from stable_baselines3.common.callbacks import EvalCallback

            policy_kwargs = {
                "net_arch": [64, 64],
            }

            self.model = DQN(
                "MlpPolicy",
                self.env,
                learning_rate=lr,
                buffer_size=buffer_size,
                batch_size=batch_size,
                exploration_fraction=expl_frac,
                exploration_initial_eps=1.0,
                exploration_final_eps=0.05,
                policy_kwargs=policy_kwargs,
                verbose=0,
                device=self.device,
            )
        except ImportError as e:
            raise ImportError(
                "Stable-Baselines3 未安装。请运行: pip install stable-baselines3\n"
                f"详细错误: {e}")

    def learn(self, total_timesteps: int = 10000,
              eval_freq: int = 1000, progress_bar: bool = False):
        """训练 DQN 智能体

        Args:
            total_timesteps: 总训练步数
            eval_freq: 评估频率
            progress_bar: 显示进度条
        """
        if self.model is None:
            raise ValueError("模型未初始化，请先调用 _build_model()")

        from stable_baselines3.common.callbacks import EvalCallback

        eval_callback = EvalCallback(
            self.env,
            best_model_save_path="./logs/dqn_best",
            log_path="./logs/dqn_results",
            eval_freq=eval_freq,
            deterministic=True,
            render=False,
        )

        self.model.learn(
            total_timesteps=total_timesteps,
            callback=eval_callback,
            progress_bar=progress_bar,
        )

    def act(self, state: np.ndarray, deterministic: bool = True) -> int:
        """选择动作

        Args:
            state: 环境状态向量 (18维)
            deterministic: True=贪心, False=epsilon-greedy

        Returns:
            action: 0=保持, 1=切换, 2=延长
        """
        if self.model is None:
            # 无模型时使用规则
            return self._rule_based_action(state)

        action, _ = self.model.predict(state, deterministic=deterministic)
        return int(action)

    def _rule_based_action(self, state: np.ndarray) -> int:
        """无模型时的规则兜底策略

        如果当前相位已运行超过最大绿灯时间，则切换。
        否则保持。
        """
        phase_elapsed = state[-1] * 60.0  # 从归一化恢复
        total_queue = state[:12].sum()

        if phase_elapsed > 90 or total_queue < 3:
            return 1  # 切换相位
        elif phase_elapsed < 15:
            return 0  # 保持
        elif total_queue > 30 and phase_elapsed > 30:
            return 2  # 延长
        else:
            return 0  # 保持

    def save(self, path: str):
        """保存模型"""
        if self.model is not None:
            self.model.save(path)

    def load(self, path: str):
        """加载模型"""
        try:
            from stable_baselines3 import DQN
            self.model = DQN.load(path, device=self.device)
        except Exception as e:
            raise ValueError(f"加载模型失败 {path}: {e}")

    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        """获取所有动作的 Q 值"""
        if self.model is None:
            return np.zeros(3)
        action_dist = self.model.policy.get_distribution(
            self.model.policy.obs_to_tensor(state)[0])
        q_values = action_dist.distribution.logits.detach().cpu().numpy()
        return q_values[0]


