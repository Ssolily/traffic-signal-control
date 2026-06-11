"""MARLScheduler — 多智能体强化学习区域调度器

使用 pymarl (github_src/pymarl) 官方 QMIX 算法实现:
  - QMixer: pymarl 官方混合网络 (hypernet + 单调性约束)
  - RNNAgent: pymarl 官方 GRU 时序 Agent
  - CTDE 架构: 集中训练、分散执行

参考:
  Rashid, T., et al. (2018). QMIX: Monotonic Value Function Factorisation
  for Multi-Agent Reinforcement Learning. ICML.
  https://github.com/oxwhirl/pymarl
"""

import sys, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
from collections import deque
import random

# 将 pymarl 加入路径
PYMARL_SRC = os.path.normpath(os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "..", "..", "github_src", "pymarl", "src"))
if PYMARL_SRC not in sys.path:
    sys.path.insert(0, PYMARL_SRC)

from modules.mixers.qmix import QMixer as PymarlQMixer
from modules.agents.rnn_agent import RNNAgent as PymarlRNNAgent


# ============================================================
#  MixingNetwork — 使用 pymarl 官方 QMixer
# ============================================================

class MixingNetwork(nn.Module):
    """pymarl QMixer 适配封装

    将 pymarl 的 QMixer 接口适配到本项目的调用方式:
      forward(agent_qs, states) -> q_total
    """

    def __init__(self, num_agents: int, state_dim: int,
                 embedding_dim: int = 32):
        super().__init__()

        # 构造 pymarl 需要的 args 对象
        class _Args:
            n_agents = num_agents
            state_shape = [state_dim]
            mixing_embed_dim = embedding_dim
            hypernet_layers = 2
            hypernet_embed = 64

        self.mixer = PymarlQMixer(_Args())

    def forward(self, agent_qs: torch.Tensor,
                states: torch.Tensor) -> torch.Tensor:
        """前向传播

        Args:
            agent_qs: (B, N) 各 Agent 的 Q 值
            states: (B, S) 全局状态

        Returns:
            Q_total: (B,)
        """
        q_total = self.mixer(agent_qs, states)
        return q_total.squeeze(-1)


# ============================================================
#  LocalQNetwork — 使用 pymarl 官方 RNNAgent (GRU)
# ============================================================

class LocalQNetwork(nn.Module):
    """pymarl RNNAgent 适配封装

    使用 GRU 单元处理时序状态:
      input: state(18,) -> fc1 -> GRU -> fc2 -> q_values(3,)
    """

    def __init__(self, state_dim: int = 18, action_dim: int = 3,
                 hidden_dim: int = 64):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim

        class _Args:
            rnn_hidden_dim = hidden_dim
            n_actions = action_dim

        self.agent = PymarlRNNAgent(input_shape=state_dim, args=_Args())
        self._hidden = None

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """前向传播

        Args:
            state: (B, state_dim)

        Returns:
            q_values: (B, action_dim)
        """
        B = state.shape[0]
        if self._hidden is None or self._hidden.shape[0] != B:
            self._hidden = self.agent.init_hidden().expand(B, -1).to(state.device)

        q, self._hidden = self.agent(state, self._hidden)
        return q

    def reset_hidden(self, batch_size: int = 1):
        """重置 GRU 隐藏状态"""
        device = next(self.agent.parameters()).device
        self._hidden = self.agent.init_hidden().expand(batch_size, -1).to(device)


# ============================================================
#  MARL Replay Buffer
# ============================================================

class MARLReplayBuffer:
    """多智能体经验回放池"""

    def __init__(self, capacity: int = 10000):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)

    def push(self, states: Dict, actions: Dict, rewards: Dict,
             next_states: Dict, dones: Dict):
        self.buffer.append({
            "states": states, "actions": actions, "rewards": rewards,
            "next_states": next_states, "dones": dones,
        })

    def sample(self, batch_size: int) -> List[Dict]:
        return random.sample(self.buffer, min(batch_size, len(self.buffer)))

    def __len__(self) -> int:
        return len(self.buffer)


# ============================================================
#  MARLScheduler — 主调度器
# ============================================================

class MARLScheduler:
    """多智能体强化学习区域调度器

    架构 (CTDE):
      - 每个路口: PymarlRNNAgent (GRU 时序 Q 网络)
      - 中央协调: PymarlQMixer (单调性混合网络)
      - 训练: QMIX TD-loss

    通信: Agent 间通过全局状态共享排队长度、相位信息
    目标: 最小化区域路网总延误

    Args:
        num_intersections: 路口数量
        state_dim: 每个路口的本地状态维度
        action_dim: 每个路口的动作维度
        hidden_dim: GRU 隐藏层维度
        lr: 学习率
        gamma: 折扣因子
        tau: 目标网络软更新率
        batch_size: 训练批大小
        buffer_size: 经验回放池大小
        epsilon: 探索率
        device: 计算设备
    """

    def __init__(self, num_intersections: int = 4,
                 state_dim: int = 18, action_dim: int = 3,
                 hidden_dim: int = 64, lr: float = 0.0003,
                 gamma: float = 0.95, tau: float = 0.005,
                 batch_size: int = 32, buffer_size: int = 10000,
                 epsilon: float = 0.1,
                 device: str = "cpu"):
        self.num_intersections = num_intersections
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.epsilon = epsilon
        self.device = torch.device(device)

        # 每个路口一个 pymarl RNNAgent + 目标网络
        self.q_networks = nn.ModuleList([
            LocalQNetwork(state_dim, action_dim, hidden_dim)
            for _ in range(num_intersections)
        ])
        self.target_q_networks = nn.ModuleList([
            LocalQNetwork(state_dim, action_dim, hidden_dim)
            for _ in range(num_intersections)
        ])
        for i in range(num_intersections):
            self.target_q_networks[i].load_state_dict(
                self.q_networks[i].state_dict())

        # pymarl QMixer (中央混合网络)
        global_state_dim = num_intersections * state_dim
        self.mixing_net = MixingNetwork(num_intersections, global_state_dim, hidden_dim)
        self.target_mixing_net = MixingNetwork(num_intersections, global_state_dim, hidden_dim)
        self.target_mixing_net.load_state_dict(self.mixing_net.state_dict())

        # 优化器
        all_params = (
            list(self.q_networks.parameters()) +
            list(self.mixing_net.parameters())
        )
        self.optimizer = torch.optim.Adam(all_params, lr=lr)

        self.replay_buffer = MARLReplayBuffer(buffer_size)
        self.train_step = 0
        self.to_device()

    def to_device(self):
        self.q_networks.to(self.device)
        self.target_q_networks.to(self.device)
        self.mixing_net.to(self.device)
        self.target_mixing_net.to(self.device)

    def act(self, states: Dict[int, np.ndarray],
            deterministic: bool = True) -> Dict[int, int]:
        """各路口选择动作

        Args:
            states: {intersection_id: state_vector(18,)}
            deterministic: True=贪心, False=epsilon-greedy

        Returns:
            {intersection_id: action}
        """
        actions = {}
        for iid, state in states.items():
            if iid >= self.num_intersections:
                continue

            if not deterministic and random.random() < self.epsilon:
                actions[iid] = random.randint(0, self.action_dim - 1)
                continue

            state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
            with torch.no_grad():
                q_values = self.q_networks[iid](state_tensor)
                action = q_values.argmax(dim=1).item()
            actions[iid] = action

        return actions

    def learn(self, batch: List[Dict]) -> float:
        """从一批经验中学习 (QMIX TD-loss)

        使用 pymarl QMixer + RNNAgent 计算损失。
        """
        if len(batch) < 2:
            return 0.0

        # 整理批次
        batch_states, batch_actions, batch_rewards = [], [], []
        batch_next_states, batch_dones = [], []

        for exp in batch:
            gs = np.concatenate([exp["states"][i] for i in range(self.num_intersections)])
            gns = np.concatenate([exp["next_states"][i] for i in range(self.num_intersections)])
            batch_states.append(gs)
            batch_actions.append([exp["actions"].get(i, 0) for i in range(self.num_intersections)])
            batch_rewards.append([exp["rewards"].get(i, 0.0) for i in range(self.num_intersections)])
            batch_next_states.append(gns)
            batch_dones.append(all(exp["dones"].get(i, False) for i in range(self.num_intersections)))

        B = len(batch)

        # 转张量
        states_t = torch.FloatTensor(np.array(batch_states)).to(self.device)
        actions_t = torch.LongTensor(np.array(batch_actions)).to(self.device)
        rewards_t = torch.FloatTensor(np.array(batch_rewards)).to(self.device)
        next_states_t = torch.FloatTensor(np.array(batch_next_states)).to(self.device)
        dones_t = torch.FloatTensor(np.array(batch_dones)).to(self.device)

        # --- 当前 Q 值 (pymarl RNNAgent) ---
        agent_qs = []
        for i in range(self.num_intersections):
            local_states = states_t[:, i * self.state_dim:(i + 1) * self.state_dim]
            self.q_networks[i].reset_hidden(B)
            q = self.q_networks[i](local_states)
            chosen = q.gather(1, actions_t[:, i:i + 1]).squeeze(-1)
            agent_qs.append(chosen)

        agent_qs_t = torch.stack(agent_qs, dim=1)  # (B, N)

        # --- 目标 Q 值 (pymarl QMixer) ---
        with torch.no_grad():
            target_agent_qs = []
            for i in range(self.num_intersections):
                local_ns = next_states_t[:, i * self.state_dim:(i + 1) * self.state_dim]
                self.target_q_networks[i].reset_hidden(B)
                q_next = self.target_q_networks[i](local_ns)
                q_next_max = q_next.max(dim=1, keepdim=False)[0]
                target_agent_qs.append(q_next_max)

            target_agent_qs_t = torch.stack(target_agent_qs, dim=1)
            q_total_target = self.target_mixing_net(target_agent_qs_t, next_states_t)

        # --- 当前混合 Q ---
        q_total = self.mixing_net(agent_qs_t, states_t)  # (B,)

        # --- TD 目标 ---
        total_rewards = rewards_t.sum(dim=1)
        td_target = total_rewards + self.gamma * q_total_target * (1 - dones_t)

        # --- QMIX Loss ---
        loss = F.mse_loss(q_total, td_target.detach())

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_networks.parameters(), 10.0)
        torch.nn.utils.clip_grad_norm_(self.mixing_net.parameters(), 10.0)
        self.optimizer.step()

        # 软更新目标网络
        self._soft_update()
        self.train_step += 1

        return loss.item()

    def _soft_update(self):
        for i in range(self.num_intersections):
            for p, tp in zip(self.q_networks[i].parameters(),
                             self.target_q_networks[i].parameters()):
                tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)
        for p, tp in zip(self.mixing_net.parameters(),
                         self.target_mixing_net.parameters()):
            tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)

    def store_experience(self, states, actions, rewards, next_states, dones):
        self.replay_buffer.push(states, actions, rewards, next_states, dones)

    def train_from_buffer(self, num_steps: int = 100) -> float:
        if len(self.replay_buffer) < self.batch_size:
            return 0.0
        total_loss = 0.0
        for _ in range(num_steps):
            batch = self.replay_buffer.sample(self.batch_size)
            total_loss += self.learn(batch)
        return total_loss / num_steps

    def get_communication_message(self, states: Dict[int, np.ndarray]) -> Dict[int, Dict]:
        """Agent 间通信"""
        messages = {}
        for iid, state in states.items():
            messages[iid] = {
                "queue_length": float(state[:12].sum()),
                "current_phase": int(np.argmax(state[13:17])),
                "phase_elapsed": float(state[17] * 60.0),
            }
        return messages

    def save(self, path: str):
        torch.save({
            "q_networks": self.q_networks.state_dict(),
            "mixing_net": self.mixing_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "train_step": self.train_step,
        }, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.q_networks.load_state_dict(ckpt["q_networks"])
        self.mixing_net.load_state_dict(ckpt["mixing_net"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.train_step = ckpt.get("train_step", 0)
        for i in range(self.num_intersections):
            self.target_q_networks[i].load_state_dict(self.q_networks[i].state_dict())
        self.target_mixing_net.load_state_dict(self.mixing_net.state_dict())
