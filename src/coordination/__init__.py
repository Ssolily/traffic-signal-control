"""协调模块入口 (Step 3: 多路口协调层)
  - 3.1 MaxBandOptimizer — 干线绿波带优化
  - 3.2 OffsetOptimizer  — 相位差自适应调整
  - 3.3 MARLScheduler   — 多智能体强化学习区域调度
"""
from .maxband import MaxBandOptimizer
from .offset_optimizer import OffsetOptimizer
from .marl_scheduler import MARLScheduler

__all__ = ["MaxBandOptimizer", "OffsetOptimizer", "MARLScheduler"]
