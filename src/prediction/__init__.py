"""预测模块入口"""
from .short_term import ShortTermPredictor
from .medium_term import MediumTermPredictor
from .long_term import LongTermPredictor
__all__ = ["ShortTermPredictor", "MediumTermPredictor", "LongTermPredictor"]
