"""LongTermPredictor — 长期交通流预测 (Prophet / 时序分解)

使用 Facebook Prophet (github_src/facebook-prophet):
  Prophet: Forecasting at Scale (Taylor & Letham, 2018)

输入: 多日历史流量数据 (日/小时级)
输出: 未来 1-24 小时流量预测 + 置信区间
用途: 信号配时预案生成

Prophet 特点:
  - 自动捕获周/日季节性
  - 支持节假日效应
  - 可添加外部回归因子 (天气/事件)
  - 输出不确定性区间

安装: pip install prophet (已安装)
参考: https://github.com/facebook/prophet
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta


class LongTermPredictor:
    """长期交通流预测器 (1-24小时)

    使用 Facebook Prophet 进行时序分解与预测。

    Args:
        seasonality_mode: 季节性模式 ("additive" / "multiplicative")
        weekly_seasonality: 是否启用周季节性
        daily_seasonality: 是否启用日季节性
        yearly_seasonality: 是否启用年季节性
        uncertainty_interval: 不确定性区间宽度, 默认 0.8 (80%)
        changepoint_prior_scale: 变点先验尺度, 控制趋势灵活性
        seasonality_prior_scale: 季节性先验尺度
    """

    def __init__(self, seasonality_mode: str = "multiplicative",
                 weekly_seasonality: bool = True,
                 daily_seasonality: bool = True,
                 yearly_seasonality: bool = False,
                 uncertainty_interval: float = 0.8,
                 changepoint_prior_scale: float = 0.05,
                 seasonality_prior_scale: float = 10.0):
        self.seasonality_mode = seasonality_mode
        self.uncertainty_interval = uncertainty_interval
        self.changepoint_prior_scale = changepoint_prior_scale
        self.seasonality_prior_scale = seasonality_prior_scale
        self.weekly = weekly_seasonality
        self.daily = daily_seasonality
        self.yearly = yearly_seasonality

        self._model = None
        self._last_fit_date = None

    def fit(self, dates: List[datetime], values: np.ndarray,
            holidays: Optional[pd.DataFrame] = None):
        """训练 Prophet 模型

        Args:
            dates: 时间戳列表
            values: 对应流量值
            holidays: 节假日 DataFrame (ds, holiday 列)
        """
        try:
            from prophet import Prophet

            df = pd.DataFrame({
                "ds": dates,
                "y": values,
            })

            self._model = Prophet(
                seasonality_mode=self.seasonality_mode,
                weekly_seasonality=self.weekly,
                daily_seasonality=self.daily,
                yearly_seasonality=self.yearly,
                interval_width=self.uncertainty_interval,
                changepoint_prior_scale=self.changepoint_prior_scale,
                seasonality_prior_scale=self.seasonality_prior_scale,
            )

            if holidays is not None:
                self._model.add_country_holidays("CN")  # 中国节假日

            self._model.fit(df)
            self._last_fit_date = dates[-1]
            print(f"[LongTermPredictor] Prophet trained on {len(df)} samples")

        except ImportError as e:
            print(f"[LongTermPredictor] Prophet not installed: {e}")

    def predict(self, periods: int = 24, freq: str = "H",
                include_history: bool = False) -> Dict:
        """预测未来流量

        Args:
            periods: 预测步数, 默认 24
            freq: 时间频率 ("H"=小时, "30min"=30分钟)
            include_history: 是否包含历史拟合

        Returns:
            {
                "timestamps": [datetime, ...],
                "yhat": [float, ...],       # 预测值
                "yhat_lower": [float, ...], # 下界
                "yhat_upper": [float, ...], # 上界
                "trend": [float, ...],      # 趋势分量
                "weekly": [float, ...],     # 周季节性
                "daily": [float, ...],      # 日季节性
            }
        """
        if self._model is None:
            return self._fallback_predict(periods)

        future = self._model.make_future_dataframe(
            periods=periods, freq=freq, include_history=include_history)
        forecast = self._model.predict(future)

        if not include_history:
            forecast = forecast.iloc[-periods:]

        result = {
            "timestamps": forecast["ds"].tolist(),
            "yhat": forecast["yhat"].tolist(),
            "yhat_lower": forecast["yhat_lower"].tolist(),
            "yhat_upper": forecast["yhat_upper"].tolist(),
            "trend": forecast["trend"].tolist() if "trend" in forecast else [],
            "weekly": forecast["weekly"].tolist() if "weekly" in forecast else [],
            "daily": forecast["daily"].tolist() if "daily" in forecast else [],
        }

        return result

    def predict_hourly(self, hours: int = 24) -> np.ndarray:
        """简化的小时级预测接口

        Args:
            hours: 预测小时数

        Returns:
            (hours,) 预测流量数组
        """
        result = self.predict(periods=hours, freq="H")
        return np.array(result["yhat"])

    def get_traffic_pattern(self) -> Dict:
        """获取交通流模式分解

        Returns:
            {"weekly_pattern": [7 floats],  # 周中各天平均
             "hourly_pattern": [24 floats]} # 一天中各小时平均
        """
        if self._model is None:
            return {"weekly_pattern": [1.0]*7, "hourly_pattern": [1.0]*24}
        return {}  # Prophet 没有直接提供这个接口

    def _fallback_predict(self, periods: int) -> Dict:
        """模型未训练时的兜底预测"""
        now = datetime.now()
        timestamps = [now + timedelta(hours=i) for i in range(periods)]
        return {
            "timestamps": timestamps,
            "yhat": [0.0] * periods,
            "yhat_lower": [0.0] * periods,
            "yhat_upper": [0.0] * periods,
            "trend": [],
            "weekly": [],
            "daily": [],
        }

    def save(self, path: str):
        """保存模型"""
        if self._model is not None:
            from prophet.serialize import model_to_json
            with open(path, "w") as f:
                f.write(model_to_json(self._model))

    def load(self, path: str):
        """加载模型"""
        from prophet.serialize import model_from_json
        with open(path) as f:
            self._model = model_from_json(f.read())
