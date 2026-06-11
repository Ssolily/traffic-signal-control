# 城市红绿灯及车道智能控制系统

基于视觉感知的城市交通信号智能控制系统，实现单路口动态配时、多路口协调控制、交通流预测和诱导屏系统。

## 系统架构

### 视觉感知层 (Step 1)
- **TrafficDetector** — YOLOv12-light 路口目标检测
- **ByteTrackWrapper** — 多目标跟踪
- **LaneFlowCounter** — 车道级车流量统计
- **EventDetector** — 异常事件检测

### 信号控制层 (Step 2)
- **WebsterSignalTimer** — Webster 公式动态配时
- **PIDFeedbackController** — PID 流量反馈修正
- **PedestrianPriorityController** — 行人/非机动车优先
- **PhaseController** — 相位切换控制器
- **TrafficSignalDQN** — 深度强化学习优化

### 多路口协调层 (Step 3)
- **MaxBandOptimizer** — 干线绿波带优化
- **OffsetOptimizer** — 相位差自适应调整
- **MARLScheduler** — 多智能体 RL 区域调度 (QMIX)

### 交通流预测层 (Step 4)
- **ShortTermPredictor** — LSTM 短期预测
- **MediumTermPredictor** — Informer 中期预测
- **LongTermPredictor** — Prophet 长期预测

### 诱导屏与评估 (Step 5-6)
- **VMSContentGenerator** — 诱导屏内容生成
- **RouteOptimizer** — 路径优化
- **TrafficMetrics** — 通行效率指标

## 快速开始

```bash
pip install torch numpy pyyaml

python demo/run_traffic_signal.py
```

## 项目结构

```
demo/run_traffic_signal.py   # 主演示脚本
src/
  perception/              # 视觉感知
  control/                 # 信号控制
  coordination/            # 多路口协调
  prediction/              # 交通流预测
  guidance/                # 诱导屏系统
  simulation/              # 仿真环境接口
  evaluation/              # 评估体系
config/                    # 配置文件
```
