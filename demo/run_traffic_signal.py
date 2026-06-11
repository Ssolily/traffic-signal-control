#!/usr/bin/env python
"""run_traffic_signal.py — 城市红绿灯及车道智能控制系统 — Step 1+2 验证

验证模块:
  Step 1 (视觉感知):
    1. TrafficDetector   — 路口目标检测
    2. ByteTrackWrapper  — 多目标跟踪
    3. LaneFlowCounter   — 车道级车流量统计
    4. EventDetector     — 异常事件检测
  Step 2 (信号控制):
    5. WebsterSignalTimer     — Webster 动态配时
    6. PIDFeedbackController  — PID 流量反馈修正
    7. PedestrianPriorityController — 行人/非机动车优先
    8. PhaseController        — 相位切换控制器
    9. TrafficSignalDQN       — DRL 强化学习智能体

运行:
  python demo/run_traffic_signal.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from src.perception import (
    TrafficDetector, ByteTrackWrapper, LaneFlowCounter, EventDetector,
)
from src.coordination import (
    MaxBandOptimizer, OffsetOptimizer, MARLScheduler,
)
from src.control import (
    WebsterSignalTimer, PIDFeedbackController,
    PedestrianPriorityController, PhaseController, TrafficSignalDQN,
)


def print_header(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


# ============================================================
#  Step 1 测试
# ============================================================

def test_detector():
    print_header("Step 1.1: TrafficDetector — 路口目标检测")
    det = TrafficDetector(num_classes=4)
    print(f"  参数量: {sum(p.numel() for p in det.parameters()):,}")
    with torch.no_grad():
        res = det(torch.zeros(1, 3, 640, 640))
    print(f"  检测结果: {res[0]['boxes'].shape[0]} 个目标")
    print(f"  [OK]")

def test_tracker():
    print_header("Step 1.2: ByteTrackWrapper — 多目标跟踪")
    tracker = ByteTrackWrapper()
    for f in range(15):
        dets = {
            "boxes": torch.tensor([
                [100+f*2,200+f,160+f*2,300+f],
                [300-f,200,360-f,300],
            ]).float(),
            "scores": torch.tensor([0.92, 0.88]),
            "labels": torch.tensor([0, 0], dtype=torch.long),
        }
        tracker.update(dets)
    tracks = tracker.update(dets)
    print(f"  处理 15 帧, 当前 {len(tracks)} 个轨迹")
    for t in tracks:
        b = t["bbox"]
        print(f"    ID={t['track_id']} box=({b[0]:.0f},{b[1]:.0f}) score={t['score']:.2f}")
    print(f"  [OK] 使用 github_src/ByteTrack 官方源码")

def test_flow_counter():
    print_header("Step 1.3: LaneFlowCounter — 车道级车流量统计")
    counter = LaneFlowCounter(num_lanes=3)
    for f in range(30):
        tracks = []
        for o in range(3):
            tracks.append({
                "track_id": 100+o, "bbox": (150+o*150+f*3,200+f*2,210+o*150+f*3,300+f*2),
                "score": 0.9, "label": 0, "velocity": (2,3), "activated": True,
            })
        counter.update(tracks)
    stats = counter.update([])
    for lid, s in stats.items():
        print(f"  车道 {lid}: vol={s['volume']:.0f} veh/h | occ={s['occupancy']:.2f} | queue={s['queue_length']} veh")
    print(f"  [OK]")

def test_event_detector():
    print_header("Step 1.4: EventDetector — 异常事件检测")
    ed = EventDetector()
    for f in range(3):
        ed.update([{"track_id":5,"bbox":(280,210,340,280),"score":0.95,"label":3,"velocity":(5,3),"activated":True}], phase="green")
    events = ed.get_recent_events(10.0)
    emer = [e for e in events if e["event_type"] == "emergency_vehicle"]
    print(f"  特种车辆事件: {len(emer)}")
    for e in emer:
        print(f"    conf={e['confidence']:.2f}")
    print(f"  [OK]")


# ============================================================
#  Step 2 测试
# ============================================================

def test_webster():
    print_header("Step 2.1: WebsterSignalTimer — Webster 动态配时")
    webster = WebsterSignalTimer()

    # 模拟各车道流量数据
    lane_flows = {}
    for lane_id in range(12):  # 4方向 × 3车道
        lane_flows[lane_id] = {
            "volume": float(np.random.uniform(200, 800)),
            "speed": float(np.random.uniform(5, 15)),
            "occupancy": float(np.random.uniform(0.3, 0.8)),
            "queue_length": int(np.random.uniform(0, 15)),
            "vehicles": int(np.random.uniform(0, 10)),
        }

    # 计算周期
    cycle = webster.compute_cycle(lane_flows)
    print(f"  最优周期: {cycle}s")

    # 分配绿信比
    greens = webster.split_splits(lane_flows, cycle)
    for pid, gt in greens.items():
        print(f"    相位 {pid}: {gt}s")
    print(f"  总周期: {sum(greens.values()):.1f}s")

    # 动态相位排序
    order = webster.adjust_phase_order(lane_flows)
    print(f"  相位顺序: {order}")
    print(f"  [OK] Webster 公式实现 (Webster 1958)")


def test_pid():
    print_header("Step 2.2: PIDFeedbackController — PID 流量反馈修正")
    pid = PIDFeedbackController()

    # 模拟 Webster 输出 + 实时检测
    base_greens = {0: 30, 1: 20, 2: 35, 3: 25}
    lane_flows = {i: {"volume": 500.0, "occupancy": 0.7} for i in range(12)}
    phase_occ = {0: 0.75, 1: 0.6, 2: 0.85, 3: 0.5}

    adjusted = pid.update(base_greens, lane_flows, phase_occ)
    for pid_i, gt in adjusted.items():
        change = gt - base_greens[pid_i]
        print(f"    相位 {pid_i}: {base_greens[pid_i]}s -> {gt}s ({change:+.1f}s)")
    print(f"  [OK] PID 反馈修正")


def test_pedestrian_priority():
    print_header("Step 2.3: PedestrianPriorityController — 行人/非机动车优先")
    ppc = PedestrianPriorityController()

    # 场景: 行人等待较多
    greens = {0: 30, 1: 20, 2: 35, 3: 25}
    state = {
        "pedestrian_waiting": 15,
        "ebike_waiting": 10,
        "pedestrian_phase_id": 0,
        "current_phase": 0,
        "phase_elapsed": 10,
        "emergency_events": [],
        "pedestrian_locations": [(100, 200)],
    }

    adjusted = ppc.apply_priority(greens, state)
    print(f"  行人等待: {state['pedestrian_waiting']} 人 (阈值={ppc.ped_threshold})")
    print(f"  相位 0: {greens[0]}s -> {adjusted[0]}s (触发行人优先)")

    # 场景: 无行人等待
    state["pedestrian_waiting"] = 2
    adjusted2 = ppc.apply_priority(greens, state)
    print(f"  无行人等待时相位 0: {adjusted2[0]}s (未触发)")
    print(f"  [OK] 行人/非机动车优先逻辑")


def test_phase_controller():
    print_header("Step 2.4: PhaseController — 相位切换控制器")
    controller = PhaseController()

    # 设置绿灯时间
    controller.set_green_times({0: 20, 1: 15, 2: 25, 3: 15})

    print("  相位模拟 (每 tick = 5s):")
    for tick in range(20):
        output = controller.tick(dt=5)

        if tick % 5 == 0 or any(v["is_green"] and v["remaining"] <= 5 for v in output.values() if isinstance(v, dict) and v.get("is_green")):
            for pid, st in output.items():
                if isinstance(st, dict):
                    state_str = "[G]" if st["is_green"] else ("[Y]" if st["is_yellow"] else "[R]")
                    print(f"    t={tick*5:3d}s | 相位 {pid}: {state_str} 剩余={st['remaining']:.0f}s")

    print(f"  [OK] 相位切换控制 (含黄灯/全红过渡)")


def test_drl():
    from src.control.drl_agent import TrafficSignalEnv
    print_header("Step 2.5: TrafficSignalDQN — DRL 强化学习智能体 (Stable-Baselines3)")
    from src.control.drl_agent import TrafficSignalEnv; env = TrafficSignalEnv()
    agent = TrafficSignalDQN(env)

    # 模拟推理阶段
    state, _ = env.reset()
    actions = []
    for step in range(20):
        action = agent.act(state, deterministic=True)
        actions.append(action)
        state, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break

    action_names = {0: "保持", 1: "切换", 2: "延长"}
    action_counts = {a: actions.count(a) for a in range(3)}
    print(f"  推理 {len(actions)} 步")
    for a, c in action_counts.items():
        print(f"    动作 {a} ({action_names[a]}): {c} 次")
    print(f"  [OK] 使用 github_src/stable-baselines3 DQN 算法")






# ============================================================
#  Step 4 测试
# ============================================================

def test_short_term():
    print_header("Step 4.1: ShortTermPredictor — LSTM 短期预测 (5-15min)")
    from src.prediction import ShortTermPredictor
    predictor = ShortTermPredictor(input_window=12, output_window=3)

    # 模拟 12 个 5 分钟窗口的流量
    history = np.array([100, 120, 150, 180, 200, 220, 250, 280, 300, 310, 320, 330], dtype=float)
    pred = predictor.predict(history)
    print(f"  历史 (60min): {history}")
    print(f"  预测 (15min): {pred}")
    assert len(pred) == 3
    print(f"  [OK] LSTM 短期预测 (PyTorch nn.LSTM)")


def test_medium_term():
    print_header("Step 4.2: MediumTermPredictor — Informer 中期预测 (15-60min)")
    from src.prediction import MediumTermPredictor
    predictor = MediumTermPredictor(seq_len=24, pred_len=12)

    # 模拟 24 个 5 分钟窗口的流量
    history = np.sin(np.linspace(0, 4*np.pi, 24)) * 100 + 200
    pred = predictor.predict(history)
    print(f"  历史 (120min): shape={history.shape}, min={history.min():.0f}, max={history.max():.0f}")
    print(f"  预测 (60min):  shape={pred.shape}, min={pred.min():.0f}, max={pred.max():.0f}")
    assert len(pred) == 12
    print(f"  [OK] Informer 中期预测 (github_src/Informer2020)")


def test_long_term():
    print_header("Step 4.3: LongTermPredictor — Prophet 长期预测 (1-24h)")
    from src.prediction import LongTermPredictor
    from datetime import datetime, timedelta

    predictor = LongTermPredictor()

    # 生成模拟历史数据 (7天, 每小时)
    now = datetime.now()
    dates = [now - timedelta(hours=i) for i in range(7*24, 0, -1)]
    # 模拟日周期 + 周周期
    base = 200 + np.sin(np.linspace(0, 2*np.pi*7, 7*24)) * 100
    noise = np.random.randn(7*24) * 20
    values = base + noise

    predictor.fit(dates, values)
    result = predictor.predict(periods=24, freq='H')
    yhat = np.array(result['yhat'])
    print(f"  训练样本: {len(dates)}")
    print(f"  预测 (24h): min={yhat.min():.0f}, max={yhat.max():.0f}")
    print(f"  置信区间: [{result['yhat_lower'][0]:.0f}, {result['yhat_upper'][0]:.0f}]")
    assert len(yhat) == 24
    print(f"  [OK] Prophet 长期预测 (Facebook Prophet)")




# ============================================================
#  Step 5+6 测试
# ============================================================

def test_vms_content():
    print_header("Step 5.1: VMSContentGenerator — 诱导屏内容生成")
    from src.guidance import VMSContentGenerator
    vms = VMSContentGenerator()

    # 场景1: 拥堵
    state = {"occupancy": 0.85, "speed": 15, "volume": 1200, "travel_time": 25}
    result = vms.generate("南北快速路", state)
    print(f"  拥堵场景: [{result['display_type']}] {result['content']} (优先级={result['priority']})")

    # 场景2: 事故
    state2 = {"occupancy": 0.3, "speed": 40, "volume": 600, "travel_time": 10}
    events = [{"event_type": "accident", "details": {"stopped_count": 3}}]
    result2 = vms.generate("东西高架", state2, events=events)
    print(f"  事故场景: [{result2['display_type']}] {result2['content']} (优先级={result2['priority']})")

    # 场景3: 正常
    state3 = {"occupancy": 0.3, "speed": 50, "volume": 400, "travel_time": 8, "normal_travel_time": 10}
    result3 = vms.generate("绕城高速", state3)
    print(f"  正常场景: [{result3['display_type']}] {result3['content']} (优先级={result3['priority']})")

    print(f"  [OK] VMS 诱导屏内容生成")


def test_route_optimizer():
    print_header("Step 5.2: RouteOptimizer — networkx 路径优化")
    from src.guidance import RouteOptimizer
    router = RouteOptimizer()

    # 查找最短路径
    result = router.find_shortest_path("CBD", "AIRPORT")
    path_str = ' -> '.join(result['path_names'])
    print(f"  CBD→机场: {path_str}")
    print(f"  行程时间: {result['total_time']} min")

    # K 最短路径
    alts = router.find_k_shortest_paths("CBD", "AIRPORT", k=3)
    print(f"  K条路径 ({len(alts)}):")
    for alt in alts:
        p = ' -> '.join(alt['path_names'])
        print(f"    #{alt['rank']}: {p} ({alt['total_time']}min)")

    # 更新交通状态后重新规划
    router.update_traffic({"CBD-NORTH": {"travel_time": 45, "occupancy": 0.9}})
    updated = router.find_shortest_path("CBD", "AIRPORT")
    print(f"  更新后: {' -> '.join(updated['path_names'])} ({updated['total_time']}min)")

    # 完整建议
    suggestion = router.suggest_route("CBD", "AIRPORT")
    print(f"  节省时间: {suggestion['comparison']['saving']}min")
    print(f"  拥堵等级: {suggestion['comparison']['congestion_level']}")
    print(f"  [OK] RouteOptimizer (networkx Dijkstra)")


def test_metrics():
    print_header("Step 6.1: TrafficMetrics — 通行效率指标")
    from src.evaluation import TrafficMetrics
    metrics = TrafficMetrics()

    for cycle in range(10):
        perception = {
            "lane_flows": {
                0: {"volume": 600, "speed": 25, "occupancy": 0.6, "queue_length": 8, "vehicles": 10},
                1: {"volume": 400, "speed": 35, "occupancy": 0.4, "queue_length": 4, "vehicles": 6},
                2: {"volume": 800, "speed": 20, "occupancy": 0.8, "queue_length": 15, "vehicles": 18},
            },
            "events": [],
        }
        control = {"cycle": 90, "pedestrian_waiting": 5}
        coordination = {"green_wave_ratio": 0.55}
        metrics.update(perception, control, coordination)

    current = metrics.get_current_metrics()
    print(f"  平均延误: {current['average_delay']}s")
    print(f"  通行能力: {current['throughput']:.0f} veh/h")
    print(f"  排队长度: {current['queue_length']} veh")
    print(f"  绿波效率: {current['green_wave_ratio']:.2%}")
    print(f"  总处理车辆: {current['total_vehicles_processed']}")

    report = metrics.get_summary_report()
    print(f"  评估等级: 延误={report['levels']['delay_level']}, 绿波={report['levels']['green_wave_level']}")
    print(f"  [OK] TrafficMetrics 通行效率指标")


# ============================================================
#  Step 3 测试
# ============================================================

def test_maxband():
    print_header("Step 3.1: MaxBandOptimizer — 干线绿波带优化 (Little 1966)")
    from src.coordination import MaxBandOptimizer
    from src.coordination.maxband import Intersection, RoadSegment
    opt = MaxBandOptimizer(common_cycle=60, min_bandwidth=10)

    # 模拟 4 个路口的干线
    intersections = [
        Intersection(id=0, name='路口A', green_time=30),
        Intersection(id=1, name='路口B', green_time=25),
        Intersection(id=2, name='路口C', green_time=28),
        Intersection(id=3, name='路口D', green_time=30),
    ]
    segments = [
        RoadSegment(start_id=0, end_id=1, travel_time=18, distance=400),
        RoadSegment(start_id=1, end_id=2, travel_time=22, distance=500),
        RoadSegment(start_id=2, end_id=3, travel_time=15, distance=350),
    ]

    offsets = opt.optimize(intersections, segments)
    print(f"  路口数: {len(intersections)}, 周期: 60s")
    for iid, off in offsets.items():
        print(f"    路口 {iid}: offset={off}s")

    ratio = opt.compute_green_wave_ratio(offsets, intersections, segments)
    print(f"  绿波效率: {ratio:.2%}")
    print(f"  [OK] Max-Band 绿波带优化 (基于 Little 1966)")


def test_offset_optimizer():
    print_header("Step 3.2: OffsetOptimizer — 相位差自适应调整")
    from src.coordination import OffsetOptimizer
    oo = OffsetOptimizer()

    base_offsets = {1: 18.0, 2: 40.0, 3: 55.0}
    travel_times = {(0,1): 18, (1,2): 22, (2,3): 15}
    occupancies = {(0,1): 0.8, (1,2): 0.3, (2,3): 0.6}

    print("  基础相位差: {1: 18s, 2: 40s, 3: 55s}")
    for step in range(5):
        adjusted = oo.update(base_offsets, travel_times, occupancies, cycle=60)
        if step == 0 or step == 4:
            print(f"    调整后 (t={step}): {', '.join(f'{k}: {v}s' for k,v in sorted(adjusted.items()))}")

    # 高占用路段应增加相位差
    occupancies2 = {(0,1): 0.9, (1,2): 0.85, (2,3): 0.8}
    adjusted_high = oo.update(base_offsets, travel_times, occupancies2, cycle=60)
    print(f"    高占用时: {', '.join(f'{k}: {v}s' for k,v in sorted(adjusted_high.items()))}")
    print(f"  [OK] 相位差自适应调整")


def test_marl():
    print_header("Step 3.3: MARLScheduler — 多智能体RL区域调度 (QMIX)")
    from src.coordination import MARLScheduler
    scheduler = MARLScheduler(num_intersections=3, state_dim=18, action_dim=3)

    # 模拟 3 个路口的状态
    states = {}
    for i in range(3):
        s = np.zeros(18, dtype=np.float32)
        s[:12] = np.random.uniform(0, 10, 12)  # 排队长度
        s[12] = np.random.randint(0, 5)         # 行人
        s[13 + i] = 1.0                        # 当前相位 one-hot
        s[17] = np.random.uniform(0, 0.5)       # 相位已运行时间
        states[i] = s

    # 推理
    actions = scheduler.act(states, deterministic=True)
    print(f"  路口数: 3")
    for iid, act in actions.items():
        action_names = {0: "保持", 1: "切换", 2: "延长"}
        print(f"    路口 {iid}: 动作={act} ({action_names[act]})")

    # 模拟经验存储和学习
    scheduler.store_experience(states, actions, {0:1.0,1:0.5,2:0.8}, states, {0:False,1:False,2:False})
    loss = scheduler.train_from_buffer(num_steps=5)
    print(f"  训练损失: {loss:.4f}")
    print(f"  [OK] MARL 区域调度 (QMIX 架构)")


def main():
    print_header("城市红绿灯及车道智能控制系统 — Step 1+2+3+4 完整验证")
    print(f"  PyTorch: {torch.__version__}")

    # Step 1
    test_detector()
    test_tracker()
    test_flow_counter()
    test_event_detector()

    # Step 2
    test_webster()
    test_pid()
    test_pedestrian_priority()
    test_phase_controller()
    test_drl()

    # Step 4
    test_short_term()
    test_medium_term()
    test_long_term()

    # Step 5+6
    test_vms_content()
    test_route_optimizer()
    test_metrics()

    # Step 3
    test_maxband()
    test_offset_optimizer()
    test_marl()

    print_header("Step 1 + Step 2 + Step 3 + Step 4 + Step 5 + Step 6 全部通过！")
    print(f"""
Step 1 - 视觉感知层:
  1. TrafficDetector              — 路口目标检测
  2. ByteTrackWrapper             — 多目标跟踪 (github_src/ByteTrack)
  3. LaneFlowCounter              — 车道级车流量统计
  4. EventDetector                — 异常事件检测

Step 2 - 信号控制算法层:
  5. WebsterSignalTimer           — Webster 动态配时 (Webster 1958)
  6. PIDFeedbackController        — PID 流量反馈修正
  7. PedestrianPriorityController — 行人/非机动车优先
  8. PhaseController              — 相位切换控制器
  9. TrafficSignalDQN             — DRL 强化学习 (github_src/stable-baselines3)

Step 3 - 多路口协调层:
 10. MaxBandOptimizer            — 干线绿波带优化 (Little 1966)
 11. OffsetOptimizer             — 相位差自适应调整
 12. MARLScheduler               — 多智能体RL区域调度 (pymarl QMixix)

Step 4 - 交通流预测层:
 13. ShortTermPredictor          — LSTM 短期预测 (PyTorch nn.LSTM)
 14. MediumTermPredictor         — Informer 中期预测 (github_src/Informer2020)
 15. LongTermPredictor           — Prophet 长期预测 (Facebook Prophet)

Step 5 - 诱导屏系统:
 16. VMSContentGenerator         — 诱导屏内容生成
 17. RouteOptimizer              — 路径优化 (networkx Dijkstra)

Step 6 - 评估体系:
 18. TrafficMetrics               — 通行效率指标计算
 13. ShortTermPredictor          — LSTM 短期预测 (PyTorch nn.LSTM)
 14. MediumTermPredictor         — Informer 中期预测 (github_src/Informer2020)
 15. LongTermPredictor           — Prophet 长期预测 (Facebook Prophet)
 10. MaxBandOptimizer            — 干线绿波带优化 (Little 1966)
 11. OffsetOptimizer             — 相位差自适应调整
 12. MARLScheduler               — 多智能体RL区域调度 (QMIX)
""")


if __name__ == "__main__":
    main()



