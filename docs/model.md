# inference 异常检测模型说明（深度学习方向）

> 负责人：B（深度学习方向）。本模块是标准版 S2「虚拟感知」中
> 异常检测的落地：输入传感器读数窗口，输出异常概率与标签。
> 本篇先记录模块定位与输入输出契约；训练升级路径在下一版本补充。

## 1. 在系统中的位置

```
sim（嵌入式方向）                    inference（深度学习方向，本模块）
  每处理一条指令采样一帧  ──窗口──▶  AnomalyDetector.update(frame)
  [front,left,right,back,touch]      │
                                     ▼
api（运维方向）负责组装：        (anomaly_prob, anomaly_label)
  simulator = Simulator(detector=AnomalyDetector())
                                     │
web（运维方向）◀── /state 契约字段 ──┘ 页面徽标变红展示
```

- sim 不 import inference，inference 也不 import sim：
  两边只通过「一帧 5 个数」的窗口对接，这正是 docs/contract.md 第 3 节的契约。
- 组装只发生在 api 层一行代码，B 升级模型时 A、C 的代码都不用动。

## 2. 输入输出契约（冻结）

- 输入：一帧 `[front, left, right, back, touch]`，窗口取最近 10 帧
  （`WINDOW_SIZE = 10`），构成 `(10, 5)` 的张量。
- 输出：`(anomaly_prob, anomaly_label)`，
  `anomaly_prob ∈ [0, 1]`，`label ∈ {normal, anomaly}`。
- 判定阈值：`prob >= 0.5 → anomaly`。
- `RESET` 指令会调用 `detector.reset()` 清空窗口。
