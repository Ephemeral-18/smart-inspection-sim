# 模型完整流程图大纲（张量维度标注）

智行专项要求：模块原子化、标清每步输入输出张量维度、每人一份。
把异常检测模型画成下面这条链，一次准备两用（培训项目 + 智行汇报）。

```
输入窗口            (10, 5)          # 最近 10 帧 [front,left,right,back,touch]
  │ 展平 Flatten
  ▼
一维向量            (50,)
  │ Linear(50, 16) + ReLU
  ▼
隐藏层              (16,)
  │ Linear(16, 2)
  ▼
logits              (2,)             # [normal, anomaly]
  │ Softmax
  ▼
概率                (2,)             # p_normal, p_anomaly
  │ 取 p_anomaly 为 anomaly_prob；≥ 0.5 判 anomaly
  ▼
输出                prob: float, label: "normal"|"anomaly"
```

画图要求（PPT 第 15 页口径）：
- 每个算子一个框（Flatten / Linear / ReLU / Softmax）；
- 箭头上标张量形状；
- 标注参数量：Linear(50,16)=816 个参数，Linear(16,2)=34 个参数。
