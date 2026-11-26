"""inference 边界行为补充测试：概率封顶与持续异常。

深度学习方向（B）每日提交版本 2026-11-22。
"""

from inference.detector import AnomalyDetector, WINDOW_SIZE

FRAME_TOUCH = [1.0, 2.0, 2.0, 2.0, 1.0]


def test_prob_capped_at_099():
    detector = AnomalyDetector()
    prob, label = 0.0, "normal"
    for _ in range(WINDOW_SIZE + 5):
        prob, label = detector.update(FRAME_TOUCH)
    assert prob == 0.99
    assert label == "anomaly"


def test_window_full_of_touches_stays_anomaly():
    detector = AnomalyDetector()
    for _ in range(50):
        prob, label = detector.update(FRAME_TOUCH)
    assert label == "anomaly"
    assert prob == 0.99
