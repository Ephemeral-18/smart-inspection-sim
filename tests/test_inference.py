"""inference 异常检测模块单元测试（第一部分：窗口与阈值行为）。

深度学习方向（B）每日提交版本 2026-11-15。
重置、边界与非法输入用例在下一版本补充。
"""

from inference.detector import ANOMALY_THRESHOLD, WINDOW_SIZE, AnomalyDetector

FRAME_NORMAL = [2.0, 2.0, 2.0, 2.0, 0.0]
FRAME_TOUCH = [1.0, 2.0, 2.0, 2.0, 1.0]


def test_normal_frames_keep_prob_zero():
    detector = AnomalyDetector()
    for _ in range(WINDOW_SIZE):
        prob, label = detector.update(FRAME_NORMAL)
    assert prob == 0.0
    assert label == "normal"


def test_single_touch_stays_below_threshold():
    detector = AnomalyDetector()
    prob, label = detector.update(FRAME_TOUCH)
    assert 0.0 < prob < ANOMALY_THRESHOLD
    assert label == "normal"


def test_two_touches_trigger_anomaly():
    detector = AnomalyDetector()
    detector.update(FRAME_TOUCH)
    prob, label = detector.update(FRAME_TOUCH)
    assert prob >= ANOMALY_THRESHOLD
    assert label == "anomaly"


def test_window_slides_back_to_normal():
    """碰撞帧滑出窗口后，异常概率回落、标签恢复 normal。"""
    detector = AnomalyDetector()
    detector.update(FRAME_TOUCH)
    detector.update(FRAME_TOUCH)
    assert detector.update(FRAME_NORMAL)[1] == "anomaly"
    for _ in range(WINDOW_SIZE):
        prob, label = detector.update(FRAME_NORMAL)
    assert prob == 0.0
    assert label == "normal"
