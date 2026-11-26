"""机器人仿真核心 v1：状态机骨架与 START/STOP/RESET。

嵌入式方向（A）每日提交版本 2026-11-12。
后续提交逐步补充 MOVE、传感器、巡检轮次与自动巡检。
"""

from .world import ROBOT_INITIAL_HEADING, WorldMap

# 状态机取值（与接口契约一致；ANOMALY / DONE 在后续阶段启用）
IDLE = "IDLE"
RUNNING = "RUNNING"
PAUSED = "PAUSED"
COLLISION = "COLLISION"

# 朝向 -> 单位位移 (dx, dy)
_HEADING_VECTORS = {
    0: (1, 0),
    90: (0, 1),
    180: (-1, 0),
    270: (0, -1),
}

# 射线测距上限（格）
_SENSOR_MAX = 10.0

# 展示用恒定速度（契约字段，阶段一不参与运算）
_ROBOT_SPEED = 0.4


class CommandResult:
    """单条指令的处理结果。"""

    def __init__(self, ok, msg):
        self.ok = ok
        self.msg = msg


class Simulator:
    """机器人仿真器：持有地图与机器人状态，处理指令并输出状态。"""

    def __init__(self, world=None, detector=None):
        """detector：异常检测推理对象（深度学习方向提供，可为 None）。"""
        self.world = world or WorldMap()
        self._detector = detector
        self._tick = 0
        self._log = "initialized"
        # 巡检进度：轮次与记录跨 RESET 保留，仅进程生命周期内有效
        self._patrol_rounds = 0
        self._records = []
        # 巡检点打卡与自动巡检路径（RESET 时清空）
        self._visited_points = set()
        self._auto_route = []
        self._auto_cursor = 0
        self._auto_active = False
        self._auto_purpose = ""
        self._reset_robot()

    def handle_command(self, cmd, param=None):
        """处理一条指令（当前支持 START/STOP/RESET，其余后续版本补充）。"""
        cmd = (cmd or "").upper()
        handlers = {
            "START": self._cmd_start,
            "STOP": self._cmd_stop,
            "RESET": self._cmd_reset,
        }
        handler = handlers.get(cmd)
        if handler is None:
            self._log = f"unknown cmd: {cmd}"
            return CommandResult(False, self._log)
        result = handler(param or {})
        self._tick += 1
        return result

    def state_dict(self):
        return {
            "tick": self._tick,
            "robot": {
                "x": self._position[0],
                "y": self._position[1],
                "heading": self._heading,
                "speed": _ROBOT_SPEED,
            },
            "battery": 100.0,
            "sensors": self._sensors(),
            "path": [[x, y] for x, y in self._auto_route],
            "path_index": self._auto_cursor,
            "state": self._state,
            "log": self._log,
            "auto": self._auto_active,
            "patrol": {
                "rounds_completed": self._patrol_rounds,
                "left_start": self._left_start,
                "records": [dict(record) for record in self._records],
                "points_total": len(self.world.patrol_points),
                "points_visited": len(self._visited_points),
                "visited": [[x, y] for x, y in sorted(self._visited_points)],
            },
        }

    def map_dict(self):
        return self.world.to_dict()

    def _reset_robot(self):
        self._position = self.world.robot_start
        self._heading = ROBOT_INITIAL_HEADING
        self._state = IDLE
        self._left_start = False
        self._auto_route = []
        self._auto_cursor = 0
        self._auto_active = False
        self._auto_purpose = ""
        self._visited_points = set()
        # 异常检测回到初始判定（推理模块后续版本接入）
        self._anomaly_prob = 0.0
        self._anomaly_label = "normal"
        if self._detector is not None:
            self._detector.reset()

    def _sensors(self):
        # 占位实现：射线测距在后续版本补充
        return {
            "front": 10.0,
            "left": 10.0,
            "right": 10.0,
            "back": 10.0,
            "touch": False,
            "anomaly_prob": self._anomaly_prob,
            "anomaly_label": self._anomaly_label,
        }

    def _cmd_start(self, _param):
        self._state = RUNNING
        self._log = "started"
        return CommandResult(True, self._log)

    def _cmd_stop(self, _param):
        self._state = PAUSED
        self._log = "paused"
        return CommandResult(True, self._log)

    def _cmd_reset(self, _param):
        self._reset_robot()
        self._log = "reset"
        return CommandResult(True, self._log)
