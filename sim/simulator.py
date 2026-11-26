"""机器人仿真核心 v6：贪心最近邻巡逻路线与 PLAN 指令。

嵌入式方向（A）每日提交版本 2026-11-17。
在 v5 BFS 的基础上新增 _build_patrol_route：依次访问全部可达巡检点
并返回起点；PLAN 触发自动巡检（自动行走逻辑下一版本补充）。
"""

import datetime as _dt
from collections import deque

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
        """处理一条指令（当前支持 START/STOP/RESET/MOVE/PLAN）。"""
        cmd = (cmd or "").upper()
        handlers = {
            "START": self._cmd_start,
            "STOP": self._cmd_stop,
            "RESET": self._cmd_reset,
            "MOVE": self._cmd_move,
            "PLAN": self._cmd_plan,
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
        front = self._ray(self._heading)
        return {
            "front": front,
            "left": self._ray((self._heading + 270) % 360),
            "right": self._ray((self._heading + 90) % 360),
            "back": self._ray((self._heading + 180) % 360),
            "touch": front <= 1.0,
            "anomaly_prob": self._anomaly_prob,
            "anomaly_label": self._anomaly_label,
        }

    def _ray(self, heading):
        """沿 heading 方向射线测距：到最近障碍/边界的格数，上限 _SENSOR_MAX。"""
        dx, dy = _HEADING_VECTORS[heading]
        x, y = self._position
        distance = 0
        while distance < _SENSOR_MAX:
            x += dx
            y += dy
            distance += 1
            if not self.world.is_traversable((x, y)):
                return float(distance)
        return float(_SENSOR_MAX)

    def _bfs_path(self, src, dst):
        """BFS 最短路：返回 src（不含）到 dst（含）的格序列，不可达返回 None。"""
        if src == dst:
            return []
        queue = deque([src])
        parent = {src: None}
        while queue:
            current = queue.popleft()
            for dx, dy in _HEADING_VECTORS.values():
                nxt = (current[0] + dx, current[1] + dy)
                if nxt in parent or not self.world.is_traversable(nxt):
                    continue
                parent[nxt] = current
                if nxt == dst:
                    path = [nxt]
                    while parent[path[-1]] is not None:
                        path.append(parent[path[-1]])
                    path.reverse()
                    return path
                queue.append(nxt)
        return None

    def _build_patrol_route(self):
        """贪心最近邻 + BFS：依次访问全部可达巡检点，最后回到起点。"""
        current = self._position
        remaining = [p for p in self.world.patrol_points
                     if self.world.is_traversable(p)]
        route = []
        while remaining:
            best_path = None
            best_target = None
            for candidate in remaining:
                path = self._bfs_path(current, candidate)
                if path is not None and (best_path is None or len(path) < len(best_path)):
                    best_path = path
                    best_target = candidate
            if best_path is None:
                break  # 剩余巡检点均不可达，放弃
            route.extend(best_path)
            current = best_target
            remaining.remove(best_target)
        if current != self.world.robot_start:
            tail = self._bfs_path(current, self.world.robot_start)
            if tail:
                route.extend(tail)
        return route

    def _apply_patrol(self, position):
        """按一次有效平移的结果更新巡检进度，返回本步日志文案。

        仅位置发生变化的平移参与判定：落到巡检点 → 打卡；
        回到起点且此前已离开 → 完成一轮；离开起点 → 标记尝试进行中；
        原地转向不进入本逻辑。
        """
        msg = f"step to ({position[0]},{position[1]})"
        if position in self.world.patrol_points and position not in self._visited_points:
            self._visited_points.add(position)
            msg += (f"; checkpoint {len(self._visited_points)}/"
                    f"{len(self.world.patrol_points)}")
        if position == self.world.robot_start:
            if self._left_start:
                self._patrol_rounds += 1
                self._records.append({
                    "round": self._patrol_rounds,
                    "completed_at": _dt.datetime.now().astimezone().isoformat(
                        timespec="milliseconds"
                    ),
                })
                self._left_start = False
                msg += f"; round {self._patrol_rounds} completed"
            return msg
        # 成功离开起点，标记本轮尝试进行中
        self._left_start = True
        return msg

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

    def _cmd_plan(self, _param):
        """PLAN：规划并开始自动巡检（依次访问全部巡检点后返回起点）。"""
        if self._auto_active:
            self._log = "plan rejected: auto patrol already running"
            return CommandResult(False, self._log)
        route = self._build_patrol_route()
        if not route:
            self._log = "plan failed: no reachable patrol points"
            return CommandResult(False, self._log)
        self._auto_route = route
        self._auto_cursor = 0
        self._auto_active = True
        self._auto_purpose = "auto patrol"
        self._state = RUNNING
        self._log = (f"auto patrol started: {len(route)} steps, "
                     f"{len(self.world.patrol_points)} checkpoints")
        return CommandResult(True, self._log)

    def _cmd_move(self, param):
        if self._state == PAUSED:
            self._log = "move rejected: paused"
            return CommandResult(False, self._log)

        if self._auto_active:
            self._log = "move rejected: auto patrol in progress"
            return CommandResult(False, self._log)

        direction = str(param.get("dir", "")).lower()

        if direction in ("left", "right"):
            delta = -90 if direction == "left" else 90
            self._heading = (self._heading + delta) % 360
            self._state = RUNNING
            self._log = f"turn {direction}, heading {self._heading}"
            return CommandResult(True, self._log)

        if direction in ("forward", "back"):
            dx, dy = _HEADING_VECTORS[self._heading]
            if direction == "back":
                dx, dy = -dx, -dy
            target = (self._position[0] + dx, self._position[1] + dy)
            if not self.world.is_traversable(target):
                self._state = COLLISION
                reason = "out of bounds" if not self.world.in_bounds(target) else "obstacle ahead"
                self._log = f"move {direction} to {target} rejected: {reason}"
                return CommandResult(False, self._log)
            self._position = target
            self._state = RUNNING
            self._log = self._apply_patrol(target)
            return CommandResult(True, self._log)

        self._log = f"unknown dir: {direction}"
        return CommandResult(False, self._log)
