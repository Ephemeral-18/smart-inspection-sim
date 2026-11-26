"""采集传感器窗口数据：轮询 GET /state 并落盘 CSV（深度学习方向）。

用法（先双击 启动.bat 起服务，再运行本脚本）：
    python scripts/collect_data.py --seconds 60 --out data/normal.csv
正常行驶采一份、故意连撞两次墙采一份，作为后续训练异常检测模型的样本。
仅用标准库，不引入额外依赖。
"""

import argparse
import csv
import json
import time
import urllib.request
from pathlib import Path


def fetch_state(base_url):
    with urllib.request.urlopen(base_url + "/state", timeout=2) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description="采集 /state 传感器数据为 CSV")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="仿真服务地址")
    parser.add_argument("--out", default="data/sensor_window.csv", help="输出 CSV 路径")
    parser.add_argument("--seconds", type=float, default=60.0, help="采集时长（秒）")
    parser.add_argument("--interval", type=float, default=0.5, help="轮询间隔（秒）")
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + args.seconds
    rows = 0
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time", "front", "left", "right", "back", "touch", "anomaly_label"])
        while time.time() < deadline:
            try:
                sensors = fetch_state(args.url)["sensors"]
            except Exception as err:  # noqa: BLE001 - 采集脚本对网络错误要容错
                print(f"读取失败：{err}（请确认服务已启动）")
                time.sleep(args.interval)
                continue
            writer.writerow([
                time.strftime("%H:%M:%S"),
                sensors.get("front", ""),
                sensors.get("left", ""),
                sensors.get("right", ""),
                sensors.get("back", ""),
                int(bool(sensors.get("touch"))),
                sensors.get("anomaly_label", ""),
            ])
            rows += 1
            time.sleep(args.interval)
    print(f"完成：共 {rows} 帧写入 {out}")


if __name__ == "__main__":
    main()
