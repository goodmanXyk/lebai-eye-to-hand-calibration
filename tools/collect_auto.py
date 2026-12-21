# -*- coding: utf-8 -*-
"""
collect_auto.py -- 自动采集手眼标定样本（慢速、逐个、带检测检查）

和 handeye_calib.py collect 的区别：那个要你手动摆姿态按回车，这个按预设序列自动走。
采集格式完全一致（data/handeye/samples/NNN/{color.png, robot.json}），solve 直接能用。

用法：
    python tools/collect_auto.py --ip 192.168.10.89 --dry-run   # 只打印计划，机械臂不动
    python tools/collect_auto.py --ip 192.168.10.89 --go        # 真跑（手放急停上）

姿态序列共 25 组：前 8 组「法兰位置不变、只转姿态」（参考 B 站那套做法），
                  中间 8 组「平移 + 转」，最后 9 组「带 Z 向平移 + 转」。
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import lebai_sdk                                            # noqa: E402
from transforms import (T_from_Rt, invT, rot_err_deg,        # noqa: E402
                        trans_err_mm, euler_from_R)

DATA = os.path.join(ROOT, "data", "handeye")

# ---- 标定板（与现有 140×140 板一致）
SQUARES, SQUARE_M, MARKER_M, DICT = (5, 5), 0.028, 0.021, "DICT_5X5_100"

# ---- 16 组姿态：(rx, ry, rz) 绕基座轴转多少度, (dx, dy, dz) 平移多少 mm
POSE_PLAN = [
    # ===== ① 变量1: 位置不变只转姿态 (8 组, 全部在第一轮验证过的 ≤18° 安全范围内) =====
    (18.0, 0.0, 0.0, 0, 0, 0),
    (-18.0, 0.0, 0.0, 0, 0, 0),
    (0.0, 18.0, 0.0, 0, 0, 0),
    (0.0, -18.0, 0.0, 0, 0, 0),
    (0.0, 0.0, 22.0, 0, 0, 0),
    (0.0, 0.0, -22.0, 0, 0, 0),
    (14.0, 14.0, 0.0, 0, 0, 0),
    (-14.0, -14.0, 0.0, 0, 0, 0),
    # ===== ② 平移X/Y + 转动 (8 组) =====
    (12.0, 0.0, 14.0, 45, 0, 0),
    (-12.0, 0.0, -14.0, -45, 0, 0),
    (0.0, 12.0, 14.0, 0, 45, 0),
    (0.0, -12.0, -14.0, 0, -45, 0),
    (12.0, 12.0, 0.0, 35, 35, 0),
    (-12.0, -12.0, 0.0, -35, -35, 0),
    (0.0, 0.0, 18.0, 40, 0, 0),
    (0.0, 0.0, -18.0, -40, 0, 0),
    # ===== ③ 平移Z + 转动 (9 组, 新增维度) =====
    (10.0, 0.0, 10.0, 0, 0, 35),
    (-10.0, 0.0, -10.0, 0, 0, -35),
    (0.0, 10.0, 10.0, 0, 0, 30),
    (0.0, -10.0, -10.0, 0, 0, -30),
    (0.0, 0.0, 20.0, 40, 0, 25),
    (0.0, 0.0, -20.0, -40, 0, -25),
    (8.0, 8.0, 0.0, 30, 30, 20),
    (-8.0, -8.0, 0.0, -30, -30, -20),
    (0.0, 0.0, 8.0, 30, -30, 15),
]

SAFE_Z = (120.0, 750.0)        # 法兰 z 允许范围 mm
SAFE_XY = 550.0                # 法兰 |x|,|y| 上限 mm
MAX_STEP = 200.0               # 单步位移上限 mm


def Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def make_targets(T0):
    """T0 = 当前法兰位姿。返回 [(name, T_flange_target), ...]"""
    out = []
    R0, p0 = T0[:3, :3], T0[:3, 3]
    for i, (rx, ry, rz, dx, dy, dz) in enumerate(POSE_PLAN):
        Rd = Rz(np.deg2rad(rz)) @ Ry(np.deg2rad(ry)) @ Rx(np.deg2rad(rx))
        # 绕当前点转（位置不动）+ 可选平移
        out.append((f"{i:02d}", T_from_Rt(Rd @ R0, p0 + np.array([dx, dy, dz]) / 1000.0)))
    return out


def check_safe(T, T_prev):
    p = T[:3, 3] * 1000.0
    if not (SAFE_Z[0] <= p[2] <= SAFE_Z[1]):
        return False, f"z={p[2]:.0f}mm 超出 {SAFE_Z}"
    if abs(p[0]) > SAFE_XY or abs(p[1]) > SAFE_XY:
        return False, f"xy=({p[0]:.0f},{p[1]:.0f}) 超出 ±{SAFE_XY}"
    d = trans_err_mm(T, T_prev)
    if d > MAX_STEP:
        return False, f"单步 {d:.0f}mm 超过 {MAX_STEP}"
    return True, ""


def make_board():
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT))
    b = cv2.aruco.CharucoBoard(SQUARES, SQUARE_M, MARKER_M, d)
    return b, cv2.aruco.CharucoDetector(b)


def detect(gray, K, dist, board, det):
    ch_c, ch_i, _, _ = det.detectBoard(gray)
    if ch_i is None or len(ch_i) < 8:
        return None, (0 if ch_i is None else len(ch_i)), None
    obj, img = board.matchImagePoints(ch_c, ch_i)
    obj = np.asarray(obj, np.float64).reshape(-1, 1, 3)
    img = np.asarray(img, np.float64).reshape(-1, 1, 2)
    ok, rv, tv = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None, len(ch_i), None
    pr, _ = cv2.projectPoints(obj, rv, tv, K, dist)
    e = np.linalg.norm(pr.reshape(-1, 2) - img.reshape(-1, 2), axis=1)
    R, _ = cv2.Rodrigues(rv)
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = tv.reshape(3)
    return T, len(ch_i), float(np.sqrt((e ** 2).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="192.168.10.89")
    ap.add_argument("--dry-run", action="store_true", help="只打印计划，不动机械臂")
    ap.add_argument("--go", action="store_true", help="真跑")
    ap.add_argument("--speed", type=float, default=0.50, help="速度系数(越小越慢)")
    ap.add_argument("--settle", type=float, default=2.0, help="到位后等几秒再拍")
    ap.add_argument("--only", type=int, default=0, help="只跑前 N 组(0=全部)，用于试跑")
    args = ap.parse_args()
    if not args.dry_run and not args.go:
        print("要么 --dry-run 看计划，要么 --go 真跑"); return

    import pyrealsense2 as rs
    lebai_sdk.init()
    try:
        import nest_asyncio
        nest_asyncio.apply()
    except ImportError:
        pass
    rob = lebai_sdk.connect(args.ip, False)
    print("机器人:", "已连接" if rob.is_connected() else "未连接", " 状态:", rob.get_robot_state())

    kd = rob.get_kin_data()
    fl, tp = kd["actual_flange_pose"], kd["actual_tcp_pose"]
    T_f = np.eye(4); T_f[:3, :3] = np.array(Rz(fl["rz"]) @ Ry(fl["ry"]) @ Rx(fl["rx"]))
    T_f[:3, 3] = [fl["x"], fl["y"], fl["z"]]
    T_t = np.eye(4); T_t[:3, :3] = np.array(Rz(tp["rz"]) @ Ry(tp["ry"]) @ Rx(tp["rx"]))
    T_t[:3, 3] = [tp["x"], tp["y"], tp["z"]]
    T_ft = invT(T_f) @ T_t                       # TCP 在法兰下
    print(f"法兰: ({fl['x']*1000:.1f}, {fl['y']*1000:.1f}, {fl['z']*1000:.1f}) mm")
    print(f"TCP 相对法兰平移 {np.round(T_ft[:3,3]*1000,1)} mm")

    targets = make_targets(T_f)                  # 以当前法兰位姿为基准
    if args.only > 0:
        targets = targets[:args.only]
    print(f"\n计划 {len(targets)} 组（以当前法兰位姿为基准）:")
    print(f"{'#':>3} {'法兰目标(mm)':>26} {'相对基准位移':>10} {'转角':>7}  安全")
    ok_all = True
    prev = T_f
    for name, T in targets:
        ok, why = check_safe(T, prev)
        ok_all &= ok
        print(f"{name:>3} ({T[0,3]*1000:7.1f},{T[1,3]*1000:7.1f},{T[2,3]*1000:7.1f})"
              f" {trans_err_mm(T, T_f):9.1f}mm {rot_err_deg(T, T_f):6.1f}°  {'OK' if ok else why}")
        prev = T
    if not ok_all:
        print("\n有姿态没通过安全检查，先别动"); return

    if args.dry_run:
        print("\n[dry-run] 机械臂不会动。确认没问题后加 --go 真跑。")
        return

    # ---------------- 真跑 ----------------
    os.makedirs(DATA, exist_ok=True)
    sdir = os.path.join(DATA, "samples")
    if os.path.isdir(sdir):
        import shutil
        shutil.rmtree(sdir)
        print("已清空旧的 samples 目录")
    os.makedirs(sdir, exist_ok=True)

    cfg = rs.config(); cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    pipe = rs.pipeline(); prof = pipe.start(cfg)
    intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], np.float64)
    dist = np.array(intr.coeffs, np.float64)
    json.dump({"fx": intr.fx, "fy": intr.fy, "cx": intr.ppx, "cy": intr.ppy,
               "dist": [float(x) for x in dist], "width": intr.width, "height": intr.height},
              open(os.path.join(DATA, "intrinsics.json"), "w"), indent=2)
    for _ in range(25):
        pipe.wait_for_frames()
    board, det = make_board()

    rows = []
    T_home = T_f
    try:
        for i, (name, T_fl_t) in enumerate(targets):
            T_tcp_t = T_fl_t @ T_ft
            pose = {"x": T_tcp_t[0, 3], "y": T_tcp_t[1, 3], "z": T_tcp_t[2, 3]}
            # 用我们自己的 ZYX 反解欧拉角
            rx, ry, rz = euler_from_R(T_tcp_t[:3, :3])
            pose.update({"rx": rx, "ry": ry, "rz": rz})
            print(f"\n[{i+1}/{len(targets)}] 移动到 {name} ...", flush=True)
            mid = rob.movel(pose, 0.50, args.speed, 0, 0)
            rob.wait_move(mid)
            time.sleep(args.settle)                     # 等停稳，别拍到振动
            kd = rob.get_kin_data()
            fl_now = kd["actual_flange_pose"]
            for _ in range(3):
                pipe.wait_for_frames()
            color = np.asanyarray(pipe.wait_for_frames().get_color_frame().get_data()).copy()
            T_cam_board, ncorner, rms = detect(cv2.cvtColor(color, cv2.COLOR_BGR2GRAY), K, dist, board, det)
            if ncorner < 14:                      # 拍得不好就再拍一次
                time.sleep(0.6)
                for _ in range(3):
                    pipe.wait_for_frames()
                c2 = np.asanyarray(pipe.wait_for_frames().get_color_frame().get_data()).copy()
                T2, n2, r2 = detect(cv2.cvtColor(c2, cv2.COLOR_BGR2GRAY), K, dist, board, det)
                if n2 > ncorner:
                    color, T_cam_board, ncorner, rms = c2, T2, n2, r2
            good = T_cam_board is not None
            print(f"    corners={ncorner}/16  rms={'%.3f' % rms if rms else '-'}px  "
                  f"板距相机={np.linalg.norm(T_cam_board[:3,3])*1000:.0f}mm" if good
                  else f"    检测失败 corners={ncorner}/16  <<< 这一组作废")
            if good:
                d = os.path.join(sdir, name)
                os.makedirs(d, exist_ok=True)
                cv2.imwrite(os.path.join(d, "color.png"), color)
                json.dump({"flange": fl_now, "rms_px": rms, "n_corners": ncorner},
                          open(os.path.join(d, "robot.json"), "w"), indent=2, ensure_ascii=False)
            rows.append((name, ncorner, rms, good))
    except KeyboardInterrupt:
        print("\n!! 收到 Ctrl+C，立即停止运动")
        rob.stop_move()
        raise
    finally:
        pipe.stop()

    # 采完回到起始姿态，别把机械臂留在怪姿势上
    try:
        Th = T_home @ T_ft
        rx, ry, rz = euler_from_R(Th[:3, :3])
        print("\n回到起始姿态...")
        mid = rob.movel({"x": Th[0,3], "y": Th[1,3], "z": Th[2,3],
                         "rx": rx, "ry": ry, "rz": rz}, 0.30, args.speed, 0, 0)
        rob.wait_move(mid)
        print("已回位")
    except Exception as e:
        print("回位失败(不影响数据):", e)

    good_n = sum(1 for r in rows if r[3])
    print(f"\n===== 采集完成: {good_n}/{len(rows)} 组有效 =====")
    print("下一步:  python tools/handeye_calib.py solve")


if __name__ == "__main__":
    main()
