# -*- coding: utf-8 -*-
"""
verify_centers.py -- 物理验证手眼精度：让机械臂依次走到每个 ArUco 码的中心正上方

用途（你描述的验证方法）：
    把标定板从末端拆下来平放在桌面上 -> 相机识别 -> 用 T_base_cam 把每个码中心
    换算到机器人基座系 -> 机械臂依次走到每个中心正上方悬停 -> 肉眼/直尺看偏多少

用法：
    python tools/verify_centers.py --dry-run          # 只算目标点，机械臂不动（先跑这个！）
    python tools/verify_centers.py --go               # 真走（手放急停上）
    python tools/verify_centers.py --go --height 60   # 指定悬停高度(mm)

参考点：默认用 TCP（--ref tcp），也就是装好夹爪后的指尖；本项目 TCP = 法兰沿 Z 外伸
        174 mm、无旋转（2026-12-14 机器人实测，旧文档写的 200 mm 是旧配置）。没装夹爪时用
        --ref flange 改成用法兰端面中心。

现场修正：标定矩阵在特定工作高度上可能有 1~2 mm 的系统性平移偏差，用文件顶部的
          T_BASE_CAM_TRIM_MM 补（--trim 可临时覆盖）。改完再走一遍，眼睛看到对准为止。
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

import lebai_sdk                                             # noqa: E402
from transforms import (T_from_pose_dict, invT, T_from_Rt,    # noqa: E402
                        pose_dict_from_T, euler_from_R, trans_err_mm)

DATA = os.path.join(ROOT, "data", "handeye")
CALIB_JSON = os.path.join(ROOT, "calibration", "handeye.json")

# 现场修正项：标定结果在工作台面高度上存在系统性平移偏差（12 个码中心全部同向偏）。
# 在**基座坐标系**下对 T_base_cam 左乘平移。改这里不用重标定，改完重跑本脚本走点，
# 用眼睛看是否对准，迭代到满意为止。命令行 --trim 可临时覆盖。
T_BASE_CAM_TRIM_MM = [5.0, 5.0, 0.0]

DICT = "DICT_5X5_100"
SQUARES, SQUARE_M, MARKER_M = (5, 5), 0.028, 0.021


def load_base_cam(trim_mm=None):
    """读 calibration/handeye.json，再叠加现场修正量

    没有标定结果就直接报错，不要静默用一组来路不明的矩阵去动机器人。
    """
    if not os.path.isfile(CALIB_JSON):
        raise FileNotFoundError(
            f"找不到标定结果: {CALIB_JSON}\n"
            f"先跑 handeye_calib.py solve + refine_handeye.py 生成标定结果")
    with open(CALIB_JSON, encoding="utf-8") as f:
        T = np.array(json.load(f)["matrix"], dtype=float)
    if T.shape != (4, 4):
        raise ValueError(f"{CALIB_JSON} 里的 matrix 不是 4x4，shape={T.shape}")
    d = np.asarray(T_BASE_CAM_TRIM_MM if trim_mm is None else trim_mm, dtype=float) / 1000.0
    if np.any(d):
        Ttrim = np.eye(4)
        Ttrim[:3, 3] = d
        T = Ttrim @ T
    return T


def make_board():
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT))
    b = cv2.aruco.CharucoBoard(SQUARES, SQUARE_M, MARKER_M, d)
    return b, cv2.aruco.CharucoDetector(b)


def grab(pipe):
    for _ in range(25):
        pipe.wait_for_frames()
    return np.asanyarray(pipe.wait_for_frames().get_color_frame().get_data()).copy()


def detect_marker_centers(gray, board, det, K, dist, T_cam_board):
    """返回 [(marker_id, 板系下的码中心), ...]
    做法: 把每个码的 4 个图像角点沿视线反投影到板平面(z=0)，取平均 —— 不做任何布局假设
    """
    ch_c, ch_i, mk_c, mk_i = det.detectBoard(gray)
    if mk_i is None or mk_c is None:
        return [], (0 if ch_i is None else len(ch_i))
    Kinv = np.linalg.inv(K)
    T_bc = invT(T_cam_board)
    o_b = T_bc[:3, 3]
    R_bc = T_bc[:3, :3]
    out = []
    for mid, corners in zip(mk_i.flatten(), mk_c):
        pts = []
        for u in np.asarray(corners, np.float64).reshape(-1, 2):
            d = Kinv @ np.array([u[0], u[1], 1.0])
            d_b = R_bc @ (d / np.linalg.norm(d))
            if abs(d_b[2]) < 1e-9:
                continue
            t = -o_b[2] / d_b[2]
            if t <= 0:
                continue
            pts.append(o_b + t * d_b)
        if len(pts) == 4:
            out.append((int(mid), np.mean(pts, axis=0)))
    return out, (0 if ch_i is None else len(ch_i))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="192.168.10.89")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--ref", choices=("tcp", "flange"), default="tcp",
                    help="用哪个点去对码中心: tcp=夹爪末端(默认), flange=法兰端面")
    ap.add_argument("--height", type=float, default=30.0, help="目标点在码中心上方多少 mm")
    ap.add_argument("--min-z", type=float, default=3.0, help="目标点 z 安全下限 mm")
    ap.add_argument("--trim", default=None,
                    help="临时覆盖修正项，格式 'dx,dy,dz' 单位 mm，例如 '10,-10,0'")
    ap.add_argument("--yaw", action="store_true",
                    help="让夹爪绕工具 Z 轴转到与标定板/码方向对齐（验证角度精度）")
    ap.add_argument("--yaw-offset", type=float, default=0.0,
                    help="对码方向额外加的角度(度)，用于找夹爪安装方向补偿")
    ap.add_argument("--no-park", action="store_true",
                    help="拍照前不把机械臂挪开（默认会先挪开，否则手臂挡住板子会漏检码）")
    args = ap.parse_args()
    if not args.dry_run and not args.go:
        print("要么 --dry-run，要么 --go"); return

    trim = [float(v) for v in args.trim.split(",")] if args.trim else T_BASE_CAM_TRIM_MM
    X = load_base_cam(trim)
    print("T_base_cam 相机位置:", np.round(X[:3, 3] * 1000, 1), "mm",
          f"  基座系修正 = {list(np.round(trim, 2))} mm")

    import pyrealsense2 as rs
    lebai_sdk.init()
    try:
        import nest_asyncio; nest_asyncio.apply()
    except ImportError:
        pass
    rob = lebai_sdk.connect(args.ip, False)
    kd = rob.get_kin_data()
    fl, tp = kd["actual_flange_pose"], kd["actual_tcp_pose"]
    T_f = T_from_pose_dict(fl)
    T_tcp = T_from_pose_dict(tp)
    T_ft = invT(T_f) @ T_tcp
    if args.ref == "tcp":
        R_ref = T_tcp[:3, :3].copy()                # 夹爪末端(TCP)保持当前朝向
    else:
        R_ref = T_f[:3, :3].copy()                  # 法兰端面保持当前朝向
    print(f"参考点: {'TCP(夹爪末端)' if args.ref == 'tcp' else '法兰端面'}")
    print(f"当前法兰: ({fl['x']*1000:.1f}, {fl['y']*1000:.1f}, {fl['z']*1000:.1f}) mm")
    print(f"当前 TCP : ({tp['x']*1000:.1f}, {tp['y']*1000:.1f}, {tp['z']*1000:.1f}) mm")

    # 拍照前先把机械臂挪开，否则手臂会挡住板子导致漏检
    if not args.no_park:
        print("先把机械臂挪到停放位 (远离板子) 再拍照...")
        T_park = T_from_Rt(R_ref, np.array([-45.0, -250.0, 600.0]) / 1000.0)
        if args.ref == "flange":
            T_park = T_park @ T_ft
        m = rob.movel(pose_dict_from_T(T_park), 0.5, 0.5, 0, 0)
        rob.wait_move(m)
        time.sleep(0.5)

    cfg = rs.config(); cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    pipe = rs.pipeline(); prof = pipe.start(cfg)
    intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], np.float64)
    dist = np.array(intr.coeffs, np.float64)
    board, det = make_board()
    try:
        color = grab(pipe)
    finally:
        pipe.stop()
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)

    # ---- 1) 检测板子，求 T_cam_board
    ch_c, ch_i, mk_c, mk_i = det.detectBoard(gray)
    n_ch = 0 if ch_i is None else len(ch_i)
    n_mk = 0 if mk_i is None else len(mk_i)
    print(f"\n检测: 码 {n_mk}/12, 内角点 {n_ch}/16")
    if n_ch < 8:
        print("!! 检不到板子。板子在桌面时离相机约 900mm，码会很小(模块~4px)。")
        print("   建议: 把板子垫高 200~300mm 再测，或换个角度让板子更靠近相机。")
        return
    obj, imgp = board.matchImagePoints(ch_c, ch_i)
    ok, rv, tv = cv2.solvePnP(np.asarray(obj, np.float64).reshape(-1, 1, 3),
                              np.asarray(imgp, np.float64).reshape(-1, 1, 2),
                              K, dist, flags=cv2.SOLVEPNP_IPPE)
    R, _ = cv2.Rodrigues(rv)
    T_cam_board = np.eye(4); T_cam_board[:3, :3] = R; T_cam_board[:3, 3] = tv.reshape(3)
    pr, _ = cv2.projectPoints(np.asarray(obj, np.float64).reshape(-1, 1, 3), rv, tv, K, dist)
    rms = float(np.sqrt(np.mean((pr.reshape(-1, 2) - np.asarray(imgp).reshape(-1, 2)) ** 2)))
    print(f"     板距相机 {np.linalg.norm(tv)*1000:.0f} mm   PnP RMS {rms:.3f} px")

    centers, _ = detect_marker_centers(gray, board, det, K, dist, T_cam_board)
    if not centers:
        print("!! 没解出码中心"); return
    print(f"     解出 {len(centers)} 个码中心")

    # ---- 2) 换算到基座系
    T_base_board = X @ T_cam_board
    # 板子(也就是每个码)的 X 轴方向，投影到水平面 —— 角度对齐用
    _zax = np.array([0.0, 0.0, -1.0])
    _bx = T_base_board[:3, 0].copy()
    _bx = _bx - (_bx @ _zax) * _zax
    board_yaw_deg = float(np.degrees(np.arctan2(_bx[1], _bx[0])))
    print(f"     标定板在基座系里的朝向: {board_yaw_deg:+.2f}° (绕 Z)")
    rows = []
    for mid, p_board in sorted(centers):
        p_board4 = np.array([p_board[0], p_board[1], p_board[2], 1.0])
        p_base = (X @ T_cam_board @ p_board4)[:3]
        tgt = p_base.copy(); tgt[2] += args.height / 1000.0
        rows.append((mid, p_base, tgt))

    print(f"\n{'ID':>3} {'码中心在基座系 (mm)':>30} {'目标点(上方{:.0f}mm)'.format(args.height):>30}  安全")
    bad = 0
    for mid, p_base, tgt in rows:
        okz = tgt[2] * 1000 >= args.min_z
        okxy = abs(tgt[0]) < 600 and abs(tgt[1]) < 600
        safe = okz and okxy
        bad += 0 if safe else 1
        print(f"{mid:>3} ({p_base[0]*1000:7.1f},{p_base[1]*1000:7.1f},{p_base[2]*1000:6.1f})"
              f" ({tgt[0]*1000:8.1f},{tgt[1]*1000:8.1f},{tgt[2]*1000:7.1f})"
              f"  {'OK' if safe else '超出安全范围! z<%.0f' % args.min_z}")
    if bad:
        print(f"\n有 {bad} 个目标点不安全，先别动"); return

    if args.dry_run:
        print("\n[dry-run] 机械臂不会动。确认这些点合理后加 --go。")
        return

    # ---- 3) 真走
    print("\n开始逐个走点（每个点停 2 秒，方便你看/量）")
    T_home = T_tcp                                  # 当前 TCP 位姿，走完回到这里
    vdir = os.path.join(DATA, "verify"); os.makedirs(vdir, exist_ok=True)
    pipe2 = rs.pipeline(); pipe2.start(cfg)
    for _ in range(15):
        pipe2.wait_for_frames()
    try:
        for i, (mid, p_base, tgt) in enumerate(rows):
            T_cmd = T_from_Rt(R_ref, tgt)
            if args.yaw:                            # 角度对齐: 工具 X 对准板的 X
                th = np.deg2rad(board_yaw_deg + args.yaw_offset)
                # 平行夹爪绕 Z 转 180° 是完全等价的 -> 选离当前朝向最近的那个解，
                # 避免机械臂白转半圈
                cx = R_ref[:, 0].copy()
                cx = cx - (cx @ _zax) * _zax
                th_cur = float(np.arctan2(cx[1], cx[0]))
                best, bestd = th, 9.9
                for cand in (th, th + np.pi):
                    d = (cand - th_cur + np.pi) % (2 * np.pi) - np.pi
                    if abs(d) < abs(bestd):
                        best, bestd = cand, d
                if i == 0:
                    print(f"     角度对齐: 板朝向 {board_yaw_deg:+.2f}°，"
                          f"选解 {np.degrees(best):+.2f}° (相对当前工具朝向转 {np.degrees(bestd):+.1f}°)")
                bx = np.array([np.cos(best), np.sin(best), 0.0])
                R_yaw = np.column_stack([bx, np.cross(_zax, bx), _zax])
                T_cmd = T_from_Rt(R_yaw, tgt)
            if args.ref == "flange":                # 法兰模式: 换算成 TCP 指令
                T_cmd = T_cmd @ T_ft
            pose = pose_dict_from_T(T_cmd)
            print(f"  [{i+1}/{len(rows)}] ID={mid} -> ({tgt[0]*1000:.0f},{tgt[1]*1000:.0f},{tgt[2]*1000:.0f}) mm", flush=True)
            mid_m = rob.movel(pose, 0.5, 0.5, 0, 0)
            rob.wait_move(mid_m)
            time.sleep(1.2)
            for _ in range(3):
                pipe2.wait_for_frames()
            shot = np.asanyarray(pipe2.wait_for_frames().get_color_frame().get_data()).copy()
            cv2.imwrite(os.path.join(vdir, f"id{mid:02d}.png"), shot)
            time.sleep(0.8)
    except KeyboardInterrupt:
        print("\n!! 中断，停止运动"); rob.stop_move(); raise
    finally:
        try:
            pipe2.stop()
        except Exception:
            pass
        try:
            pose = pose_dict_from_T(T_home)
            print("\n回位...")
            m = rob.movel(pose, 0.5, 0.5, 0, 0); rob.wait_move(m)
            print("已回位")
        except Exception as e:
            print("回位失败:", e)

    json.dump({"markers": [{"id": int(mid), "base_mm": (p_base * 1000).tolist(),
                            "target_mm": (tgt * 1000).tolist()} for mid, p_base, tgt in rows],
               "height_mm": args.height},
              open(os.path.join(DATA, "verify_centers.json"), "w"), indent=2)
    print(f"\n走点记录已存 data/handeye/verify_centers.json")


if __name__ == "__main__":
    main()
