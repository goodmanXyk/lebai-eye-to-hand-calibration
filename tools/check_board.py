# -*- coding: utf-8 -*-
"""
check_board.py -- 打印出来的 ChArUco 板「成像质量自检」

用途: 3D 打印（或打印纸）做好标定板之后、正式标定之前，先拍 10~20 张不同角度/距离的
      照片，看棋盘内角点能不能稳定检出、重投影误差有多大。
      重投影 RMS 是「板子几何准不准 + 图案对比度够不够」最直接的体检指标。

        RMS < 0.4 px    很好
        0.4 ~ 0.6 px    可用
        0.6 ~ 1.0 px    勉强，标定误差会被带大
        > 1.0 px        别用，先查反光 / 色块缝隙 / 板面不平

用法 (在装了 pyrealsense2 + opencv 的环境里):
    python check_board.py                 # 从相机采 12 张自动评估
    python check_board.py --n 20
    python check_board.py --dir data/x    # 评估已存好的图 (同时会尝试读 intrinsics.json)

输出: ../data/board_check/ 下存标注图和 summary.txt
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# ---- 标定板参数（与 hardware/ 的 STL、make_charuco_board.py 里的常数保持一致）
SQUARES = (5, 5)      # 5x5 -> 12 个 ArUco 码, 16 个内角点 (满额)
SQUARE_M = 0.028
MARKER_M = 0.021
DICT = cv2.aruco.DICT_5X5_100


def make_detector():
    d = cv2.aruco.getPredefinedDictionary(DICT)
    board = cv2.aruco.CharucoBoard(SQUARES, SQUARE_M, MARKER_M, d)
    det = cv2.aruco.CharucoDetector(board)
    obj_all = board.getChessboardCorners()          # (N,3) board 坐标(米)
    return board, det, obj_all


def eval_one(gray, det, obj_all, K, dist):
    ch_c, ch_i, mk_c, mk_i = det.detectBoard(gray)
    n_mk = 0 if mk_i is None else len(mk_i)
    n_ch = 0 if ch_i is None else len(ch_i)
    if n_ch < 6:
        return dict(n_mk=n_mk, n_ch=n_ch, rms=None, dist=None, tilt=None)
    idx = ch_i.flatten()
    obj = obj_all[idx].astype(np.float64).reshape(-1, 1, 3)
    img_pts = ch_c.reshape(-1, 1, 2).astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, img_pts, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return dict(n_mk=n_mk, n_ch=n_ch, rms=None, dist=None, tilt=None)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    err = np.linalg.norm(proj.reshape(-1, 2) - img_pts.reshape(-1, 2), axis=1)
    rms = float(np.sqrt(np.mean(err ** 2)))
    R, _ = cv2.Rodrigues(rvec)
    # 板法线与相机光轴夹角 (0=正对)
    z_axis = R[:, 2]
    tilt = float(np.degrees(np.arccos(np.clip(abs(z_axis[2]), -1, 1))))
    return dict(n_mk=n_mk, n_ch=n_ch, rms=rms, dist=float(np.linalg.norm(tvec)),
                tilt=tilt, ch_c=ch_c, ch_i=ch_i)


def grab_camera(n, manual=False):
    import pyrealsense2 as rs
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    pipe = rs.pipeline()
    prof = pipe.start(cfg)
    intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], np.float64)
    dist = np.array(intr.coeffs, np.float64)
    frames = []
    try:
        for _ in range(20):
            pipe.wait_for_frames()
        for i in range(n):
            if manual:
                input(f"  [姿态 {i+1}/{n}] 把机械臂/板子摆好后按回车采集...")
            f = pipe.wait_for_frames()
            frames.append(np.asanyarray(f.get_color_frame().get_data()).copy())
            if not manual:
                print(f"  capture {i+1}/{n}  (移动一下姿态, 保持静止)")
                time.sleep(0.9)
    finally:
        pipe.stop()
    return frames, K, dist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--dir", type=str, default=None, help="改为评估已有图片目录")
    ap.add_argument("--manual", action="store_true", help="每帧按回车再采集（适合手摆姿态/用示教模式拖机械臂）")
    args = ap.parse_args()

    out_dir = os.path.join(ROOT, "data", "board_check")
    os.makedirs(out_dir, exist_ok=True)
    board, det, obj_all = make_detector()

    if args.dir:
        ipath = os.path.join(args.dir, "intrinsics.json")
        if not os.path.exists(ipath):
            print("缺少 intrinsics.json (需含 fx,fy,cx,cy,[dist]) —— 先跑一次相机模式会自动生成")
            sys.exit(1)
        d = json.load(open(ipath))
        K = np.array([[d["fx"], 0, d["cx"]], [0, d["fy"], d["cy"]], [0, 0, 1]], np.float64)
        dist = np.array(d.get("dist", [0, 0, 0, 0, 0]), np.float64)
        files = sorted(glob.glob(os.path.join(args.dir, "*.png")) +
                       glob.glob(os.path.join(args.dir, "*.jpg")))
        frames = [(os.path.basename(f), cv2.imread(f)) for f in files]
    else:
        frames_raw, K, dist = grab_camera(args.n, args.manual)
        frames = [(f"cam{i:02d}", f) for i, f in enumerate(frames_raw)]
        json.dump({"fx": float(K[0, 0]), "fy": float(K[1, 1]), "cx": float(K[0, 2]),
                   "cy": float(K[1, 2]), "dist": [float(x) for x in dist],
                   "width": 1280, "height": 720},
                  open(os.path.join(out_dir, "intrinsics.json"), "w"), indent=2)

    rows, rms_list = [], []
    for name, bgr in frames:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        r = eval_one(gray, det, obj_all, K, dist)
        rows.append((name, r))
        if r["rms"] is not None:
            rms_list.append(r["rms"])
        msg = f"{name:10s} markers={r['n_mk']:2d}/12 corners={r['n_ch']:2d}/16"
        if r["rms"] is not None:
            msg += f"  rms={r['rms']:.3f}px  z={r['dist']*1000:.0f}mm  tilt={r['tilt']:.0f}deg"
        print(msg)
        if r.get("ch_i") is not None:
            try:
                vis = bgr.copy()
                c = np.asarray(r["ch_c"], np.float64).reshape(-1, 1, 2)
                i = np.asarray(r["ch_i"], np.int32).reshape(-1, 1)
                cv2.aruco.drawDetectedCornersCharuco(vis, c, i, (0, 255, 0))
                cv2.imwrite(os.path.join(out_dir, f"{name}_detected.png"), vis)
            except Exception as e:
                print(f"    (标注图绘制失败, 不影响数值: {e})")

    print("\n-------------------- SUMMARY --------------------")
    if not rms_list:
        print("一张都没检出！检查: 是否对着板、板是否在视野内、曝光是否过曝/过暗")
        sys.exit(2)
    rms = np.array(rms_list)
    med = float(np.median(rms))
    nc = np.median([r["n_ch"] for _, r in rows if r["rms"] is not None])
    print(f"有效帧     {len(rms_list)}/{len(frames)}")
    print(f"内角点(中位) {nc:.0f}")
    print(f"重投影 RMS  中位 {med:.3f} px   最大 {rms.max():.3f} px")
    if med < 0.4:
        verdict = "很好 —— 板子几何和对比度都没问题, 直接开始标定"
    elif med < 0.6:
        verdict = "可用 —— 继续标定, 但注意排除个别 RMS 大的帧"
    elif med < 1.0:
        verdict = "勉强 —— 先查反光/色块缝隙/板面平整度, 再考虑标定"
    else:
        verdict = "不合格 —— 不要用于标定。优先怀疑: 哑光不够反光、两色之间有缝、板面翘曲"
    print("结论:      " + verdict)
    with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(f"frames={len(rms_list)}/{len(frames)} corners_med={nc:.0f}\n"
                f"rms_med={med:.3f}px rms_max={rms.max():.3f}px\nverdict={verdict}\n")
    print("结果目录:", out_dir)


if __name__ == "__main__":
    main()
