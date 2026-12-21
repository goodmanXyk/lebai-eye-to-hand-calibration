# -*- coding: utf-8 -*-
"""
handeye_calib.py -- 眼在手外(eye-to-hand)手眼标定工具: 采样本 / 解算 / 可视化诊断
                     参考 B 站「阿凯爱玩机器人: 机械臂手眼标定(眼在手外)–法奥FR3」的做法
                     (Tsai 法; 腕关节位置不变只调姿态; 用可视化工具排查问题)

无需 ROS。Python + pyrealsense2 + OpenCV + lebai-sdk。

子命令:
    python handeye_calib.py selftest           # 合成数据自检(不需要任何硬件!) 先跑这个
    python handeye_calib.py probe --ip X.X.X.X # 30 秒验证相机+机械臂链路
    python handeye_calib.py collect            # 采样本: 相机拍照 + 读机械臂法兰位姿
    python handeye_calib.py solve              # 解算 T_base_cam + 生成诊断图

物理验证（让机械臂真的走到码中心）用 tools/verify_centers.py。

数学: 眼在手外
    T_base_flange(i) * T_flange_board = T_base_cam * T_cam_board(i)
    未知 X = T_base_cam; 令 M = A_j A_i^-1, N = B_j B_i^-1, 则 M X = X N  (AX=XB)
    用一个固定的 X 拟合全部样本; 再统计「残留」找坏样本。

关键诊断(比单纯看 AX=XB 残差更直观):
    T_flange_board(i) = inv(T_base_flange(i)) * T_base_cam * T_cam_board(i)
    它必须与 i 无关(板子是刚装在法兰上的)。所有样本算出来的这个矩阵如果散开,
    说明: 样本有误 / 板子松动 / 相机动了。散度就是标定误差的直接来源。
"""
import argparse
import itertools
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data", "handeye")

# ----------------------------------------------------------------- 标定板参数
BOARD_CFG = {
    # ChArUco (推荐): v2/v3 打印件
    "kind": "charuco",
    "squares": (5, 5),
    "square_m": 0.028,
    "marker_m": 0.021,
    "dict": "DICT_5X5_100",
    # 单 ArUco (兼容视频里那种单码板; 精度较差)
    "single_id": 0,
    "single_marker_m": 0.09,
}


# ----------------------------------------------------------------- 刚体变换
def T_from_Rt(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t).reshape(3)
    return T


def invT(T):
    R, t = T[:3, :3], T[:3, 3]
    return T_from_Rt(R.T, -R.T @ t)


def T_to_rt(T):
    rvec, _ = cv2.Rodrigues(T[:3, :3])
    return rvec.reshape(3), T[:3, 3].reshape(3)


def rot_angle_deg(Ra, Rb):
    """两个旋转矩阵之间的夹角(度)"""
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


# ----------------------------------------------------------------- 欧拉角顺序
def _Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


EULER_ORDERS = ["XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"]   # 6 种乘积顺序


def R_from_euler(rx, ry, rz, order):
    m = {"X": _Rx(rx), "Y": _Ry(ry), "Z": _Rz(rz)}
    R = np.eye(3)
    for ax in order:
        R = R @ m[ax]
    return R


def pose_dict_to_T(p, order):
    R = R_from_euler(float(p["rx"]), float(p["ry"]), float(p["rz"]), order)
    return T_from_Rt(R, [float(p["x"]), float(p["y"]), float(p["z"])])


# ----------------------------------------------------------------- 标定板检测
def make_board():
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, BOARD_CFG["dict"]))
    if BOARD_CFG["kind"] == "charuco":
        b = cv2.aruco.CharucoBoard(tuple(BOARD_CFG["squares"]),
                                   BOARD_CFG["square_m"], BOARD_CFG["marker_m"], d)
        return b, cv2.aruco.CharucoDetector(b), d
    return None, None, d


def detect_target(gray, K, dist):
    """返回 (T_cam_target, n_points, reproj_rms)；失败返回 (None,0,None)"""
    if BOARD_CFG["kind"] == "charuco":
        board, det, _ = make_board()
        ch_c, ch_i, _, _ = det.detectBoard(gray)
        if ch_i is None or len(ch_i) < 6:
            return None, 0, None
        obj, img = board.matchImagePoints(ch_c, ch_i)
        if obj is None or len(obj) < 6:
            return None, 0, None
        obj = np.asarray(obj, np.float64).reshape(-1, 1, 3)
        img = np.asarray(img, np.float64).reshape(-1, 1, 2)
    else:
        _, _, d = make_board()
        params = cv2.aruco.DetectorParameters()
        adet = cv2.aruco.ArucoDetector(d, params)
        corners, ids, _ = adet.detectMarkers(gray)
        if ids is None:
            return None, 0, None
        idx = np.where(ids.flatten() == BOARD_CFG["single_id"])[0]
        if len(idx) == 0:
            return None, 0, None
        c = corners[int(idx[0])].reshape(4, 2).astype(np.float64)
        h = BOARD_CFG["single_marker_m"] / 2.0
        obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64).reshape(-1, 1, 3)
        img = c.reshape(-1, 1, 2)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None, 0, None
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img.reshape(-1, 2)) ** 2, axis=1))))
    R, _ = cv2.Rodrigues(rvec)
    if rms > 2.0:
        return None, 0, rms
    return T_from_Rt(R, tvec.reshape(3)), len(obj), rms


# ----------------------------------------------------------------- AX = XB 求解
def _motion_pairs(Ts):
    """返回所有 (i,j) 的相对运动 M = A_j A_i^-1 / N = B_j B_i^-1 的生成器"""
    for i, j in itertools.combinations(range(len(Ts)), 2):
        yield j, i


def solve_X(A, B, method=cv2.CALIB_HAND_EYE_TSAI):
    """eye-to-hand: 求 X = T_base_cam, 满足 A_i * Y = X * B_i (Y = T_flange_board 为常量)

    调用形式经 selftest 验证(误差 0.00mm / 0.00deg):
        calibrateHandEye(  inv(A) , B )  ->  直接返回 T_base_cam
    即: A 取逆后作为「gripper2base」传, B 原样作为「target2cam」传。
    (OpenCV 这里的命名和直觉相反, 所以必须实测确认, 不能想当然。)"""
    Ainv = [invT(a) for a in A]
    R_g = np.array([a[:3, :3] for a in Ainv])
    t_g = np.array([a[:3, 3] for a in Ainv])
    R_t = np.array([b[:3, :3] for b in B])
    t_t = np.array([b[:3, 3] for b in B])
    R, t = cv2.calibrateHandEye(R_g, t_g, R_t, t_t, method=method)
    return T_from_Rt(R, t.reshape(3))                # = T_base_cam


def _mean_T(Ts):
    """一组变换的『平均』: 位置取算术平均, 旋转用 SVD 正交化投影"""
    t = np.mean([T[:3, 3] for T in Ts], axis=0)
    M = np.sum([T[:3, :3] for T in Ts], axis=0)
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return T_from_Rt(R, t)


def residuals(A, B, X):
    """每个样本的 (translation_mm, rotation_deg) 一致误差:
       板子刚装在法兰上, 所以 Y_i = inv(A_i) X B_i 应该恒定; 相对均值的散度就是该样本的误差。
       (用均值做参考, 避免第一个样本恒为 0 而拉低中位数)"""
    Ys = [invT(a) @ X @ b for a, b in zip(A, B)]
    Ym = _mean_T(Ys)
    err = [(np.linalg.norm(Ys[i][:3, 3] - Ym[:3, 3]) * 1000.0,
            rot_angle_deg(Ym[:3, :3], Ys[i][:3, :3])) for i in range(len(Ys))]
    return np.array([e[0] for e in err]), np.array([e[1] for e in err]), Ym


def euler_residual_scan(poses_rxryrz, B):
    """在 6 种欧拉顺序里找残差最小的那个"""
    best = None
    for order in EULER_ORDERS:
        A = [pose_dict_to_T(p, order) for p in poses_rxryrz]
        try:
            X = solve_X(A, B)
        except cv2.error:
            continue
        et, er, _ = residuals(A, B, X)
        score = float(np.median(et))
        if best is None or score < best[1]:
            best = (order, score, float(np.median(er)), X, A)
    return best


# ----------------------------------------------------------------- 采样
def collect(ip, n_per_regime, out_dir):
    import pyrealsense2 as rs
    import lebai_sdk
    lebai_sdk.init()
    try:
        import nest_asyncio
        nest_asyncio.apply()
    except ImportError:
        pass
    rob = lebai_sdk.connect(ip, False)

    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    pipe = rs.pipeline()
    prof = pipe.start(cfg)
    intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], np.float64)
    dist = np.array(intr.coeffs, np.float64)
    os.makedirs(out_dir, exist_ok=True)
    json.dump({"fx": float(intr.fx), "fy": float(intr.fy), "cx": float(intr.ppx),
               "cy": float(intr.ppy), "dist": [float(x) for x in dist],
               "width": intr.width, "height": intr.height},
              open(os.path.join(os.path.dirname(out_dir), "intrinsics.json"), "w"), indent=2)

    board, det, _ = make_board()
    n_ok = 0
    print("移动机械臂到目标姿态(建议: 前 8 个绕固定点只转姿态, 后 8 个换位置), 到位后回车采样")
    for _ in range(n_per_regime * 2):
        key = input(f"[{n_ok}] 按回车采样 (q 退出) ").strip().lower()
        if key == "q":
            print("已退出采样")
            break
        for _ in range(8):
            f = pipe.wait_for_frames()
        color = np.asanyarray(f.get_color_frame().get_data()).copy()
        kd = rob.get_kin_data()
        flange = kd["actual_flange_pose"]
        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        T_cam_board, npts, rms = detect_target(gray, K, dist)
        tag = "OK " if T_cam_board is not None else "FAIL"
        print(f"  {tag} points={npts} rms={rms if rms is None else round(rms,3)}  "
              f"flange=({flange['x']:.3f},{flange['y']:.3f},{flange['z']:.3f})")
        if T_cam_board is None:
            continue
        d = os.path.join(out_dir, f"{n_ok:03d}")
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, "color.png"), color)
        json.dump({"flange": flange, "rms_px": rms, "n_corners": npts, "n_points": npts},
                  open(os.path.join(d, "robot.json"), "w"), indent=2, ensure_ascii=False)
        n_ok += 1
    pipe.stop()
    print("采样完成:", n_ok, "组 ->", out_dir)


# ----------------------------------------------------------------- 诊断图
def make_report(samples, A, B, X, et, er, path):
    from PIL import Image, ImageDraw, ImageFont

    def _font(size, bold=False):
        """优先微软雅黑，没有就退回 PIL 默认字体（只影响好看程度，不影响数据）"""
        for name in (("msyhbd.ttc" if bold else "msyh.ttc"), "simhei.ttf", "arial.ttf"):
            try:
                return ImageFont.truetype(os.path.join(r"C:\Windows\Fonts", name), size)
            except OSError:
                continue
        return ImageFont.load_default()

    F = _font(24)
    FB = _font(30, bold=True)
    W, H = 1500, 980
    im = Image.new("RGB", (W, H), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    dr.text((40, 26), "眼在手外标定 · 结果诊断", font=FB, fill=(10, 10, 10))

    # ---- 柱状图: 每样本误差
    x0, y0, x1, y1 = 60, 110, 720, 440
    dr.rectangle((x0, y0, x1, y1), outline=(180, 180, 180))
    mx = max(et.max(), 1e-6)
    for i, v in enumerate(et):
        bx = x0 + 20 + i * (x1 - x0 - 40) / max(len(et), 1)
        bw = (x1 - x0 - 40) / max(len(et), 1) * 0.7
        hh = (y1 - y0 - 30) * v / mx
        dr.rectangle((bx, y1 - 20 - hh, bx + bw, y1 - 20), fill=(70, 130, 200))
    dr.text((x0 + 8, y0 + 6), f"每样本一致误差 (板在法兰下的位置偏差)  最大 {mx:.2f} mm",
            font=F, fill=(20, 20, 20))
    dr.text((x0 + 8, y1 - 18), "样本序号", font=F, fill=(90, 90, 90))

    # ---- 旋转误差
    x0b = 780
    dr.rectangle((x0b, y0, 1440, y1), outline=(180, 180, 180))
    mxr = max(er.max(), 1e-6)
    for i, v in enumerate(er):
        bx = x0b + 20 + i * (1440 - x0b - 40) / max(len(er), 1)
        bw = (1440 - x0b - 40) / max(len(er), 1) * 0.7
        hh = (y1 - y0 - 30) * v / mxr
        dr.rectangle((bx, y1 - 20 - hh, bx + bw, y1 - 20), fill=(200, 120, 70))
    dr.text((x0b + 8, y0 + 6), f"每样本姿态偏差  最大 {mxr:.2f}°", font=F, fill=(20, 20, 20))
    dr.text((x0b + 8, y1 - 18), "样本序号", font=F, fill=(90, 90, 90))

    # ---- 文字汇总
    lines = [
        f"样本数: {len(A)}    标定方法: Tsai + 残差最小欧拉顺序",
        f"一致误差: 中位 {np.median(et):.2f} mm / 最大 {et.max():.2f} mm",
        f"姿态偏差: 中位 {np.median(er):.2f}° / 最大 {er.max():.2f}°",
        "",
        "T_base_cam (相机在机器人基座下):",
        f"  x = {X[0,3]*1000:8.2f} mm    y = {X[1,3]*1000:8.2f} mm    z = {X[2,3]*1000:8.2f} mm",
        "  R =",
    ]
    yy = 480
    for s in lines:
        dr.text((60, yy), s, font=F, fill=(20, 20, 20))
        yy += 34
    for r in X[:3, :3]:
        dr.text((120, yy), "  ".join(f"{v:+8.4f}" for v in r), font=F, fill=(20, 20, 20))
        yy += 30
    yy += 10
    med = np.median(et)
    verdict = ("优秀" if med < 2 else "可用" if med < 4 else "偏差偏大, 建议重采/查松动")
    for s in [f"判定: {verdict}  (参考: 法奥FR3 那套 Tsai 做到 0.5~1 mm)",
              "排查: 看柱状图最高的几个样本 —— 多半是板子碰了/没停稳/反光/半出画。"]:
        dr.text((60, yy), s, font=F, fill=(20, 20, 20))
        yy += 34
    im.save(path)


# ----------------------------------------------------------------- 主流程
def cmd_selftest(args):
    rng = np.random.default_rng(0)
    T_base_cam = T_from_Rt(cv2.Rodrigues(np.array([0.15, -0.35, 0.05]))[0],
                           np.array([0.35, -0.10, 0.62]))
    T_flange_board = T_from_Rt(cv2.Rodrigues(np.array([0.0, 0.0, 0.0]))[0],
                               np.array([0.0, 0.0, 0.06]))
    truth_order = "ZYX"
    poses, B = [], []
    for i in range(16):
        # 前 8 个: 固定位置只转姿态 (视频里的做法); 后 8 个: 位置也变
        if i < 8:
            t = np.array([0.30, 0.05, 0.25])
            rpy = rng.uniform(-0.6, 0.6, 3)
        else:
            t = np.array([0.30, 0.05, 0.25]) + rng.uniform(-0.12, 0.12, 3)
            rpy = rng.uniform(-0.9, 0.9, 3)
        T_bf = T_from_Rt(R_from_euler(*rpy, truth_order), t)
        poses.append({"x": t[0], "y": t[1], "z": t[2],
                      "rx": rpy[0], "ry": rpy[1], "rz": rpy[2]})
        B.append(invT(T_base_cam) @ T_bf @ T_flange_board)

    print("=== 1) 欧拉顺序自动识别 ===")
    os.makedirs(DATA, exist_ok=True)
    best = euler_residual_scan(poses, B)
    order, score, score_r, X, A = best
    print(f"  识别到: {order}   (真实: {truth_order})   中位误差 {score:.3f} mm / {score_r:.3f}°")
    print("  各顺序评分:", end=" ")
    for o in EULER_ORDERS:
        Ax = [pose_dict_to_T(p, o) for p in poses]
        try:
            Xx = solve_X(Ax, B)
            e, _, _ = residuals(Ax, B, Xx)
            print(f"{o}:{np.median(e):8.2f}", end="  ")
        except cv2.error:
            print(f"{o}:   err", end="  ")
    print()

    print("=== 2) 恢复 T_base_cam ===")
    dR = rot_angle_deg(X[:3, :3], T_base_cam[:3, :3])
    dt = np.linalg.norm(X[:3, 3] - T_base_cam[:3, 3]) * 1000
    print(f"  旋转误差 {dR:.4f}°   平移误差 {dt:.4f} mm   -> {'PASS' if dR < 0.05 and dt < 0.2 else 'FAIL'}")

    print("=== 3) 加噪声鲁棒性 (图像角点噪声等效为板位姿扰动) ===")
    Bn = []
    for b in B:
        rv, _ = cv2.Rodrigues(b[:3, :3])
        rv2 = rv + rng.normal(0, 0.2 * np.pi / 180, 3).reshape(3, 1)
        t2 = b[:3, 3] + rng.normal(0, 0.15e-3, 3)
        Bn.append(T_from_Rt(cv2.Rodrigues(rv2)[0], t2))
    Xn = solve_X(A, Bn)
    et, er, _ = residuals(A, Bn, Xn)
    print(f"  恢复误差 {np.linalg.norm(Xn[:3,3]-T_base_cam[:3,3])*1000:.2f} mm / "
          f"{rot_angle_deg(Xn[:3,:3], T_base_cam[:3,:3]):.3f}°   (一致误差中位 {np.median(et):.2f} mm)")
    make_report([f"{i:02d}" for i in range(len(A))], A, Bn, Xn, et, er,
                os.path.join(DATA, "selftest_report.png"))
    os.makedirs(DATA, exist_ok=True)
    print("  诊断图 ->", os.path.join(DATA, "selftest_report.png"))


def cmd_collect(args):
    collect(args.ip, args.n, os.path.join(DATA, "samples"))


def cmd_solve(args):
    sdir = os.path.join(DATA, "samples")
    dirs = sorted(d for d in os.listdir(sdir) if os.path.isdir(os.path.join(sdir, d)))
    intr = json.load(open(os.path.join(DATA, "intrinsics.json")))
    K = np.array([[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1]])
    dist = np.array(intr["dist"], np.float64)
    poses, B, names, rms_px = [], [], [], []
    for d in dirs:
        img = cv2.imread(os.path.join(sdir, d, "color.png"))
        rob = json.load(open(os.path.join(sdir, d, "robot.json")))
        T, n, rms = detect_target(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), K, dist)
        if T is None:
            print(f"  跳过 {d}: 检测失败 rms={rms}")
            continue
        poses.append(rob["flange"]); B.append(T); names.append(d); rms_px.append(rms)
    print(f"有效样本 {len(B)}/{len(dirs)}")
    os.makedirs(DATA, exist_ok=True)
    best = euler_residual_scan(poses, B)
    order, score, score_r, X, A = best
    print(f"欧拉顺序: {order}   一致误差中位 {score:.2f} mm / {score_r:.2f}°")
    et, er, Y0 = residuals(A, B, X)
    res = {"T_base_cam": X.tolist(), "euler_order": order,
           "consistent_err_mm_median": float(np.median(et)),
           "consistent_err_mm_max": float(et.max()),
           "rot_err_deg_median": float(np.median(er)),
           "n_samples": len(B), "samples": names,
           "per_sample_mm": et.tolist(), "per_sample_deg": er.tolist(),
           "detect_rms_px": rms_px}
    np.save(os.path.join(DATA, "T_base_cam.npy"), X)
    json.dump(res, open(os.path.join(DATA, "result.json"), "w"), indent=2, ensure_ascii=False)
    make_report(names, A, B, X, et, er, os.path.join(DATA, "calib_report.png"))
    print("已保存:", os.path.join(DATA, "T_base_cam.npy"),
          os.path.join(DATA, "calib_report.png"))


def cmd_probe(args):
    """30 秒验证链路：能不能连上、能不能读到法兰位姿、夹爪在不在。
    离线/刚连上机器人热点时先跑这个，别一上来就跑 collect。"""
    import time as _t
    import lebai_sdk
    lebai_sdk.init()
    try:
        import nest_asyncio
        nest_asyncio.apply()
    except ImportError:
        pass
    print(f"连接 {args.ip} ...")
    rob = lebai_sdk.connect(args.ip, False)
    print("  is_connected:", rob.is_connected())
    st = rob.get_robot_state()
    print("  robot_state :", st)
    try:
        print("  can_move    :", rob.can_move(st))
    except Exception as e:
        print("  can_move 查询失败:", e)
    print("  法兰位姿连续读 3 次:")
    for i in range(3):
        kd = rob.get_kin_data()
        f = kd["actual_flange_pose"]
        print(f"    [{i}] x={f['x']*1000:8.2f} y={f['y']*1000:8.2f} z={f['z']*1000:8.2f} mm  "
              f"rx={f['rx']:+.4f} ry={f['ry']:+.4f} rz={f['rz']:+.4f} rad")
        jp = kd.get("actual_joint_pose")
        if jp:
            print("        joints(deg) = " + ", ".join(f"{v*57.2958:+.1f}" for v in jp))
        _t.sleep(0.3)
    # --- TCP 相对法兰的偏置：换了夹爪/工具后，重点看这一段 ---
    import numpy as _np
    import os as _os, sys as _sys
    _here = _os.path.dirname(_os.path.abspath(__file__))
    if _here not in _sys.path:
        _sys.path.insert(0, _here)
    from transforms import T_from_pose_dict as _Tf, invT as _invT
    kd = rob.get_kin_data()
    Tf = _Tf(kd["actual_flange_pose"]); Tt = _Tf(kd["actual_tcp_pose"])
    Tft = _invT(Tf) @ Tt
    print("  --- TCP 相对法兰 ---")
    print(f"    平移 = {_np.round(Tft[:3,3]*1000, 2)} mm  (长度 {_np.linalg.norm(Tft[:3,3])*1000:.2f} mm)")
    ang = _np.degrees(_np.arccos(_np.clip((_np.trace(Tft[:3,:3])-1)/2, -1, 1)))
    print(f"    绕法兰 Z 转 = {ang:.2f}°")
    R_bt = Tf[:3,:3] @ Tft[:3,:3]        # 工具在基座系里的朝向
    print("    工具轴在基座系里的方向:")
    for k, ax in enumerate("XYZ"):
        v = R_bt[:, k]
        names = [f"{'+' if v[i] > 0 else '-'}{a}" for i, a in enumerate("XYZ")]
        dom = int(_np.argmax(_np.abs(v)))
        print(f"      工具 {ax} = {_np.round(v,4)}  -> 约等于 {names[dom]} (主分量 {abs(v[dom])*100:.1f}%)")
    if _np.linalg.norm(Tft[:3,3]) < 0.0005:
        print("    !! 偏置接近 0：机器人里没配 TCP（或用的是法兰本身）——抓取前必须配好")
    elif ang > 1.0:
        print("    !! 有旋转偏置：夹爪 X 轴和法兰 X 轴不一致，GRASP.extra_yaw_deg 要填")

    try:
        print("  claw        :", rob.get_claw())
    except Exception as e:
        print("  claw 读取失败(可能没装夹爪，不影响标定):", e)
    print("\n链路 OK —— 可以开始 collect 了")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    pr = sub.add_parser("probe"); pr.add_argument("--ip", required=True)
    c = sub.add_parser("collect"); c.add_argument("--ip", required=True); c.add_argument("--n", type=int, default=8)
    sub.add_parser("solve")
    a = ap.parse_args()
    {"selftest": cmd_selftest, "probe": cmd_probe, "collect": cmd_collect,
     "solve": cmd_solve}[a.cmd](a)


if __name__ == "__main__":
    main()
