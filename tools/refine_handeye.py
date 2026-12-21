# -*- coding: utf-8 -*-
"""
refine_handeye.py -- 用「重投影误差」做联合非线性优化，精修手眼结果

handeye_calib.py solve 用的是 OpenCV 的闭式解法(Tsai/Park/...)，它们只最小化
AX=XB 的代数残差。这里改成直接最小化**图像重投影误差**：

    未知量: X = T_base_cam (6 dof),  Y = T_flange_board (6 dof)
    对每个样本 i:  T_cam_board = inv(X) @ A_i @ Y
    预测:          用 K/dist 把板的 3D 角点投到像素，和实测角点比
    最小化:        所有样本所有角点的重投影误差平方和

12 个参数、样本数×角点数×2 个标量残差（41 组 × 16 点 = 656 个点、1312 个标量），
用 Levenberg-Marquardt（数值雅可比，不依赖 scipy）。

用法:
    python tools/refine_handeye.py
输出:
    data/handeye/T_base_cam.npy      (覆盖为精修结果)
    data/handeye/refine_report.json  (前后对比)
    calibration/handeye.json         (部署用的最终结果，各程序读这个)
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
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import handeye_calib as HC                                    # noqa: E402

DATA = os.path.join(ROOT, "data", "handeye")
CALIB = os.path.join(ROOT, "calibration")


# ---------------------------------------------------------------- 基本工具
def rotvec_to_R(v):
    return cv2.Rodrigues(np.asarray(v, np.float64).reshape(3, 1))[0]


def T_of(p):
    return HC.T_from_Rt(rotvec_to_R(p[:3]), p[3:6])


def load_points():
    """每个样本: A_i(法兰位姿), 板 3D 角点(obj), 实测 2D 角点(img)"""
    intr = json.load(open(os.path.join(DATA, "intrinsics.json")))
    K = np.array([[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1]], np.float64)
    dist = np.array(intr["dist"], np.float64)
    board, det, _ = HC.make_board()
    A, objs, imgs, names = [], [], [], []
    # 扫目录，不写死样本个数/编号位数：手动采集是 000 三位、自动采集是 00 两位，都能读
    sdir = os.path.join(DATA, "samples")
    dirs = sorted(d for d in os.listdir(sdir) if os.path.isdir(os.path.join(sdir, d)))
    for name in dirs:
        d = os.path.join(sdir, name)
        img = cv2.imread(os.path.join(d, "color.png"))
        if img is None:
            print(f"  跳过 {name}: 没有 color.png")
            continue
        rob = json.load(open(os.path.join(d, "robot.json")))
        ch_c, ch_i, _, _ = det.detectBoard(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        if ch_i is None or len(ch_i) < 8:
            print(f"  跳过 {name}: 角点 {0 if ch_i is None else len(ch_i)}/16")
            continue
        obj, imgp = board.matchImagePoints(ch_c, ch_i)
        A.append(HC.pose_dict_to_T(rob["flange"], "ZYX"))
        objs.append(np.asarray(obj, np.float64).reshape(-1, 3))
        imgs.append(np.asarray(imgp, np.float64).reshape(-1, 2))
        names.append(name)
    return A, objs, imgs, K, dist, names


def reproj_residuals(p, A, objs, imgs, K, dist):
    X, Y = T_of(p[:6]), T_of(p[6:])
    Xi = HC.invT(X)
    r = []
    for a, o, u in zip(A, objs, imgs):
        Tcb = Xi @ a @ Y
        rv, _ = cv2.Rodrigues(Tcb[:3, :3])
        proj, _ = cv2.projectPoints(o, rv, Tcb[:3, 3].reshape(3, 1), K, dist)
        r.append((proj.reshape(-1, 2) - u).ravel())
    return np.concatenate(r)


def levenberg_marquardt(fun, p0, iters=60, lam0=1e-3, verbose=True):
    p = np.asarray(p0, np.float64).copy()
    r = fun(p)
    cost = r @ r
    lam = lam0
    n = len(p)
    for it in range(iters):
        # 数值雅可比
        J = np.empty((len(r), n))
        h = 1e-7
        for k in range(n):
            pp = p.copy(); pp[k] += h
            J[:, k] = (fun(pp) - r) / h
        g = J.T @ r
        H = J.T @ J
        improved = False
        for _ in range(10):
            try:
                dp = np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), -g)
            except np.linalg.LinAlgError:
                lam *= 10; continue
            pn = p + dp
            rn = fun(pn)
            cn = rn @ rn
            if cn < cost:
                p, r, cost = pn, rn, cn
                lam = max(lam / 3.0, 1e-9)
                improved = True
                break
            lam *= 10
        if verbose and (it % 10 == 0 or it == iters - 1):
            print(f"    iter {it:2d}: RMS = {np.sqrt(cost / len(r)):.4f} px   lambda={lam:.2e}")
        if not improved:
            break
    return p, np.sqrt(cost / len(r))


def consistency(A, B, X):
    Ys = [HC.invT(a) @ X @ b for a, b in zip(A, B)]
    Ym = HC._mean_T(Ys)
    e = [np.linalg.norm(Y[:3, 3] - Ym[:3, 3]) * 1000 for Y in Ys]
    g = [HC.rot_angle_deg(Y[:3, :3], Ym[:3, :3]) for Y in Ys]
    return float(np.median(e)), float(np.median(g)), float(max(e))


def write_calibration_json(X, rms, e_mm, e_deg, e_max, loo_mm, loo_deg, n_samples):
    """把精修结果写成部署用的 calibration/handeye.json

    重标之后，验证脚本和抓取程序都读这个文件，所以必须由脚本自动更新，
    不要手抄矩阵（抄错一位就是几厘米的偏差，还很难发现）。
    旧文件里的 verified 段是人工走点记录，保留不动。
    """
    path = os.path.join(CALIB, "handeye.json")
    old = {}
    if os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as f:
                old = json.load(f)
        except (OSError, ValueError):
            old = {}

    intr = {}
    intr_path = os.path.join(DATA, "intrinsics.json")
    if os.path.isfile(intr_path):
        with open(intr_path, encoding="utf-8") as f:
            intr = json.load(f)

    out = {
        "name": "T_base_cam",
        "convention": "T_A_B 表示把 B 系的点变到 A 系；这里是把相机系变到机器人基座系",
        "units": "m / rad",
        "matrix": X.tolist(),
        "camera_position_mm": [round(float(v) * 1000.0, 3) for v in X[:3, 3]],
        "calibrated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "board": old.get("board") or {
            "squares": [5, 5], "square_mm": 28.0, "marker_mm": 21.0,
            "dict": "DICT_5X5_100", "size_mm": [140.0, 140.0]},
        "camera": old.get("camera") or {
            "model": "Intel RealSense D435", "color": [1280, 720]},
        "robot": old.get("robot"),
        "samples": {"used": int(n_samples)},
        "quality": {
            "reproj_rms_px": float(rms),
            "consistency_mm": float(e_mm),
            "consistency_deg": float(e_deg),
            "consistency_max_mm": float(e_max),
            "loo_mm": float(loo_mm),
            "loo_deg": float(loo_deg),
        },
        "intrinsics": intr,
        "verified": old.get("verified"),
        "note": "由 tools/refine_handeye.py 自动生成；verified 段是人工走点记录，重标后要重新走点并更新",
    }
    os.makedirs(CALIB, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("已更新部署用标定结果 ->", path)
    print("!! 注意：verified 段是上一次人工走点的记录，矩阵已经变了 ——")
    print("!!       必须重新跑 tools/verify_centers.py 走点，并把它更新进去 !!")


def main():
    # 本脚本没有参数，但加个 argparse 是为了 --help 能正常打印说明，
    # 而不是「带个 --help 就真跑一遍、把标定结果覆盖掉」。
    argparse.ArgumentParser(
        description="用联合重投影优化精修手眼结果（无参数，直接运行）",
        epilog="输出: data/handeye/T_base_cam.npy、data/handeye/refine_report.json、"
               "calibration/handeye.json（部署用，会被覆盖）。",
    ).parse_args()

    A, objs, imgs, K, dist, names = load_points()
    print(f"样本 {len(A)} 个，每样本 {len(objs[0])} 个角点\n")
    # ---- 一、闭式解做初值
    print("一、闭式解初值（5 种方法）")
    # 先用 PnP 反推每个样本的 T_cam_board
    Bs = []
    for o, u in zip(objs, imgs):
        ok, rv, tv = cv2.solvePnP(o.reshape(-1, 1, 3), u.reshape(-1, 1, 2), K, dist,
                                  flags=cv2.SOLVEPNP_IPPE)
        R, _ = cv2.Rodrigues(rv)
        Bs.append(HC.T_from_Rt(R, tv.reshape(3)))
    cands = {}
    for name, m in [("Tsai", cv2.CALIB_HAND_EYE_TSAI), ("Park", cv2.CALIB_HAND_EYE_PARK),
                    ("Horaud", cv2.CALIB_HAND_EYE_HORAUD), ("Andreff", cv2.CALIB_HAND_EYE_ANDREFF),
                    ("Daniilidis", cv2.CALIB_HAND_EYE_DANIILIDIS)]:
        X = HC.solve_X(A, Bs, method=m)
        e, g, mx = consistency(A, Bs, X)
        cands[name] = X
        print(f"  {name:11s} t=({X[0,3]*1000:7.1f},{X[1,3]*1000:7.1f},{X[2,3]*1000:7.1f}) mm  "
              f"一致误差 {e:5.2f} mm / {g:4.2f}°  最大 {mx:5.2f} mm")
    best_name = min(cands, key=lambda k: consistency(A, Bs, cands[k])[0])
    X0 = cands[best_name]
    Ys = [HC.invT(a) @ X0 @ b for a, b in zip(A, Bs)]
    Y0 = HC._mean_T(Ys)
    print(f"  -> 初值取 {best_name}")

    # ---- 二、联合非线性精修
    def pack(X, Y):
        rvx, _ = cv2.Rodrigues(X[:3, :3]); rvy, _ = cv2.Rodrigues(Y[:3, :3])
        return np.concatenate([rvx.ravel(), X[:3, 3], rvy.ravel(), Y[:3, 3]])

    p0 = pack(X0, Y0)
    r0 = reproj_residuals(p0, A, objs, imgs, K, dist)
    rms0 = np.sqrt(np.mean(r0 ** 2))
    print(f"\n二、精修前重投影 RMS = {rms0:.4f} px")
    print("    迭代中...")
    p, rms = levenberg_marquardt(
        lambda p: reproj_residuals(p, A, objs, imgs, K, dist), p0)
    X, Y = T_of(p[:6]), T_of(p[6:])
    print(f"    精修后重投影 RMS = {rms:.4f} px   ({'改善' if rms < rms0 else '未改善'})")

    # ---- 三、结果对比
    e0, g0, m0 = consistency(A, Bs, X0)
    e1, g1, m1 = consistency(A, Bs, X)
    print("\n三、结果对比")
    print(f"  {'':6s} {'相机位置(mm)':>34s} {'一致误差':>20s}")
    print(f"  闭式: ({X0[0,3]*1000:8.1f},{X0[1,3]*1000:8.1f},{X0[2,3]*1000:8.1f})   "
          f"{e0:5.2f} mm / {g0:4.2f}°  最大 {m0:5.2f}")
    print(f"  精修: ({X[0,3]*1000:8.1f},{X[1,3]*1000:8.1f},{X[2,3]*1000:8.1f})   "
          f"{e1:5.2f} mm / {g1:4.2f}°  最大 {m1:5.2f}")
    print(f"  两者差 {np.linalg.norm(X[:3,3]-X0[:3,3])*1000:.1f} mm / "
          f"{HC.rot_angle_deg(X[:3,:3],X0[:3,:3]):.2f}°")

    # ---- 四、留一验证（最能说明实际精度）
    print(f"\n四、留一交叉验证（用 {len(A)-1} 个样本标定，预测剩下的那个的板位姿）")
    errs = []
    for i in range(len(A)):
        idx = [j for j in range(len(A)) if j != i]
        Ai = [A[j] for j in idx]
        Bi = [Bs[j] for j in idx]
        Xi = HC.solve_X(Ai, Bi, method=cv2.CALIB_HAND_EYE_DANIILIDIS)
        Yi = HC._mean_T([HC.invT(Ai[k]) @ Xi @ Bi[k] for k in range(len(idx))])
        Bpred = HC.invT(Xi) @ A[i] @ Yi
        errs.append((np.linalg.norm(Bpred[:3, 3] - Bs[i][:3, 3]) * 1000,
                     HC.rot_angle_deg(Bpred[:3, :3], Bs[i][:3, :3])))
    errs = np.array(errs)
    print(f"  中位 {np.median(errs[:,0]):.2f} mm / {np.median(errs[:,1]):.2f}°   "
          f"最大 {errs[:,0].max():.2f} mm / {errs[:,1].max():.2f}°")

    np.save(os.path.join(DATA, "T_base_cam.npy"), X)
    json.dump({"T_base_cam_refined": X.tolist(), "reproj_rms_px": float(rms),
               "initial_reproj_rms_px": float(rms0),
               "initial_consistency_mm": float(e0), "initial_consistency_deg": float(g0),
               "initial_consistency_max_mm": float(m0),
               "consistency_mm": e1, "consistency_deg": g1, "consistency_max_mm": m1,
               "methods": {k: v.tolist() for k, v in cands.items()},
               "leave_one_out_mm_median": float(np.median(errs[:, 0])),
               "leave_one_out_deg_median": float(np.median(errs[:, 1]))},
              open(os.path.join(DATA, "refine_report.json"), "w"), indent=2)
    print(f"\n已保存精修结果 -> {os.path.join(DATA,'T_base_cam.npy')}")
    write_calibration_json(X, rms, e1, g1, m1,
                           float(np.median(errs[:, 0])), float(np.median(errs[:, 1])), len(A))


if __name__ == "__main__":
    main()
