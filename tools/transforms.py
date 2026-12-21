# -*- coding: utf-8 -*-
"""刚体变换工具（全线统一约定：T_A_B 表示「把 B 系的点变到 A 系」，p_A = T_A_B @ p_B）

这个文件原先在视觉伺服包里（vision/transforms.py）。手眼标定要独立成一个仓库，
不依赖伺服代码，所以把用到的函数原样搬到这里，算法一行没改。

乐白 SDK 的位姿是 dict {x,y,z,rx,ry,rz}，单位 m / rad。
欧拉角合成顺序文档里没写死；handeye_calib.py 的自检已确认现场这台是 **ZYX**。
"""
import numpy as np

EULER_ORDER = "ZYX"


def _Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def R_from_euler(rx, ry, rz, order=EULER_ORDER):
    """ZYX 欧拉角 -> 3x3 旋转矩阵"""
    m = {"X": _Rx(rx), "Y": _Ry(ry), "Z": _Rz(rz)}
    R = np.eye(3)
    for ax in order:
        R = R @ m[ax]
    return R


def euler_from_R(R, order=EULER_ORDER):
    """3x3 旋转矩阵 -> ZYX 欧拉角"""
    if order == "ZYX":
        ry = np.arcsin(np.clip(-R[2, 0], -1, 1))
        rx = np.arctan2(R[2, 1], R[2, 2])
        rz = np.arctan2(R[1, 0], R[0, 0])
        return float(rx), float(ry), float(rz)
    raise NotImplementedError(f"euler_from_R 目前只实现 ZYX，收到 {order}")


def T_from_Rt(R, t):
    """旋转 + 平移 -> 4x4 齐次矩阵"""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=float).reshape(3)
    return T


def invT(T):
    """刚体逆：R^T / -R^T t（比求逆矩阵快且稳）"""
    R, t = T[:3, :3], T[:3, 3]
    return T_from_Rt(R.T, -R.T @ t)


def T_from_pose_dict(p, order=EULER_ORDER):
    """乐白 {x,y,z,rx,ry,rz} -> 4x4 (m / rad)"""
    R = R_from_euler(float(p["rx"]), float(p["ry"]), float(p["rz"]), order)
    return T_from_Rt(R, [float(p["x"]), float(p["y"]), float(p["z"])])


def pose_dict_from_T(T, order=EULER_ORDER):
    """4x4 -> 乐白 {x,y,z,rx,ry,rz}"""
    rx, ry, rz = euler_from_R(T[:3, :3], order)
    return {"x": float(T[0, 3]), "y": float(T[1, 3]), "z": float(T[2, 3]),
            "rx": rx, "ry": ry, "rz": rz}


def apply_T(T, points):
    """Nx3 或 3 向量 -> 变换后"""
    P = np.atleast_2d(np.asarray(points, dtype=float))
    return (P @ T[:3, :3].T) + T[:3, 3]


def trans_err_mm(Ta, Tb):
    """两个位姿的平移差（毫米）"""
    return float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3]) * 1000.0)


def rot_err_deg(Ta, Tb):
    """两个位姿的旋转差（度）"""
    c = (np.trace(Ta[:3, :3].T @ Tb[:3, :3]) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))
