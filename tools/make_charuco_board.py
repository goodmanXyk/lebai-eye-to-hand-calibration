# -*- coding: utf-8 -*-
"""
make_charuco_board.py -- 生成 ChArUco 标定板的打印文件（A4 / 300 dpi / 1:1）

用途：
    hardware/ 里的两个 STL 是给 3D 打印机用的（双色一体成型，最推荐）。
    没有 3D 打印机、或者想先快速验证流程时，用本脚本打一张纸质板：
    打印 → 贴在平整硬板上（亚克力/铝板/密度板都行，别用软纸板）→ 就能用。

板子参数（与 hardware/ 的 STL、tools/ 里所有脚本完全一致，别随便改）：
    5×5 格，方格 28 mm，ArUco 码 21 mm，字典 DICT_5X5_100
    → 板面 140×140 mm，12 个码，16 个内角点

用法：
    python tools/make_charuco_board.py                 # 默认 5×5 / 28mm
    python tools/make_charuco_board.py --out D:\\tmp

输出：
    hardware/charuco_board_5x5_28mm_A4.pdf     ← 直接打印这个
    hardware/charuco_board_5x5_28mm_A4.png     ← 同内容图片（发微信/贴文档用）

打印要求（很重要，尺寸错了标定必错）：
    A4、缩放必须选「实际大小 / 100%」，**不能勾「适应页面」**
    打出来先量纸上那根 100 mm 标尺，误差要 ≤ 0.3 mm，再量方格边长 28.0 mm
    用哑光纸打（相纸/铜版纸会反光，角点检不稳）
"""
import argparse
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "hardware")

DPI = 300
MM = DPI / 25.4                 # 1 mm 对应多少像素
A4 = (2480, 3508)               # A4 @300dpi（竖版）

SQUARES = 5
SQUARE_MM = 28.0
MARKER_MM = 21.0
DICT_NAME = "DICT_5X5_100"


def font(size, bold=False):
    """优先用微软雅黑；没有就退回 PIL 默认字体（只影响好看程度，不影响尺寸）"""
    for name in (("msyhbd.ttc" if bold else "msyh.ttc"), "simhei.ttf", "arial.ttf"):
        path = os.path.join(r"C:\Windows\Fonts", name)
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def build_board_image(square_mm, marker_mm, dict_name):
    """板子本体（正方形，边长 = 格数×方格边长），OpenCV 按物理尺寸出图

    返回 (RGB 图, 码个数, 内角点个数)。
    """
    side_px = int(round(SQUARES * square_mm * MM))
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    board = cv2.aruco.CharucoBoard((SQUARES, SQUARES),
                                   square_mm / 1000.0, marker_mm / 1000.0, dictionary)
    img = board.generateImage((side_px, side_px), marginSize=0, borderBits=1)
    n_markers = len(board.getIds())
    n_corners = (SQUARES - 1) * (SQUARES - 1)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB), n_markers, n_corners


def compose_a4(board_rgb, square_mm, marker_mm, dict_name):
    """把板子放到 A4 正中，加标题、100mm 标尺、裁切标记和打印说明"""
    page = Image.new("RGB", A4, (255, 255, 255))
    draw = ImageDraw.Draw(page)

    # 板子外面留 10mm 白边（静区）：贴到深色硬板上时，最外圈黑块不会和背景糊在一起
    quiet = int(round(10 * MM))
    pattern = Image.fromarray(board_rgb)
    board = Image.new("RGB", (pattern.width + 2 * quiet, pattern.height + 2 * quiet),
                      (255, 255, 255))
    board.paste(pattern, (quiet, quiet))
    bw, bh = board.size
    x0 = (A4[0] - bw) // 2
    y0 = int(30 * MM)                     # 上方留 30mm 放标题
    page.paste(board, (x0, y0))

    # ---- 标题
    draw.text((int(25 * MM), int(12 * MM)), "ChArUco 标定板（眼在手外手眼标定用）",
              font=font(60, True), fill=0)
    draw.text((int(25 * MM), int(21 * MM)),
              f"{SQUARES}×{SQUARES} 格 · 方格 {square_mm:.0f} mm · 码 {marker_mm:.0f} mm · {dict_name}",
              font=font(40), fill=0)

    # ---- 板子四角裁切标记（贴板时对准用）
    arm = int(8 * MM)
    for cx, cy in ((x0, y0), (x0 + bw, y0), (x0, y0 + bh), (x0 + bw, y0 + bh)):
        draw.line([(cx - arm, cy), (cx - 7, cy)], fill=0, width=3)
        draw.line([(cx + 7, cy), (cx + arm, cy)], fill=0, width=3)
        draw.line([(cx, cy - arm), (cx, cy - 7)], fill=0, width=3)
        draw.line([(cx, cy + 7), (cx, cy + arm)], fill=0, width=3)

    # ---- 100 mm 标尺（打印后第一件事就是量它）
    ry = y0 + bh + int(18 * MM)
    rx = int(30 * MM)
    rlen = int(round(100 * MM))
    draw.line([(rx, ry), (rx + rlen, ry)], fill=0, width=4)
    for i in range(11):                   # 每 10 mm 一个刻线
        tx = rx + int(round(i * 10 * MM))
        draw.line([(tx, ry - int(4 * MM)), (tx, ry + int(4 * MM))], fill=0, width=3)
    draw.text((rx, ry + int(6 * MM)), "↑ 这根本应是 100.0 mm（±0.3 mm），不对就重打",
              font=font(34, True), fill=0)

    # ---- 打印与使用说明
    ty = ry + int(20 * MM)
    lines = [
        "打印：A4、缩放选「实际大小 / 100%」，不要勾「适应页面」；哑光纸，别用相纸（反光会影响角点检测）。",
        f"自检：方格边长应为 {square_mm:.1f} mm；误差 > 0.3 mm 就重打，否则标定误差会被直接放大。",
        "贴板：整张纸用双面胶/喷胶贴到平整硬板上（亚克力、铝板、密度板），四边压平，不能鼓包。",
        "装夹：板子固定在机械臂法兰上（T 型支架），板面朝相机；相机固定不动 —— 这就是眼在手外。",
        "验证：python tools/check_board.py --manual --n 8   要求 码 12/12、内角点 ≥12/16、RMS < 0.6 px。",
    ]
    for s in lines:
        draw.text((int(25 * MM), ty), s, font=font(30), fill=0)
        ty += int(7.5 * MM)

    return page


def main():
    ap = argparse.ArgumentParser("生成 ChArUco 标定板 A4 打印文件")
    ap.add_argument("--square-mm", type=float, default=SQUARE_MM, help="方格边长 mm")
    ap.add_argument("--marker-mm", type=float, default=MARKER_MM, help="ArUco 码边长 mm")
    ap.add_argument("--dict", default=DICT_NAME, help="ArUco 字典名")
    ap.add_argument("--out", default=OUT_DIR, help="输出目录")
    a = ap.parse_args()

    if a.dict != DICT_NAME:
        print(f"!! 你换了字典 {a.dict}：tools/ 里的脚本默认写 {DICT_NAME}，记得同步改")
    if abs(a.square_mm - SQUARE_MM) > 1e-6 or abs(a.marker_mm - MARKER_MM) > 1e-6:
        print(f"!! 你改了板子尺寸 {a.square_mm}/{a.marker_mm} mm：tools/ 里的常数要同步改")

    board_rgb, n_markers, n_corners = build_board_image(a.square_mm, a.marker_mm, a.dict)
    page = compose_a4(board_rgb, a.square_mm, a.marker_mm, a.dict)

    os.makedirs(a.out, exist_ok=True)
    base = os.path.join(a.out, f"charuco_board_{SQUARES}x{SQUARES}_{a.square_mm:.0f}mm_A4")
    page.save(base + ".png", dpi=(DPI, DPI))
    page.save(base + ".pdf", "PDF", resolution=DPI)
    print(f"板面 {SQUARES * a.square_mm:.0f} × {SQUARES * a.square_mm:.0f} mm"
          f"（{SQUARES}×{SQUARES} 格，{n_markers} 个码，{n_corners} 个内角点）")
    print("已生成：")
    print("  " + base + ".pdf   <- 打印这个")
    print("  " + base + ".png")
    print("\n打印后先量 100mm 标尺，再量方格边长，合格再去贴板。")


if __name__ == "__main__":
    main()
