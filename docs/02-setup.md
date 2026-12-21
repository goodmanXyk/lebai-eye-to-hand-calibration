# 02 · 相机、机械臂与环境准备

本篇讲：相机怎么装、机械臂怎么连、环境怎么装，以及**在动机器人之前**必须跑的两次检查。

---

## 1. 相机

| 项 | 值 | 说明 |
|---|---|---|
| 型号 | Intel RealSense D435 | D415/D455 也能用，改内参即可（脚本自动读） |
| 彩色流 | **1280×720 @ 30 fps** | 标定只用彩色图，深度流全程不用 |
| 安装 | 固定支架，**俯视**工作区 | 本流程实测用的是多关节悬臂，比机械臂高 |
| 工作距离 | 相机到工作台面约 **900 mm** | 采集时板子在法兰上，离相机 **365~453 mm**（中位 410 mm），码更大更好检 |
| 视野 | 必须同时覆盖**整个工作区**和**板子的全部姿态范围** | 采集时板子跑出视野 = 这一组作废 |

**关键**：相机在整个标定过程中**不能动**，一根线都别碰。多关节悬臂最容易被人碰歪，
建议贴一条美纹纸做位置标记，或者拍张照记录支架各关节角度。

> 深度流不需要开。`handeye_calib.py collect` / `collect_auto.py` 只开彩色流，
> 深度对齐、点云那些是抓取阶段的事（在另一个仓库）。

---

## 2. 机械臂

### 连接

乐白 LM3-L1 用网线直连 PC（本机是 USB 网卡，PC 侧 **192.168.10.200**，
机器人 **192.168.10.89**）。机器人 IP 可以在示教器里看，也可以在浏览器打开机器人页面确认。

```python
import lebai_sdk
lebai_sdk.init()
rob = lebai_sdk.connect("192.168.10.89", False)
print(rob.is_connected(), rob.get_robot_state())
```

`lebai_sdk` 是异步封装，脚本里都加了 `nest_asyncio.apply()`，不用自己写事件循环。

### 位姿约定（重要）

- 读位姿用 **`get_kin_data()['actual_flange_pose']`**，单位 **m / rad**。
- 用 `actual_flange_pose` 而不是 TCP 位姿：**它不受机器人里 TCP 配置影响**，
  换夹爪、改 TCP 都不会污染标定结果。
- 欧拉角是 **ZYX**（不是轴角、不是 XYZ）。`solve` 阶段会自动扫一遍所有顺序确认，
自检里也能看到：ZYX 残差 0.00 mm；其它顺序中位误差 7.5~26.6 mm（约 6~14°），
差得很明显，所以顺序错了藏不住。

### 夹爪和标定没关系

标定板是**装在法兰上**的，标定解的是「法兰 → 板」和「相机 → 基座」。
夹爪装没装、TCP 是多少，都不影响手眼标定。

但抓取阶段要用 TCP，所以 `probe` 会顺便把 **TCP 相对法兰的偏置** 打出来给你确认：

```text
--- TCP 相对法兰 ---
  平移 = [ 0.  0. 174.] mm  (长度 174.00 mm)
  绕法兰 Z 转 = 0.00°
  工具轴在基座系里的方向: ...
```

本项目的 LMG90 夹爪：**沿法兰 Z 轴外伸 174 mm，无旋转**（`T_flange_tcp` 平移 (0,0,174) mm）。

> 这个数要用 `probe` 实测、不要抄旧文档：2026-12-09 的记录里写的是 200 mm，2026-12-14 对着机器人实测是 **174 mm**（法兰 z=725.77、TCP z=551.77，差 174.00）。

---

## 3. 软件环境

```powershell
conda create -n eye2hand python=3.12 -y
conda activate eye2hand
pip install -r requirements.txt
```

几个依赖为什么必须这样装：

| 依赖 | 注意点 |
|---|---|
| `opencv-contrib-python` | `cv2.aruco` 在 **contrib** 包里。装了普通 `opencv-python` 会 `AttributeError: module 'cv2' has no attribute 'aruco'` |
| `pyrealsense2` | 官方轮子；`pip install pyrealsense2` 即可（Windows 有预编译包） |
| `lebai-sdk` + `nest-asyncio` | SDK 内部用 asyncio，不加 `nest_asyncio` 会在脚本里报 `event loop is already running` |
| `numpy` | 2.x。老代码里 `np.float` 之类已删干净 |
| `pillow` | 只有生成板子/诊断图用 |

本机实测版本（`requirements-lock.txt` 是完整快照）：
Python 3.12.16 / opencv-contrib 5.1.0.95 / numpy 2.5.5 / pyrealsense2 2.59.2.11152 / lebai-sdk 0.3.14。

---

## 4. 检查一：数学自检（不用任何硬件，先跑）

```powershell
python tools/handeye_calib.py selftest
```

它做三件事：

1. **自动识别欧拉顺序**：合成已知姿态 → 看哪个顺序能还原。期望 `识别: ZYX (真实: ZYX)`，
   其它顺序的残差都在 7° 以上。
2. **恢复 T_base_cam**：合成 41 组样本 → 解 → 和真值比。期望 **PASS**（误差 < 0.01 mm / 0.01°）。
3. **加噪声鲁棒性**：给图像角点加噪声，看恢复误差。实测 **0.30 mm / 0.111°**。

自检不过就别往下走了——说明代码/依赖装坏了，不是硬件问题。

---

## 5. 检查二：相机 + 机械臂链路（30 秒）

```powershell
python tools/handeye_calib.py probe --ip 192.168.10.89
```

会依次打印：

| 输出 | 正常应该是什么 |
|---|---|
| `is_connected` | `True` |
| `robot_state` | `IDLE`（`ESTOP`/`COLLISION` 要先在示教器复位） |
| `can_move` | `True` |
| 法兰位姿（连读 3 次） | 三个数几乎一样；跳动大说明通信不稳 |
| 关节角 | 6 个，单位 rad |
| TCP 相对法兰 | 平移 (0,0,174) mm、绕 Z 0°（装了 LMG90 的话） |
| `claw` | 能读到力度/开度；没装夹爪会打印读取失败，**不影响标定** |

最后一行 `链路 OK —— 可以开始 collect 了` 才继续。

> **相机单独确认**：`probe` 不检查相机。想单独确认 D435，跑
> `python tools/check_board.py --manual --n 3`：能弹窗、能拍到板子就说明相机正常。

---

## 6. 动手前的检查清单

- [ ] 相机固定好，支架关节锁紧，位置做了标记
- [ ] 相机视野覆盖工作区（人站远点看画面）
- [ ] 机械臂能连上、状态 IDLE、能运动（示教器手动动一下）
- [ ] 急停按钮在右手边，按下去能停
- [ ] 标定板装在法兰上，掰不动
- [ ] `selftest` PASS
- [ ] 板子自检通过（12/12 码、≥12/16 角点、RMS < 0.6 px）
- [ ] 机器人周围清理干净（自动采集会走 25 组姿态，别撞到东西）

---

## 下一步

→ [03 · 采集标定样本](03-collect.md)
