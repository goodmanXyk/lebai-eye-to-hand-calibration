# 眼在手外手眼标定 · 乐白 LM3-L1 + RealSense D435

一套**从零可复现**的眼在手外（eye-to-hand）手眼标定流程：
做标定板 → 检查相机和机械臂 → 采集样本 → 解算 + 精修 → 物理走点验证 → 拿到 `T_base_cam`。

适合：**相机固定不动、标定板装在机械臂末端**的所有场景（乐白 LM3-L1 + D435 是实测配置，
别的乐白型号 / D415 / D455 同样适用，改 IP 和板子参数即可）。

> 本文数字来自 2026-12-09 的现场标定 + 2026-12-14 用全部 41 组样本做的全量复核，
> 记录（含首版与复核版的对比）见 [docs/07-results.md](docs/07-results.md)。
>
> 标定完之后用它做抓取的代码在另一个仓库：
> [lebai_yolox_pick](http://gitlab.fai.xin/robot-dev/CZ_zhanting/lebai_yolox_pick)
> （YOLOX 检测 + 乐白机械臂抓取，内置了本次的 `T_base_cam`）。

---

## 1. 这套流程能到什么精度

| 指标 | 值 | 含义 |
|---|---|---|
| 采集样本 | **41 组**（两轮独立采集合并：16 + 25） | 全部 16/16 内角点 |
| 精修后重投影 RMS | **0.91 px** | 板子几何 + 图案质量 + 检测的综合指标 |
| 一致误差 | **2.46 mm / 1.42°** | `T_flange_board` 在 41 组样本间的散度 |
| 留一交叉验证 | **4.63 mm** | 用 40 组标定、预测剩下那组（最接近真实精度） |
| 三份独立结果互差 | **0.84 ~ 1.59 mm** | 16 组 / 25 组 / 41 组分别解，互相只差一点点 |
| 现场修正项 | `(5, 5, 0) mm` | 在工作台面高度上补的基座系平移 |
| 物理验证 | **12/12 个码中心全部到位** | 机械臂用 TCP 走到每个码中心上方 |

**结论**：工作台面附近 **±2 mm 量级**。够做「看到 → 过去抓」的粗定位，
不够做精密装配（那要上视觉伺服/二次精定位）。

---

## 2. 需要什么

### 硬件

| 项 | 要求 |
|---|---|
| 相机 | Intel RealSense D435（本流程只用 RGB，深度不用） |
| 机械臂 | 乐白 LM3-L1（其它乐白型号同理），能读到法兰位姿 |
| 标定板 | 5×5 格 @28 mm，码 21 mm，`DICT_5X5_100`，板面 140×140 mm（见 `hardware/`） |
| 相机支架 | 固定不动，能俯视工作区；**整个标定过程中不能碰** |

### 软件

```powershell
conda create -n eye2hand python=3.12 -y
conda activate eye2hand
pip install -r requirements.txt
```

关键依赖：`opencv-contrib-python`（**必须 contrib 版**，`aruco` 在里面）、`pyrealsense2`、
`lebai-sdk`、`nest-asyncio`、`numpy`、`pillow`。版本见 `requirements.txt`（实测锁定版本，
`requirements-lock.txt` 是完整环境快照）。

---

## 3. 五步走完（全过程约半天）

```
① 做板          ② 查链路           ③ 采样本          ④ 解算+精修        ⑤ 物理验证
hardware/   →   probe + selftest  → collect_auto  →  solve + refine  →  verify_centers
打印/3D打印      相机+机械臂通不通    约 5 分钟        1 分钟            最花时间
```

| 步骤 | 做什么 | 详细文档 |
|---|---|---|
| ① | 3D 打印（双色）或 A4 纸板，打完先自检 | [docs/01-board.md](docs/01-board.md) |
| ② | 装好相机、连上机械臂、确认欧拉角顺序 | [docs/02-setup.md](docs/02-setup.md) |
| ③ | 机械臂摆 25 组姿态自动采（或手动 16 组） | [docs/03-collect.md](docs/03-collect.md) |
| ④ | 闭式解 → 联合重投影精修 | [docs/04-solve.md](docs/04-solve.md) |
| ⑤ | 机械臂走到每个码中心，眼睛看偏多少 → 修 trim | [docs/05-verify.md](docs/05-verify.md) |

命令速查（在仓库根目录执行）：

```powershell
python tools/handeye_calib.py selftest                      # 不用硬件，先证明数学是对的
python tools/check_board.py --manual --n 8                  # 板子打印质量自检
python tools/handeye_calib.py probe --ip 192.168.10.89      # 30 秒查链路
python tools/collect_auto.py --ip 192.168.10.89 --dry-run   # 先看计划，不动机械臂
python tools/collect_auto.py --ip 192.168.10.89 --go        # 真采（手放急停上）
python tools/handeye_calib.py solve                         # 闭式解 + 诊断图
python tools/refine_handeye.py                              # 精修（务必跑）
python tools/verify_centers.py --dry-run --ref tcp --height 8   # 先看目标点
python tools/verify_centers.py --go --ref tcp --height 8 --yaw  # 真走
```

---

## 4. 本次标定结果

相机在机器人基座系下的位姿（`calibration/handeye.json`）：

```text
T_base_cam = [[ 0.999361, -0.023448, -0.026965, -0.045362],
              [-0.024955, -0.998064, -0.056975, -0.494010],
              [-0.025577,  0.057611, -0.998011,  0.907599],
              [ 0,         0,         0,         1       ]]
```

即相机光心在基座系下的位置约 **(-45, -494, 908) mm**，俯视工作台面约 900 mm 高；
姿态是「X 朝右、Y 朝下、Z 朝前」，其中相机的 Y 轴与基座 Y 轴**反向**
（取决于相机绕光轴的安装方向；本次俯视安装就是这样，换安装方向要重新确认）。

物理验证：12 个码中心全部对准（照片见 `docs/images/verify_marker_*.png`），
走点后补的现场修正 **`(5, 5, 0) mm`**。走点是在 12/09 首版矩阵上做的，
它与上面这版（12/14 全量复核）只差 **0.4 mm**，trim 对两版都适用。

> 完整的 5 轮 trim 迭代过程、每一轮为什么偏，见 [docs/07-results.md](docs/07-results.md)。

---

## 5. 目录

```
.
├── hardware/     标定板 STL（双色 3D 打印）/ A4 纸板打印文件
├── tools/        全部脚本（板子自检、采集、解算、精修、走点验证）
├── calibration/  标定结果（进 git）：handeye.json + 诊断图 + 精度记录
├── docs/         教程分册（01 板 → 02 环境 → 03 采集 → 04 解算 → 05 验证 → 06 坑 → 07 记录）
└── data/         运行产物（git 忽略）：采样图、中间结果、走点照片
```

| 脚本 (`tools/`) | 作用 | 要硬件吗 |
|---|---|---|
| `make_charuco_board.py` | 生成 A4 纸板（1:1，带 100 mm 标尺） | 不用 |
| `check_board.py` | 打印出来的板子成像质量自检 | 相机 |
| `handeye_calib.py selftest` | 合成数据自检（数学 / 欧拉顺序） | 不用 |
| `handeye_calib.py probe` | 相机 + 机械臂链路检查、TCP 偏置 | 相机+机械臂 |
| `handeye_calib.py collect` | 手动采集（每组回车） | 相机+机械臂 |
| `collect_auto.py` | 自动采 25 组预设姿态 | 相机+机械臂 |
| `handeye_calib.py solve` | 闭式解（Tsai）+ 欧拉顺序自检 + 诊断图 | 不用（读样本） |
| `refine_handeye.py` | 联合重投影非线性精修（**必跑**） | 不用（读样本） |
| `verify_centers.py` | 物理走点验证 + 现场修正 | 相机+机械臂 |

---

## 6. 三个必须懂的约定

1. **`T_A_B` = 把 B 系的点变到 A 系**（`p_A = T_A_B @ p_B`）。全仓库统一，不会出现
   `T_cam_base` 这种反着的名字。
2. **乐白位姿的欧拉角是 ZYX**，不是轴角。用「指令姿态 vs 实测姿态」验证过：
   ZYX 解释下相对旋转只差 0.16°，轴角解释差 131°。搞错会让标定误差到 10 mm 级。
   欧拉顺序在 `solve` 阶段还会自动扫一遍确认。
3. **眼在手外，`cv2.calibrateHandEye` 要传 `inv(T_base_flange)`**，返回的才是
   `T_base_cam`。传反了会得到「能跑但完全不准」的结果——工具里已经处理好了，
   自己写代码时务必注意。

---

## 7. 注意

- **相机绝对不能动**（多关节悬臂最容易碰）。碰一下就要重标。
- **标定板装夹必须刚性**。板子在支架上能晃 0.5 mm，标定就废了。
- 换/拆夹爪**不需要**重标手眼，只要重新确认 TCP（`probe` 会打印 TCP 相对法兰的偏置）。
- **TCP 长度不在脚本里写死**：`collect_auto.py` / `verify_centers.py` 都是从
  `actual_flange_pose` 和 `actual_tcp_pose` 现场算 `T_flange_tcp`。换夹爪只改机器人里的
  TCP 配置即可（本机实测法兰→指尖 **174 mm**；旧文档的 200 mm 是旧配置，已更正）。
- 乐白读位姿用 `get_kin_data()['actual_flange_pose']`（不受机器人里 TCP 配置影响），
  单位 m / rad。
- 采集前先把机械臂挪开再拍板子，否则手臂/夹爪遮挡会让 12 个码只检出 9~10 个。
- 现场修正量 `T_BASE_CAM_TRIM_MM` 只对**当前工作台面高度**有效；换高度要重新走点确认。

---

## 8. 常见问题

见 [docs/06-faq.md](docs/06-faq.md)：采集漏检、码太小、反光、欧拉角、Y 轴反向、
参考位姿漂移、闭式解方法差异、板子松动……
