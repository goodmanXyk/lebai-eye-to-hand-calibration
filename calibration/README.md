# calibration/ —— 标定结果（进 git，不会丢）

这个目录放**这次的标定结果**，是标定流程的最终产物。抓取/验证程序都从这里读矩阵，
不要手抄矩阵到代码里（抄错一位就是几厘米偏差，还很难发现）。

> 除了 `handeye.json`（`refine_handeye.py` 每次运行都会自动更新）之外，其余文件都是
> **人工拷贝的存档副本**：脚本只写 `data/handeye/`，需要留档时按同样的文件名拷过来。
> 也就是说，重跑脚本后 `data/` 里的文件会变，`calibration/` 里除了 `handeye.json` 都不会自动跟着变。

| 文件 | 内容 | 谁读它 |
|---|---|---|
| `handeye.json` | **主结果**：`T_base_cam` 4×4 矩阵 + 精度指标 + 现场修正记录 | `tools/verify_centers.py`、抓取程序 |
| `handeye_report.png` | 诊断图：每个样本的残差、`T_flange_board` 一致性散点 | 人看 |
| `result.json` | `solve` 阶段的结果（Tsai 闭式解、逐样本残差、欧拉顺序扫描） | 人看 / 排查 |
| `refine_report.json` | `refine` 阶段的结果（5 种方法矩阵、精修前后 RMS、一致误差、留一误差） | 人看 / 排查 |
| `verify_centers.json` | 物理走点验证记录（12 个码中心的目标坐标） | 人看 |
| `intrinsics.json` | 本次用的 D435 彩色内参（fx/fy/cx/cy + 畸变） | 人看 |
| `reference_pose.json` | 本次采集前用的参考位姿（法兰位姿，m / rad） | 人看（复现起点用） |
| `home_pose.json` | 收工/起始位姿（法兰 + TCP + 关节角 + 夹爪状态） | 人看（复现起点用） |

> `home_pose.json` 记录于 2026-12-09，当时机器人里 TCP 配置是 200 mm；
> 2026-12-14 实测法兰→TCP 为 **174 mm**。文件里的 flange 位姿不受影响，
> TCP 相关字段保留原始记录，另加了 `tcp_correction` 段说明差异与影响。

## handeye.json 怎么读

```python
import json
import numpy as np

with open("calibration/handeye.json", encoding="utf-8") as f:
    T_base_cam = np.array(json.load(f)["matrix"], dtype=float)   # 4x4，单位 m / rad
```

约定：**`T_A_B` 表示「把 B 系的点变到 A 系」**，即 `p_base = T_base_cam @ p_cam`。
相机系是 RealSense 光学系：X 右 / Y 下 / Z 前（不是 OpenGL 那套）。

`handeye.json` 里还有两个**历史字段**，看你手上这份是什么时候跑的：

- `calibrated_at`：这份矩阵的生成时间；
- `first_calibrated_at` / `history`：首版标定（2026-12-09）的时间、矩阵和指标。
  物理走点验证是在首版矩阵上做的，两版只差 0.4 mm，trim 对两版都适用。

## 什么时候需要更新这里

| 操作 | 要重标吗 |
|---|---|
| 相机被碰了 / 挪了 / 换了支架 | **要**，重跑 docs/03~05 |
| 换了夹爪 / 拆装夹爪 | **不用**，但 TCP 要重新确认（`handeye_calib.py probe` 会打印） |
| 换了标定板（重新打印/换了尺寸） | **要**（板子参数变了） |
| 换了机械臂或机器人基座挪了 | **要** |
| 工作台面高度变了 | 不用重标，但现场修正量可能要重新走点确认 |

重标之后 `tools/refine_handeye.py` 会**自动覆盖** `handeye.json`（矩阵 + 指标），
其中 `verified` 段（人工走点记录）会保留——重标后记得重新走点并把结果补进去。

## 现场修正量（trim）

标定出来的矩阵在**工作台面高度**上可能还有 1~2 mm 的系统性平移偏差（相机畸变、
标定板厚度、样本分布都会贡献）。我们不重标，而是加一个**基座坐标系下的平移修正**：

```python
# tools/verify_centers.py 顶部
T_BASE_CAM_TRIM_MM = [5.0, 5.0, 0.0]      # [dx, dy, dz]，单位 mm
```

这个修正量是**对着实物走点、用眼睛迭代出来的**（本次迭代了 5 轮，过程见
[docs/07-results.md](../docs/07-results.md)）。它只在这个工作台面高度上成立；
换高度（比如抓更高的物体），建议重新走一遍 `verify_centers.py` 确认。
