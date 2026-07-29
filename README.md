# 无人机指向抖动下的鲁棒波束形成

这个仓库是我把论文《Robust UAV Beamforming Under Pointing Jitter Using Self-Centered
Covariance Reconstruction》整理成可运行 Python 代码的版本。在完成论文算法复现后，
我又加了一组摄像头测角实验，用真实视觉轨迹更新波束形成的目标方向。

仓库里的实验分成两部分：

- 论文复现：16 阵元均匀线阵、指向抖动、强干扰、INCM 重构和导数约束 MVDR；
- 视觉先验实验：普通摄像头采集目标方位角，驱动仿真 16 通道阵列完成逐时间窗评测。

论文信息：

> S. Chen, X. Zhang, S. Li, Z. Wang, and W. Deng, “Robust UAV Beamforming Under
> Pointing Jitter Using Self-Centered Covariance Reconstruction,” *IEEE Signal
> Processing Letters*, vol. 33, 2026.
> [DOI: 10.1109/LSP.2026.3692443](https://doi.org/10.1109/LSP.2026.3692443)

论文 PDF 没有放进仓库。公式与代码的对应关系见
[`docs/PAPER_MAPPING.md`](docs/PAPER_MAPPING.md)。

## 我实现的内容

- 均匀线阵导向矢量及其一、二阶角度导数；
- 带指向抖动、强方向干扰和有限快拍的窄带阵列仿真；
- 正则化 Capon 空间谱与自中心期望信号排除区间；
- 干扰加噪声协方差矩阵重构；
- MVDR、样本协方差 MVDR 和导数约束 MVDR；
- 论文场景的 Monte Carlo 扫描与结果校验；
- ArUco 摄像头测角及角度先验估计；
- 固定指向、视觉指向、错误视觉指向和理想参考的同快拍对照；
- 多次摄像头实验的自动汇总、JSON 记录和绘图。

## 论文复现结果

完整实验使用 `configs/paper.json` 中记录的参数和试验次数：SNR 扫描每个点 100 次，
抖动扫描每个点 50 次，快拍数扫描每个点 30 次。

| 条件 | SC-CICR-DCMVDR 输出 SINR |
|---|---:|
| `SNR=10 dB`、`sigma_delta=3 deg`、`N=100` | **20.82 dB** |
| 抖动标准差从 `1 deg` 增至 `6 deg` | **21.31 至 19.84 dB** |
| 仅使用 `10` 个快拍 | **20.86 dB** |
| `4` 个干扰源，`INR=30 dB` | **20.56 dB** |
| `2` 个干扰源，`INR=40 dB` | **20.56 dB** |

![输出 SINR 随输入 SNR 变化](artifacts/paper_full/snr_sweep.png)

![不同指向抖动下的输出 SINR](artifacts/paper_full/jitter_sweep.png)

全部数值保存在
[`artifacts/paper_full/results.json`](artifacts/paper_full/results.json)。
图中只画了仓库内已经实现并测试的三种方法：理想协方差 MVDR、标称方向样本协方差 MVDR
和 SC-CICR-DCMVDR。我没有为了补齐论文图例而引入未经核对的第三方基线实现。

## 摄像头指向先验实验

我用普通摄像头和 ArUco 标记采集了三条独立的动态方位轨迹。程序按 0.5 秒划分时间窗，
在每个时间窗内估计视觉指向和角度波动，再用该角度驱动同一个 16 阵元窄带阵列模型。

每个时间窗复用完全相同的阵列快拍，分别计算：

1. 固定在初始控制角的波束形成；
2. 使用当前视觉指向的波束形成；
3. 使用人为偏移 20° 的错误视觉指向；
4. 使用仿真真实协方差和真实角度的参考结果。

三次实验汇总如下：

| 指标 | 结果 |
|---|---:|
| 摄像头角度观测数 | **1,080** |
| 波束形成时间窗数 | **80** |
| 有效轨迹总时长 | **39.12 s** |
| 视觉先验输出 SINR | **21.26 ± 0.03 dB** |
| 相对固定指向的提升范围 | **8.22 至 19.04 dB** |
| 相对固定指向的平均提升 | **14.06 dB** |
| 相对错误视觉指向的平均提升 | **34.12 dB** |
| 与理想仿真参考的平均差值 | **0.73 dB** |

![三次摄像头指向先验实验](artifacts/visual_prior_summary/summary.png)

逐次结果、输入统计和实验配置保存在
[`artifacts/visual_prior_summary/summary.json`](artifacts/visual_prior_summary/summary.json)。
原始角度 CSV 没有提交到仓库。

三次实验中，视觉先验的输出都保持在 21.2 dB 左右。固定指向的结果随运动轨迹变化，
因为目标接近初始控制角时仍可获得较高增益，离开初始方向后则出现明显失配。
错误指向对照用于确认提升确实来自正确的目标方向，而不是来自额外增加了一个约束。

### 这组实验的边界

摄像头方位轨迹是真实采集的；16 通道窄带阵列快拍、干扰信号和参考协方差来自仿真。
因此它是一组视觉测角参与阵列算法的半实物实验，不是同步摄像头与物理阵列的飞行测试。
目前摄像头水平视场角由命令行给定，还没有使用相机内参标定；遮挡和低置信度场景也没有
包含在这三次实验中。

## 环境安装

建议使用 Python 3.11：

```powershell
conda create -n uav_beamforming python=3.11 pip -y
conda activate uav_beamforming
python -m pip install -e ".[dev,vision]"
```

## 复现论文实验

快速检查会减少 Monte Carlo 次数：

```powershell
python -m uav_beamforming reproduce --quick
```

运行完整实验并校验保存的结果：

```powershell
python -m uav_beamforming reproduce
python -m uav_beamforming verify-results
```

## 运行摄像头实验

先生成带白色静区的 ArUco 标记，然后采集 15 秒角度轨迹：

```powershell
python -m uav_beamforming make-marker --output data/aruco_0.png
python -m uav_beamforming camera-track --duration 15
```

摄像头输出 CSV 格式为：

```text
timestamp_s,angle_deg,confidence
0.00,9.8,0.95
0.04,10.2,0.94
```

将角度轨迹接入阵列仿真：

```powershell
python -m uav_beamforming run-visual-prior `
  --csv data/pointing_track.csv `
  --window-duration 0.5 `
  --output-dir artifacts/visual_prior
```

汇总多次实验：

```powershell
python -m uav_beamforming summarize-visual-prior `
  --results artifacts/visual_prior/results.json `
            artifacts/visual_prior_trial2/results.json `
            artifacts/visual_prior_trial3/results.json
```

`run-visual-prior` 输出完整的数据来源说明。视觉角度来自外部 CSV；每个时间窗的四种方法
使用同一批仿真阵列快拍，避免随机数据差异影响对照结果。

## 论文中未明确给出的参数

论文给出了 `epsilon_b = 0.15` 和 `eta = 5`，但没有单独列出式（22）中导数约束
`delta` 的数值。我把它保留为 `configs/paper.json` 中的显式配置项，没有将其硬编码成
论文参数。

本项目采用配对 Monte Carlo 实验选择 `delta = 20`：在抖动标准差 `1/3/6 deg`、
快拍数 `20/100/500` 的组合上扫描候选值，选择与最优均值相差不超过 `0.25 dB`
的最小候选值。该值距离性能平台约 `0.19 dB`，同时导数约束仍处于有效状态。
这是我在复现项目中采用的校准值，不代表论文绘图时未公开的原始设置。

重新运行校准：

```powershell
python -m uav_beamforming tune-delta
```

校准结果保存在
[`artifacts/calibration/derivative_bound_selection.json`](artifacts/calibration/derivative_bound_selection.json)。

论文在干扰源数量由 1 增至 4 的场景中没有列出所有新增干扰角度，因此
`scenario_3_angle_pool_deg` 是本项目明确记录的实验约定。

## 目录

```text
configs/                  论文实验参数
src/uav_beamforming/      阵列模型、协方差重构、波束形成与命令行入口
tests/                    数值计算和数据接口测试
docs/PAPER_MAPPING.md     论文公式与代码位置对应表
artifacts/paper_full/     完整 Monte Carlo 结果
artifacts/visual_prior_summary/  三次摄像头实验汇总
```

## 测试

```powershell
ruff check .
ruff format --check .
pytest
```
