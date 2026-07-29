# 论文公式与代码位置

对应论文：

> *Robust UAV Beamforming Under Pointing Jitter Using Self-Centered Covariance
> Reconstruction*, IEEE Signal Processing Letters, 2026.

| 论文内容 | 代码实现 |
|---|---|
| 式（1），ULA 导向矢量 | `uav_beamforming.array.steering_vector` |
| 式（2），阵列快拍模型 | `uav_beamforming.simulation.generate_snapshots` |
| 式（3），真实 INCM | `SnapshotBatch.true_incm` |
| 式（4），指向抖动区间 | `uncertainty_half_width_deg` |
| 式（5），输出 SINR | `uav_beamforming.beamformers.output_sinr_db` |
| 式（6），样本协方差 | `SnapshotBatch.sample_covariance` |
| 式（7），泄漏判据 | `estimate_self_center` |
| 式（8），自中心排除区间 | `reconstruct_self_centered_incm` |
| 式（10），正则化 Capon 谱 | `regularized_capon_spectrum` |
| 式（11），局部角度扫描 | `estimate_self_center` |
| 式（12），噪声基底扣除 | `reconstruct_self_centered_incm` |
| 式（13），重构 INCM | `reconstruct_self_centered_incm` |
| 式（15），一阶导数 | `steering_derivative` |
| 式（16），二阶导数 | `steering_second_derivative` |
| 式（22），约束 MVDR | `derivative_constrained_mvdr` |

## 配置文件中的论文参数

- 16 阵元半波长间距均匀线阵；
- 期望信号标称方向 `10 deg`；
- 默认干扰方向 `-30 deg` 和 `60 deg`，每个干扰的 INR 为 `30 dB`；
- 空间白噪声方差为 `1`；
- 指向抖动服从以角度为单位的零均值高斯分布；
- Capon 和 INCM 扫描范围为 `[-90, 90] deg`，间隔 `0.5 deg`；
- 不确定区间半宽为 `max(3 sigma_delta, 6 deg)`；
- 局部扫描范围为 `theta_0 +/- 8 deg`；
- 泄漏门限为 `tau = 0.3 Delta_0`；
- Capon 对角加载为 `0.01 trace(R_hat) / M`；
- 权重范数上界 `eta = 5`。

## 复现时保留的显式约定

论文给出了 `epsilon_b = 0.15`，但没有单独列出式（22）中导数约束 `delta` 的数值。
因此 `configs/paper.json` 将 `derivative_bound` 作为可见配置项。本项目通过配对
Monte Carlo 校准，在与最优平均输出 SINR 相差 `0.25 dB` 的候选值中选择最小值，
最终使用 `delta = 20`。该值是本项目的复现约定，不作为论文原始绘图参数。

论文的干扰源数量实验没有列出新增干扰源的全部角度。因此配置文件中的角度池是本项目的
明确约定，并随结果文件保存。

每次 Monte Carlo 试验只采样一次实际期望信号方向，并在该次试验的全部快拍中保持不变，
对应论文中的实现级模型 `theta = theta_0 + Delta`。
