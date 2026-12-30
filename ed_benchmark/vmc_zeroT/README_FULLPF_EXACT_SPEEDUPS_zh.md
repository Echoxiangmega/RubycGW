# Pfaffian VMC：精确投影及 SR 提速（2026-12-31）

当前优化不减少对称性操作、扇区、样本数或梯度参数。涉及精确 Pfaffian minor、
共享 Jastrow 导数、raw 单图像核以及实数形式 SR 的运算复用。对于满 72/144/288-site
投影，局域能量及梯度仍包含每个对称性图像；只有与 72 周期参数严格相容的扇区
才可利用 quotient。release 使用完整空间。

## 求解稳定性

默认绝对 SR shift 不变。近收敛 sample CG 达到原设最大迭代数后，若检查残差不超过
16 倍目标容差，可在限定额外步数内继续；所有候选仍需通过原始参数空间的残差。
失败时保留有用候选作为参数 CG 初值；真正病态的问题保留自适应 damping 机制，并报告
有效 shift、重试次数。auto 在实际行数大于 direct-dual 上限、但小于参数数目时也可选
sample CG，不再遗漏 2049–4095 行的过渡区。显式 diagonal 选择保持不变。

## 实测对照（AMD EPYC 7763，3 CPU）

2026-12-31 同一机器、theta、随机流，V/t=4，n=11/36，t1=-0.5,t2=+0.5，
512 samples、8 chains、sweep55、单步（未计 JIT）。旧 e8c928e 与第一轮精确核比较：

| sites | raw 旧→新 (s) | quotient 完整物理 little-group 投影旧→新 (s) |
|---|---:|---:|
|72|0.308→0.240|0.994→0.686|
|144|0.527→0.489|1.238→1.069|
|288|1.400→1.187|14.604→13.343|

六组采样终点 SHA 一致，能量最大差约 2.78e-17。计时不是大样本外推。

288-site/88粒子、72周期 raw，8192 samples、32 chains、sweep124、burn6、thin1、
3 CPU、energy control、global move probability0.05，单步实际训练：

| 项 | 原实现 | 新实现 |
|---|---:|---:|
|总壁钟 (s)|148.15|61.36|
|SR (s)|115.27|28.19|
|有效 shift|5.0（显式重试）|0.05（原要求）|
|独立参数空间残差|满足适应后方程|9.617e-7|
|接受步长范数|0.017646|0.030332|

同一采样终点及 E/N=-0.2123607031718877。新 sample CG416次，在原 shift 完成，
旧 sample CG400次后失败并转参数 CG，随后增大 damping。**这是目标 shift 稳定求解的
改善，不是完全相同 theta 更新的 2.41 倍加速，不保证所有训练步骤都获得此比例。**
对应共享采样池的候选能量检查接受值分别 -0.22006450 和 -0.22034751 t/site，不能把
这些同池候选能量当作独立最终能量。

以下为新实现真实投影路径单步绝对耗时（不同预算，不可跨行当作加速比）：
| sites | 种子/阶段 | images | samples | SR(s) | 全步骤(s) |
|---|---|---:|---:|---:|---:|
|144|LC opposite release, Q=(0,1/2), lg_A1+TR|48|4096|2.16|53.02|
|288|LC opposite quotient, K/lg_A2|72|1536|0.435|88.58|
|144|CO even release|48|2048|1.06|28.56|
|288|CO even release|288|256|0.063|45.72|
|288|CO even quotient|72|1024|0.104|43.95|

第一行有 2392 个真实样本空间行，经新 auto gap 路径 48 次 CG，残差 4.11e-7；
其余使用直接小矩阵解法，残差 <3e-15。所有实际案例保持 shift=.05 并接受更新，
不是长时间训练收敛结果。288 完整投影的局域能量/导数及能量 acceptance 重测远比 SR 慢。
这些历史计时为独立 checkout 中记录的实际单步结果，原 JSON 因云环境重置未保留；
下列入口可重跑，硬件和软件版本会影响耗时。

## 复现

在仓库根目录，依赖 NumPy/SciPy/Numba/threadpoolctl：
```bash
python ed_benchmark/vmc_zeroT/benchmark_fullpf_exact_speedups.py \
  --output pf_raw_288.json --sites 288 --phases raw --samples 8192 \
  --chains 32 --micro 124 --burn 6 --thin 1 --threads 3 --repeats 1 \
  --control energy --global-probability .05
python ed_benchmark/vmc_zeroT/benchmark_fullpf_exact_speedups.py \
  --output pf_lc144_release.json --sites 144 --phases release \
  --projector physical --momentum 0,1/2 --point lg_A1 --samples 4096 \
  --chains 32 --micro 124 --burn 6 --threads 3 --repeats 1 \
  --control energy --global-probability .05 --release-jitter .005
python ed_benchmark/vmc_zeroT/benchmark_fullpf_exact_speedups.py \
  --output pf_lc288_projected.json --sites 288 --phases projected \
  --projector physical --momentum K --point lg_A2 --no-tr \
  --samples 1536 --chains 32 --micro 55 --threads 3 --repeats 1 --control energy
```
注意 K 与 K' 是共轭扇区，不强行 TR 实波函数。程序输出 CPU/墙钟、有效 shift、源文件 SHA、
采样终点 SHA、物理标签等；需要另外运行 baseline checkout 才能排除机器负载差异。
上述 144/288 命令是同类路径复现，若改变初始化 jitter 或采样 budget，不保证复现历史秒数。

回归测试：test_fullpf_exact_speedups.py、test_fullpf_sr_preconditioner.py、
test_periodic72_restricted.py、test_real_tr_sr.py、test_fullpf_projected_correlations.py。
这些覆盖 Pfaffian ratio/节点回退、实及复形式 SR、物理投影与关联测量。

## 新一轮实际 144-site 匹配对照

在云环境重启后再次运行 Γ/lg_A1+TR 的 CO even release（48 个完整图像），
8192 samples、32 chains、sweep124、burn6、energy control、3 CPU。相同参数与
随机流，2322 unique rows，恰好落在原 auto 的遗漏区间。

| 指标 | d1aa45d | 798805a gap 修正 |
|---|---:|---:|
| 总壁钟 (s) | 54.03 | 44.90 |
| SR (s) | 11.71 | 0.758 |
| CG iterations | 624 | 40 |
| 请求 shift | .05 | .05 |
| 实际 shift | .5（重试） | .05（无重试） |
| 实际方程残差 | 9.24e-7 | 1.75e-7 |
| 原 shift 残差 | 2.36e-5（未达标） | 1.75e-7 |
| 候选 ESS | .96535 | .96482 |

相同采样终点 SHA=5b2a479769398778e5f71037dfb265a2afa49b1c845d418264b2d372ae4c3045，
相同 E/N=-0.1916777202052258。两者均接受更新且没有 backtrack。旧解增加了正则化，
新解直接保留请求 shift，因此不能说更新方向逐位相同；同池候选能量
-0.20403514 与 -0.20417345 t/site 不作基态结论。SR 约15.45倍加速，整个训练步骤
约1.20倍（不同运行时 CPU 负载可能影响非 SR 计时）。

同时 LC opposite release Q=(0,1/2)/lg_A1+TR，4096 samples、1131 unique，48 images，
总25.12s，SR0.444s（Woodbury，残差1.34e-15，无需改变 shift=.05）。两次均为真实
完整投影计算，但使用固定的 benchmark 初始化参数，而不是收敛的生产 checkpoint。

匹配结果 JSON（含端点 SHA、源文件 SHA、采样与 SR 统计）：
`reference_results/fullpf_exact_speedups_20261231/`。
复现用上面的 144 命令，再将 `--samples 8192 --seed ps_co_even --momentum gamma`。
benchmark 的 release-jitter 是固定随机流的全参数加性扰动，专用于构造非平凡测试状态，
不是生产 driver 保持 Jastrow/backflow 不变的垂直于周期约束的 release 扰动。

### 进一步的 raw 采样缓存

保持同一个均匀/平衡 proposal、同一个随机数及原 Metropolis 规则。
raw 内层复用占据 mask 和候选 backflow 行缓冲，只更新源/目的
密度变化影响的条目；拒绝时恢复占据。实际 144/288-site 的
8192 samples、32 chains、sweep124、3 CPU 四组重放完整样本
序列和接受/重建计数均相同。144 uniform raw 11.69→10.28s；
288 uniform 35.32→34.45s。balanced/filter 路径改善不稳定
（144 11.50→11.03s，288 22.57→22.86s）。这只是采样核耗时，
不是每一步 VAP 的倍数。验证和原始记录在
`reference_results/slater_symmetry_speedups_20261231/pf_rowcache_8192.jsonl`。

### 可选的 early mixed SR（默认关闭）

`SR_MIXED_ITERATIONS=300`（或仅 raw 用
`RAW_SR_MIXED_ITERATIONS=300`）在前若干 sample-CG 迭代中使用
单精度的紧凑 Jacobian 副本；原始 FP64 力、阻尼、完整残差验收
和能量控制不变。低精度结果在接受前用原矩阵校正并检查，
超出 `MAX_MIB`、溢出或未收敛时自动回到原 shift 的 exact solver。
只影响可进入 sample-CG 的情形。默认 0 不改变旧 checkpoint key；
非默认数值轨迹允许有求解容差内差异，建议新 OUT_ROOT。
实际 288 raw 8192 步 54.70→53.07s（SR26.27→24.21s），
144 full TR VAP 39.32→38.72s（SR .773→.616s），原方程残差均 <1e-6、
同一采样终点与初始能量，更新差约 1e-7 相对；额外内存约640/182 MiB。
因此只在 SR 成为明显瓶颈且有多余内存时建议尝试，不默认开启。
`reference_results/sr_preconditioners_20261231/` 有固定设计/实际整步记录
与失败重试、内存/溢出检查及原 SR 回归。

独立 `remeasure_vmc_competitors.py orders`（Slater/PF 共用）
保持原物理扇区，支持训练之外较长的 sweep、thin，且只测 LC/CO/CDW。
新的 normalized summary 同时报告 Gamma LC 两电流直接算符乘积
（含/去掉同三角形项）及 CO/CDW 固定模式的 frame ESS/Rhat；
不要把能量 Rhat 当作所有序参量的混合保证。详见 Slater README
及 `reference_results/slater_symmetry_speedups_20261231/` 回归。
