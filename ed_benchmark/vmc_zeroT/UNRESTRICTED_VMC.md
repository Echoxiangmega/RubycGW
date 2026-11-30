# 全实空间 Ruby VMC：BFGS / SR 对照

沿用旧 **Ns=18*L1*L2** 几何、取消超胞平移约束的生产扫描，使用
[UNRESTRICTED_SUPERCELL.md](UNRESTRICTED_SUPERCELL.md)；包含最终关联量与两种随机初态。

只比较 Pfaffian 的不同 BFGS depth，可直接用专用脚本：
[PFAFFIAN_DEPTH_COMPARISON.md](PFAFFIAN_DEPTH_COMPARISON.md)。

本入口直接优化全系统复数 Slater 轨道或反对称配对矩阵，不固定变分超胞、
动量分块、C3、CO/LC/SDW 图案或配对的 s/d/f 对称性。保留有限系统的物理 PBC。
这是 NumPy/SciPy CPU 实现，不依赖 JAX、NetKet。

本地 Python 3.10+ 环境可用 `python -m pip install numpy "scipy>=1.14" matplotlib psutil`
安装依赖。Windows 使用 psutil 统计 RSS，不依赖 Unix 的 resource 模块。
在仓库根目录的 PowerShell 可运行以下完整小尺寸 benchmark；命令保持单行以免和 Bash 的续行符混淆：

```powershell
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
python ed_benchmark/vmc_zeroT/run_unrestricted_vmc.py --L1 2 --L2 2 --filling 1/4 --V-values 1.5 --ansatz both --optimizer both --ed --steps 60 --samples 1024 --chunk-size 128 --output results/unrestricted_2x2_laptop
```

也可以先用 `--steps 5 --samples 256` 和一个新 output 目录做快速检查。

已运行的 24-site ED 对照、时间/内存表、曲线和参数存档：
[reference_results/unrestricted_2x2/README.md](reference_results/unrestricted_2x2/README.md)。

## 几何和变量

**这里 L1、L2 是六格点物理原胞的重复数：Ns=6*L1*L2。**
2x2 为 24 格点，1/4 filling 为 6 粒子；4x4 为 96 格点，24 粒子。
旧 `run_supercell_vscan.py` 的 ring3 定义（Ns=18*L1*L2）保持原样；不要把两套
L 参数或旧检查点直接混用。本入口要求 L1,L2>=2，以避免不同图键在极小周期边界上重合。

固定 Nf 后，`slater` 优化任意复数 Q[Ns,Nf]；`pfaffian` 优化 F[Ns,Ns] 的复数上三角，
下三角由 F=-F.T 确定（转置不取共轭）。偶数粒子的振幅为 Pf(F_occ)。不通过少量
辅助场或每步 BdG 对角化间接优化 F。Pfaffian 目前要求偶数 Nf。

两者使用同一组实密度 Jastrow，以及可选的四个复数线性 backflow 参数：

    T(n) = I + sum_k eta_k B_k diag(n-Nf/Ns)
    Slater:   det[(T(n)Q)_occ] * exp(J(n))
    Pfaffian: Pf[(T(n) F T(n).T)_occ,occ] * exp(J(n))

默认四个 backflow 通道为 t_A,t_B,t1,t2；`--backflow none` 关闭。
Jastrow 默认区分 t/t1/t2 三类图键和四个非键距离壳层。
Slater 可通过 F=Q J0 Q.T 嵌入 Pfaffian（J0 为可逆反对称矩阵），因此后者不是
只允许配对态的专用通道。但它仍然有变分偏置，不是任意多体波函数。

## 24-site 与 ED 比较

在仓库根目录：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python ed_benchmark/vmc_zeroT/run_unrestricted_vmc.py \
  --L1 2 --L2 2 --filling 1/4 --t 1 --t1 -0.5 --t2 0.5 \
  --V-values 1.5 --ansatz both --optimizer both --seeds random \
  --steps 60 --samples 1024 --chunk-size 128 --ed \
  --output results/unrestricted_2x2_mc
```

固定 N=6 的 ED 维数是 C(24,6)=134596。`--ed` 先计算参考本征态，**训练仍然是 MC**，
结束后对最后一步波函数精确求和，给出无 MC 测量噪声的能量、能量方差和对已解析
ED 基态子空间的 fidelity。若求出的所有 ED 本征值均简并，会明确标记基态子空间
可能不完整；可增加 `--ed-eigenpairs`。不使用 ED 挑选训练过程中的最佳检查点。

去掉训练噪声以检查优化算法：

```bash
OPENBLAS_NUM_THREADS=1 python ed_benchmark/vmc_zeroT/run_unrestricted_vmc.py \
  --L1 2 --L2 2 --V-values 1.5 --ansatz both --optimizer both \
  --mode exact --steps 6 --chunk-size 256 \
  --output results/unrestricted_2x2_exact
```

`--mode exact` 每步都枚举完整 Hilbert 空间，SR 的样本 Jacobian 因此较大；这只是小体系
算法校验模式，不是大体系方案。精确梯度通过振幅导数计算，波函数恰好为零的构型也使用
余子式保留其导数贡献，避免简单 psi*grad(log psi) 在节点处丢失梯度。

## 公平比较和内存

`--optimizer both` 的两个优化器分别在新进程中运行，同一 ansatz/seed 下的参数数组和
初始采样 RNG 一致。更新后轨迹与采样分布自然不同。`initial_parameter_sha256` 可核对初态。
默认 BFGS depth=min(L1,L2)；论文仅说明每 K 步重启，未给出具体 K。
`--bfgs-depth 10` 可覆盖默认值。它是**每 K 个接受步重启**，不是只丢弃最老历史的滑窗。

BFGS 使用恒等初始逆 Hessian 的双循环递推，只保存 s/y 历史，不分配 P*P 矩阵。
梯度在 `--chunk-size` 大小的批次中解析计算并累加，不保留完整样本 Jacobian。
更新历史时，在同一采样池的两端计算梯度；新参数端采用重要性重加权，降低梯度差的噪声。
对非正或过小曲率跳过该 secant。没有中途 QR/轨道规范变换，因此不会悄悄破坏历史坐标。

SR 用同样的解析导数和物理期望值，但保存完整复数样本 Jacobian，通过 CG 求解
(Re D^H D + shift I)d=g；**不构造稠密 P*P 度量矩阵**。
`--sr-shift` 默认 .05，`--cg-maxiter` 首轮预算默认 100；未收敛时先从已有解追加最多
三倍预算。若仍失败，逐级增强绝对和相对对角正则化，求解
`[Re D^H D + lambda I + rho diag(Re D^H D)] d = g`。
默认第一轮 rho=0；触发恢复时 rho 依次为 .001、.01、.1、1，lambda 同步乘 10、100、1000、10000。
增强正则化只改变优化方向，不改变物理 Hamiltonian/能量目标，也不放宽 CG 容差。
每次使用的正则化、重试次数、终止码和独立残差均写入记录；非有限输入或所有恢复均失败仍报错并保留检查点。
默认 `--max-jacobian-mib 4096` 在分配前检查 Jacobian 大小。

两种算法共用步长范数上限和相关采样回溯检查，因而统计包含线搜索和额外梯度计算的
完整开销。相关采样检查是有噪声的启发式，不保证每步真实能量下降；有效样本数过低则拒绝。
普通 MC 误差按独立链与时间分块估计，短链误差可能低估长自相关，需要增加采样/多个 RNG 验证。

输出 `comparison.csv`、`comparison.png` 和每个分支的 `history.csv`、`summary.json`：

- 训练总时间以及采样/local energy、梯度、方向求解、线搜索各自时间；
- 每个进程训练期 RSS 基线、10ms 采样峰值及 OS high-water；最终 ED 评估单独计时/计内存；
- Jacobian、导数输出批次、BFGS 历史数组的实际字节数（内部乘法工作空间不包含在数组计数内）；
- 最后一步的独立 MC 或精确能量、方差及可选 ED 误差/fidelity。

图中轨迹是训练能量，末端 x 标记是最终独立/精确测量。MC 轨迹可能偶尔低于 ED，
不能把这些有噪声的值当作严格变分上界。报告的精确最终能量才应满足上界。
`best_training_params.npz` 仅保存训练观测下的最低候选，不用它代替最后一步的最终精度。

要按相同计算预算比较，可加 `--time-budget 120`。该预算在完整步之间检查，最后一步
可能越过预算；不包括 ED、初始化和最终测量时间。不同学习率也可分别指定
`--bfgs-learning-rate`、`--sr-learning-rate`。对速度/精度下结论前应比较多个 RNG 和学习率。

## 初态与超导

通用 seed：normal、random、sd、isd、lc_same、lc_opposite、ps_co、ps_co_even、ps_co_odd、
mix_co_lc_opposite、sdw。它们都仅决定 Q/F 的初值，之后优化不保留相应结构。
`sdw` 初始化要求偶数 L1,L2。默认复数 `--jitter .01` 扰动整个变分空间；可以覆盖。
当前 `random` 表示 normal 的低能轨道附近的全实空间扰动，不是 Haar 随机多体态。

Pfaffian 还支持 pf_s、pf_dplus、pf_dminus、pf_f_ab、pf_f_nnn 初态；它们是在嵌入 Slater
的 F 上加入对应的反对称配对源，**并不固定优化中的配对对称性**，也不是旧 BdG 的同一个初态。
这些轨道配对源要求 t1=-t2。pf_f_nnn 在 2x2 物理原胞上因反向键重合而消失，程序明确报错，
不能把它作为这个尺寸上的独立 f 候选；可改用更大的偶数尺寸。

固定 N 下 <cc>=0；F 非零或能量降低均不能单独证明超导。`--ed` 保存最终完整波函数，
可进一步测量配对关联并做有限尺寸分析。当前 benchmark 聚焦优化器和变分能量，
不会自动把最低能 seed 的名字当作最终相。

## 超算及恢复

```bash
mkdir -p logs
sbatch --export=ALL,L1=2,L2=2,V=1.5,STEPS=100,SAMPLES=1024 \
  ed_benchmark/vmc_zeroT/slurm_unrestricted_compare_cpu.sh
```

脚本在 2x2 默认开启 ED；更大尺寸默认关闭，也可通过 ED=0/1 指定。CONDA_BASE 可选，
不指定则使用提交环境中的 Python。脚本只依赖 numpy/scipy/matplotlib。
中断后可以只给出原输出目录，其他未指定参数会从 `settings.json` 读取：

```powershell
git pull --ff-only
python ed_benchmark/vmc_zeroT/run_unrestricted_vmc.py --resume --output results/unrestricted_2x2_laptop
```

达到目标步数的完整分支会跳过；未完成分支从 `checkpoint.npz` 的下一步继续。
新检查点以原子替换保存参数、逐步记录、采样链、RNG、BFGS 历史、最佳训练参数及累计时间；
恢复后不会重复已完成的训练步。即使所有训练步已完成但最终 ED 评估中断，也会直接补做评估。
`run.log` 追加写入，`resume_events.json` 记录恢复方式与源码哈希。

**兼容修复前的旧检查点**（只有 theta 和 step）：可保留已有参数和 history.csv，
从下一步继续，但旧程序没有保存的 RNG、Markov 链、BFGS 历史、完整内存峰值和 CPU 时间无法恢复。
程序明确标记 `legacy parameters; fresh chains/RNG and optimizer history`，重新预热采样链；
不声称与不中断运行完全相同。新生成的检查点随后采用完整格式。

恢复时允许增加 `--steps`，或修改 `--cg-maxiter`、`--cg-tol`、`--sr-shift`、内存上限和每次时间预算。
物理模型、ansatz、初始化和采样设置变化会拒绝恢复。修改示例：

```powershell
python ed_benchmark/vmc_zeroT/run_unrestricted_vmc.py --resume --output results/unrestricted_2x2_laptop --cg-maxiter 300
```

设置和运行环境的变化保存在 `settings_history.json`、`runtime_history.json`；已完成分支的原配置保持原样。
每个 V 仍独立初始化，不会和旧 ring3 continuation 扫描混用。

这是可检查的 CPU 参考实现：改变 backflow 后会批量重算目标构型振幅，未假定旧的
Slater 专用 rank-one 更新仍适用。大尺寸的耗时仍可能由采样/hopping 振幅而非优化器主导。

测试：`OPENBLAS_NUM_THREADS=1 python -m pytest tests/test_unrestricted_vmc.py tests/test_unrestricted_resume.py -q`。

SR/恢复修复验证：14 项测试通过，包括异常后续跑与不中断运行的参数一致性、旧检查点兼容、
病态矩阵的自适应正则化。另在 24-site、Nf=6、V=3.5、1024 个训练样本上完成 300 步；
其中 5 步触发相对对角正则化 rho=.001，最终求解残差均小于 1e-6，训练未中断。
该单次稳定性检查的精确最终能量为 -7.8393913786，ED 为 -7.9754142401；不表示变分能量已收敛。
