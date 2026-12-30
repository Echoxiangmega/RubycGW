# 72-site 超胞平移约束下的 Pfaffian VMC 扫描

入口：`run_periodic72_vscan.py`；提交脚本：`slurm_periodic72_cpu.sh`。
仅依赖 NumPy、SciPy、Matplotlib，与已有 unrestricted 代码共用采样、低秩更新、SR、断点和测量内核。
可选安装 Numba 启用严格双精度编译内核，进一步提速；未安装仍使用 NumPy。

## 几何和参数

原胞有 6 sites。72-site 超胞包含 12 个原胞，其基矢为

\[
T_1=2a_1-2a_2,\qquad T_2=2a_1+4a_2.
\]

它同时容纳 K/K' 和三个 M 周期。这里只约束平移，不强制 C3、时间反演或某个预设序。

**新的 `L1/L2` 数的是 72-site 超胞。** 总格点数为 `Ns=72*L1*L2`。
默认 `L1=L2=2` 是 288 sites，与旧 ring3 `4x4` 是同一个物理 torus。
新 `4x4` 则是 1152 sites；不要直接沿用旧尺寸参数。

优化所有相对超胞位移的复数反对称配对函数：

\[
F_{Ra,R'b}=f_{ab}(R'-R),\qquad
f_{ab}(d)=-f_{ba}(-d).
\]

编码直接绑定平移轨道上的参数，解析梯度按相同轨道求和后送入 SR。
不是每轮更新后投影，也不把 F 截断为胞内或短程配对。
默认使用 7 个共享实 Jastrow 参数、4 个共享复 backflow 参数。
若 `Nc=L1*L2`、`r=gcd(L1,2)*gcd(L2,2)`，实参数总数为
`Nc*72**2-r*72+15`；默认 288-site 系统为 20,463。
关闭 backflow 减少 8 个参数。

Backflow 随采样构型协变，`F`、Jastrow、backflow 同时满足超胞平移，因此最终波函数保持该平移。
单个采样构型无需对称。代码在构造 trial 时检查实际 Jastrow/backflow 矩阵的平移协变性。

当前入口支持 Pfaffian；没有混入 Slater 固定动量块占据的实现。
normal 类初态为相容的 Slater 行列式；优化没有固定 `n_k` 的掩码。
零总动量的裸 Pfaffian 仍要求配对 k/-k，自反动量块以偶粒子配对；并不覆盖任意有限动量配对态。
默认非零 jitter 和 random_pair 可提供原 occupied 子空间之外的配对分量。
即使关闭 jitter，自由参数仍完整，但纯 Slater 初态可能不容易长出新配对，所以不要只跑 normal 类 seed。

## 直接扫描

从仓库根目录执行：

```bash
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 \
python -u ed_benchmark/vmc_zeroT/run_periodic72_vscan.py \
  --L1 2 --L2 2 --filling 1/4 --t 1 --t1 -0.5 --t2 0.5 \
  --V-min 0.5 --V-max 3.5 --V-step 0.2 --direction down \
  --scan-mode continuation --random-seeds 20 \
  --output results/periodic72_2x2/continuation/down
```

默认 Pfaffian + SR。支持 `--optimizer bfgs` 或 `both` 用于比较。
`--V-values 3.5 2.5 1.5` 可替代范围，仍由 `--direction up/down` 排序。
continuation 对每条 seed 分别接续上一 V；independent 每个 V 从相同初态重新启动。
每个 V 都独立做最终采样，不用带偏的训练最低点代替最终结果。

## 预设初态和额外 random seed

保留 12 个预设：
`normal sd isd ps_co_even ps_co_odd lc_same lc_opposite sdw pf_s pf_dplus random_normal random_pair`。
它们仅定义初态，优化中允许序改变。
也可以通过 `--seeds` 手动选子集；额外可显式选 `pf_dminus pf_f_ab pf_f_nnn`。
当前 `pf_*` 源仍采用已有 `t1=-t2` 的构造。

默认 `--random-seeds 20`；`--random-seeds 0` 仅运行预设。`--random-seeds N` 在所选预设之外新增 N 条独立分支，名称为 `random_0000` 等。
默认 `--random-kind mixed`：偶数编号为随机轨道旋转后的 normal determinant，奇数编号还加入非零 virtual-virtual pairing。
`--random-kind pair` 让每个额外 random seed 都有额外 pairing，`normal` 则都从 determinant 起步。
`--random-amplitude 0.5` 控制额外 random 分支的扰动强度，独立于物理预设的 `--seed-amplitude 0.09`。
random 初态会在配对能量简并的部分填充壳层中随机选取相容的配对模式，而非所有 random 都沿用同一组初始动量块占据数。
基准 RNG 由 `--rng-seed 2026` 指定；额外各分支的 RNG 由基准和名称稳定派生。
整体扫描和拆成 array job 会得到相同分支初态，不依赖 Python hash 或提交顺序。

```bash
python ed_benchmark/vmc_zeroT/run_periodic72_vscan.py --random-seeds 20 --list-seeds
# --seed-index 12 只运行列表第 12 个（从 0 计数）的分支。
```

增加 random seed 不保证全局最优。比较独立最终能量及误差、序参量和 up/down 结果。

## SLURM 和 sh 内参数

```bash
mkdir -p logs
sbatch ed_benchmark/vmc_zeroT/slurm_periodic72_cpu.sh
```

脚本默认 12 个预设加 20 个 random，共 32 个 array task，`#SBATCH --array=0-31`。
改成 N 个额外 random 后，默认全部预设时 array 范围为 `0-(11+N)`。
例如 32 个额外 random：

```bash
sbatch --array=0-43 --export=ALL,RANDOM_SEEDS=32,DIRECTION=down \
  ed_benchmark/vmc_zeroT/slurm_periodic72_cpu.sh
```

也可以直接编辑 sh 中 `${变量:-默认值}` 的默认值：

| 参数 | 默认值 | 含义 |
|---|---|---|
| L1 / L2 | 2 / 2 | 72-site 超胞重复数 |
| FILLING / NF | 1/4 / 未设置 | 分数填充或显式整数粒子数；NF 设置后优先 |
| V_MIN / V_MAX / V_STEP | 0.5 / 3.5 / 0.2 | V 范围 |
| DIRECTION / SCAN_MODE | up / continuation | 方向与接续方式 |
| RANDOM_SEEDS / RANDOM_KIND | 20 / mixed | 额外 random 数量与类型 |
| RANDOM_AMPLITUDE / RNG_SEED | 0.5 / 2026 | 扰动强度与随机基准 |
| OPTIMIZER / SR_SOLVER | sr / auto | 优化器、Woodbury/CG 自动选择 |
| SR_DUAL_MAX_ROWS | 4096 | auto 允许的样本空间矩阵行数 |
| SR_SHIFT / CG_TOL | 0.05 / 1e-6 | SR 阻尼与原方程残差要求 |
| EVAL_SAMPLES | 8192 | 最终独立测量样本数，可改 16384 |
| PAIR_SAMPLES / PAIR_ORIGINS | 128 / 4 | 配对测量单独预算 |
| BACKFLOW / AMPLITUDE_KERNEL | bond / cached | backflow 与缓存低秩更新 |
| KERNEL_BACKEND | auto | 有 Numba 时编译加速；numpy 为参考实现，numba 强制编译版 |
| LOG_LEVEL / PROGRESS_INTERVAL | compact / 30 | 默认每步一行；verbose 时启用内部进度条及 line-search 细节 |
| SR_PRECONDITIONER / SR_PRECONDITION_RANK | auto / 64 | 大样本池的样本空间预条件 CG；diagonal 可恢复旧参数空间 CG |

`PRESET_SEEDS` 可改预设列表，列表长度变化后也应修改 array 范围。
脚本自动按 task index 选 seed，输出到 `OUT_ROOT/SCAN_MODE/DIRECTION/seed_NAME`。
已有 settings 时默认 `--resume`；设置 `RESUME=0` 可关闭自动续算，但已有目录仍会拒绝覆盖。
继续提交使用相同命令。增加额外 random 的数量可在已有各 seed 目录上继续；改变物理参数、random 类型/幅度等需新目录。

## 三阶段 sampler 和步数

默认 `SCHEDULE=three-stage`，训练样本数为三个阶段共用的
`TRAIN_SAMPLES_EARLY=1024`、`TRAIN_SAMPLES_LATE=2048`、`TRAIN_SAMPLES_REFINE=4096`。
它们必须是 `CHAINS` 的整数倍；最终 `EVAL_SAMPLES` 同样如此。

| 控制 | anchor：分支第一个 V | continuation：后续 V |
|---|---|---|
| 总步数 | ANCHOR_ITER=230 | CONT_ITER=160 |
| 阶段边界 | ANCHOR_SWITCH1=80、ANCHOR_SWITCH2=180 | CONT_SWITCH1=50、CONT_SWITCH2=120 |
| 三阶段步长 | ANCHOR_LR=0.03、ANCHOR_LR_MID=0.015、ANCHOR_LR_REFINE=0.005 | CONT_LR=0.015、CONT_LR_MID=0.0075、CONT_LR_REFINE=0.003 |
| 三阶段 SR shift | ANCHOR_SHIFT=0.10、ANCHOR_SHIFT_MID=0.05、ANCHOR_SHIFT_REFINE=0.05 | CONT_SHIFT=0.10、CONT_SHIFT_MID=0.05、CONT_SHIFT_REFINE=0.05 |

例如 anchor 为 1–80、81–180、181–230 步三阶段；后续 V 为 1–50、51–120、121–160。
independent 模式每个 V 都使用 anchor 设置。默认预算是起点，需结合能量、接受率、误差和序参量判断收敛。
`SCHEDULE=constant` 则改用 `STEPS/SAMPLES/LEARNING_RATE`。

Python 参数分别为 `--anchor-shift/--anchor-shift-mid/--anchor-shift-refine` 和
`--cont-shift/--cont-shift-mid/--cont-shift-refine`；未指定的阶段继承 `--sr-shift`，
因此旧 Python 命令的阻尼不变。sh 中设置 `SR_SHIFT` 会覆盖所有未单独指定的阶段默认值。
`history.csv` 同时记录本步请求的 `sr_shift_requested`、实际的 `sr_shift_effective`
与额外相对正则项 `sr_relative_shift`；可以在续算时修改阶段 shift，既有历史不改写。
改变阶段步数边界或学习率仍遵循原有续算兼容性检查。

SR 对压缩后的 Jacobian 求解；auto 对较小样本池使用 Woodbury/minSR Cholesky。
大样本池在实虚部堆叠行数小于参数数目、且样本力能重建完整梯度时，使用样本空间 CG。
预条件器保留大范数导数列形成的低秩块及剩余行对角，处理强耦合的 Jastrow/backflow 方向。
低秩只用于预条件，不截断 SR 矩阵、不丢弃梯度分量、不降低精度或样本数。
最终仍检查原参数空间 `(S+shift I)x=g` 的残差；不合格时回退至旧 CG 与显式报告的额外阻尼。
`SR_PRECONDITIONER=diagonal` 使用旧路径，便于在同一状态上对照。
`SR_SOLVER=woodbury` 可强制使用；不建议对非常大的样本 Gram 矩阵盲目强制。
采样、能量及 hopping 测量复用已有精确低秩缓存；最终能量和 hopping 序参量合并成一次通过。
参数减少不代表全程耗时等比例下降，因为仍采样完整物理系统。

默认 `LOG_LEVEL=compact`：每步一行百分比、能量及误差、每 site 能量、接受状态、实际 shift 与耗时；
保留阶段切换与 damping 变化提示，完整数值诊断继续写入 `history.csv`。
日志的 `E` 是本步新采样、用于更新的能量（更新前）；更新后同池重加权的估计保存为
`E_correlated_after`，它不等于更新后独立测量的能量。最终评估仍使用独立采样。
`LOG_LEVEL=verbose`（或 `--log-level verbose`）恢复采样、梯度、CG 和 line-search 详细输出。

288 sites、8192 个训练样本的同状态对照中，旧 CG 用时 226.6 秒，并将 shift 从 0.05
提高到 5、增加 0.01 相对对角项；新方法用时 117.8 秒，保持请求的 0.05、无额外 damping，
原方程残差 9.99e-7，通过同样的 1e-6 要求。SR 部分约快 1.92 倍；整步分项合计约减少 14.5%。
这不是对所有后续状态的保证，也不是能量收敛测试。
硬件、分项计时和复测命令见[8192 样本精修基准](reference_results/sr_refine_288_8192/README.md)。

## 可选四阶段：在第二阶段与精修之间加入过渡段

使用新版提交脚本并设置 `SCHEDULE=four-stage`。原三阶段和 constant 命令的行为不变。
新增阶段名为 `transition`，独立控制样本数、学习率和 SR shift，日志与 CSV 都会记录。
提交脚本的四阶段默认设置为：

| 阶段 | anchor 步数范围 | continuation 步数范围 | samples | anchor lr | continuation lr | shift |
|---|---|---|---:|---:|---:|---:|
| early | 1–120 | 1–50 | 1024 | 0.03 | 0.015 | 0.10 |
| late | 121–260 | 51–120 | 2048 | 0.02 | 0.0075 | 0.05 |
| transition | 261–320 | 121–180 | 4096 | 0.01 | 0.005 | 0.03 |
| refine | 321–360 | 181–220 | 8192 | 0.005 | 0.003 | 0.03 |

即 anchor `ANCHOR_ITER=360`、边界 `120/260/320`；后续 V `CONT_ITER=220`、边界 `50/120/180`。
这是保留 120+140+40 anchor 预算并增加 60 个过渡步的起始建议，未证明同预算下降更快。
lr 降低主要使更新更平稳；更多样本和适度降低 shift 是否提高单位时间的降能量，需要对照独立采样趋势。

新增的 sh 变量及 Python 参数对应如下：

| sh 变量 | Python 参数 |
|---|---|
| ANCHOR_SWITCH3 / CONT_SWITCH3 | --anchor-switch3 / --cont-switch3 |
| TRAIN_SAMPLES_TRANSITION | --train-samples-transition |
| ANCHOR_LR_TRANSITION / CONT_LR_TRANSITION | --anchor-lr-transition / --cont-lr-transition |
| ANCHOR_SHIFT_TRANSITION / CONT_SHIFT_TRANSITION | --anchor-shift-transition / --cont-shift-transition |

`SWITCH1` 是 early→late，`SWITCH2` 是 late→transition，`SWITCH3` 是 transition→refine。
`*_REFINE` 在四阶段中始终控制第四阶段，已有 `*_MID` 控制第二阶段。
直接使用 Python 时应显式传 `--schedule four-stage`；新任务若只传新增四阶段参数，也会自动选择四阶段。
Python 未指定 switch3 时取 switch2 与总步数的整数中点；其他原有默认值保留，
因此直接 Python 命令与上述 sh 推荐预算需要分别指定。未指定阶段 shift 时仍继承全局 `--sr-shift`。

例如保留当前物理扫描范围与训练/评估精度：

```bash
mkdir -p logs
sbatch --export=ALL,SCHEDULE=four-stage,DIRECTION=down,V_MIN=1.5,V_MAX=3.5,V_STEP=0.2,SWEEP_SIZE=90,EVAL_SAMPLES=16384 \
  ed_benchmark/vmc_zeroT/slurm_periodic72_cpu.sh
```

四阶段脚本默认输出到 `results/periodic72_L1xL2_four_stage/...`，避免与旧三阶段目录混用。
旧任务不能通过 `--resume` 把已经走过的三阶段轨迹改写成四阶段；新计划使用新目录。
同一个四阶段计划可正常续算，包含过渡段边界；链、RNG、参数、阶段 lr/shift 均有回归测试。
`summary.json` 的 `phase_names` 顺序为 early/late/transition/refine。

288-site 非零 backflow 的同状态过渡设置检查中，4096 samples、lr=0.01、shift=0.03
保持了请求的 shift，无额外 damping，原方程残差 7.83e-7，line-search 第一轮接受。
这是求解可行性检查，不是四阶段优于三阶段的收敛证明；数据见
[4096 样本过渡段检查](reference_results/four_stage_transition_288_4096/README.md)。

## 输出和面内 pseudospin CO

保留密度、全键电流、LC same/opposite、CO、三 M pseudospin、s/d+id 远距离配对等输出。
新增的 TR-even 面内密度算符使用之前有效模型的物理坐标：

\[
\tau_A^x=2n_0-n_1-n_2,\quad
\tau_A^y=\sqrt3(n_2-n_1),\quad
\tau_B^x=2n_3-n_4-n_5,\quad
\tau_B^y=\sqrt3(n_4-n_5).
\]

这些算符在 E doublet 内投影为 Pauli 矩阵，没有额外 1/2。
在微观模型中使用完整密度顶角，不强制单占据或投影掉 charge fluctuations，故局域幅度可以超过有效自旋的 1。
这与旧 `pseudospin_map.csv` 中的投影 E-orbital bilinear 是两个独立诊断，文件分开保存。

每个允许的原胞动量 q 保存 Ax/Ay/Bx/By 的完整 4x4 结构因子、connected 版本、最大本征模，以及 even/odd 的 2x2 面内最大本征值。
Fourier 算符以 `sqrt(Ncell)` 归一，报告的强度再除以 `Ntriangle`；与有效 ED 的 intensive order 归一方式对应。
密度乘积直接复用已有 `nn`，不新增昂贵的 hopping/Pfaffian 求值。

- `pseudospin_co_map.csv`：每个三角形的物理 tau_x/tau_y。
- `pseudospin_co_structure.csv`：全动量面内 CO，含 even/odd。
- `pseudospin_co_correlations.npz`：实空间和动量空间矩阵、connected 与最大模。
- `pseudospin_co.png`：面内纹理和结构因子。
- `summary.json` / `branch_scan.csv`：`CO_ps_xy_qmax`、峰值 q、even/odd 峰值等。
- `variational_layout.npz`：参数共享轨道及格点/超胞布局，便于复核平移约束。

每个 seed/V 单独保存日志、checkpoint 和最终参数。进度按采样、能量、梯度、SR 和全扫描分别显示百分比条。

合并 array 输出：

```bash
python ed_benchmark/vmc_zeroT/collect_unrestricted_supercell.py results/periodic72_2x2
```

## van Hove 附近的填充和 open shell

固定总粒子数 Nf，使用 `--filling 1/4` 或 `--nf`，不会通过调平均场化学势改变实际 Nf。
非整数 Nf 会报错；当前未阻塞 Pfaffian 要求 Nf 为偶数。
因此 288 sites 下邻近 quarter filling 可用 Nf=70、72、74，分别对应 35/144、1/4、37/144。
这三个是不同物理填充，不能把能量直接当成同一密度下的竞争分支。

程序启动时输出并保存 `filling_diagnostics.json`：实际非相互作用有限 torus 的最高占据/最低空能级、壳层间隙、简并数及部分填充数。
例如 t=1,t1=-0.5,t2=0.5，288 sites、Nf=72，van Hove 能量约 -1.4028014163：
该能量以下 62 个态，简并壳层 18 个态，要占据其中 10 个，是 open shell。
72 sites、Nf=18 则是以下 14 个态、壳层 6 个态、占据其中 4 个。
这些是实际有限系统的自由能谱诊断，不是相互作用中的化学势或 Lifshitz 点。

预设 normal 仍是确定性初态；random 则会随机选取部分填充的简并配对壳层并记录 `seed_diagnostics.json`。
这些占据数只用于初始化，之后优化完整 F。允许的零总动量配对约束仍存在，random 不能代替跨尺寸检查。
已有分支续算会保留原初态和参数，不会因本次壳层随机化更新而重新初始化。
不要为了凑闭壳层偷偷改变目标 filling，也不要把同一壳层分数占据当作一个纯 Slater 行列式。
默认 20 个额外 random 是起点，没有固定的充分次数。可比较 20→40 的新增独立分支是否持续找到更低且误差可分辨的能量，
并在代表性 V 点加做 72-site 超胞 3x3（648 sites）及邻近粒子数检查。
当前实现仅 PBC，尚未接入 twist averaging；不能只换 seed 就声称做过扭曲边界平均。

## 288-site、1024 训练样本的实际单步计时

初版平移编码对比：同一初态、相同 RNG，3 BLAS 线程、16 chains、burn=16、thin=2、sweep-size=72，
两版都启用低秩缓存和 Woodbury。无约束版第一/第二步为 69.2/120.8 秒，
初版 72-site 编码版为 66.6/114.0 秒，单步耗时仅减少约 4–6%。
第二步已有非零 backflow；SR 求解从 3.21 秒降到 0.82 秒，但采样和局域能量仍占主导。

随后优化了 backflow 下的采样/局域能量公共内核：缓存 `F R.T` 并精确计算稀疏 `dR` 引起的变化；
接受跳跃后只更新必要列，避免大矩阵重排；纯 Metropolis 概率使用行列式绝对值计算幅度，
复数跃迁比和相位仍直接计算 Pfaffian。没有截断 backflow 或减少训练样本、burn、thin。
纯 NumPy 缓存版同配置第一/第二步为 **47.3/75.7 秒**。其中第二步采样加当前局域能量从 **83.4 降到 55.2 秒**，
line-search 从 23.5 降到 13.5 秒，整步约快 1.51 倍。
默认 `AMPLITUDE_KERNEL=cached` 自动启用，已有 checkpoint 可按原命令续算。
这些单次计时不是收敛速度或超算上的固定运行时间承诺。

初版分项、内存和默认 random 壳层验证见
[平移编码计时](reference_results/periodic72_sr_288_1024/README.md)；最新公共内核优化见
[backflow 缓存计时和精度核对](reference_results/backflow_projection_288_1024/README.md)。
可运行 `benchmark_periodic72_steps.py --variants periodic72 --output results/my_sr_timing` 在本机复测。

## 可选编译内核：约 34 秒/步

在实际运行作业的 Python/conda 环境中安装一次：

```bash
python -m pip install 'numba>=0.59'
```

保持 `AMPLITUDE_KERNEL=cached`，默认 `KERNEL_BACKEND=auto` 会自动启用；
也可在 sh 中设 `KERNEL_BACKEND=numba`，缺少依赖时直接报错，避免误以为启用了加速。
`KERNEL_BACKEND=numpy` 可切回参考路径；backend 可在续算时切换。

同样 288 sites、1024 训练样本、3 BLAS 线程和非零 backflow，编译版第二步 **34.7 秒**，
后续两步为 **34.3、33.5 秒**；相比 NumPy 缓存版 75.7 秒约快 **2.2 倍**。
第二步采样加当前局域能量为 **23.3 秒**，line-search 为 **4.4 秒**。
样本数、burn、thin、backflow 范围、复数精度和求解容差均未改变；关闭 fastmath，RNG 仍在 Python 中。
第一次使用可能编译内核，后续进程使用磁盘缓存；日志 `[init]` 会显示实际 backend。

当前 20463 个参数、1024 个复样本下，未正则化的 SR 矩阵本来就秩亏，默认 `SR_SHIFT=0.05` 要保留。
这 4 步均没有额外 damping，原方程相对残差约 2e-15；这不能保证长扫描以后也不触发。
病态导数或求解失败时，原有 Woodbury→CG→额外阻尼的保护仍在，且不放宽残差容差。
`[SR damping]` 表示实际正则化强于请求值，可在 `history.csv` 查看 `sr_shift_effective`、
`sr_relative_shift`、`sr_regularization_retries` 和 `cg_relative_residual`。
额外 damping 改变优化方向和收敛速度，不改变固定波函数的能量/关联量求值公式；频繁触发时需要检查收敛，不能直接视为正常收敛。
所有尝试仍失败会保留 checkpoint 并停止，不使用未达到容差的方向继续更新。

完整精度回放和分项数据见[编译内核计时记录](reference_results/compiled_pfaffian_288_1024/README.md)。

### 可选：按全部物理 (Q, little-group irrep) 分层的无配对 random

旧 RANDOM_KIND=sector 的动量分层和旧结果完全保留。新
RANDOM_KIND=sector_irrep + RANDOM_SEEDS=-1 自动安排全部 TR 非等价
(Q,irrep) 目标：72/144/288 site 分别 18/21/45 个 random。初始仍是
无额外配对源的 rank-N 行列式精确总动量；目标小群表示通过后续实际
VAP shortlist 保留（raw 本身不一定是该点群本征态）。不相容的
72-site 零超胞动量 chart 提前走 full-space，绝不静默丢掉目标扇区。

```bash
PRESET_SEEDS="normal sd isd ps_co_even ps_co_odd lc_same lc_opposite sdw" \
RANDOM_KIND=sector_irrep RANDOM_SEEDS=-1 L1=2 L2=1 PLAN_ONLY=1 \
bash ed_benchmark/vmc_zeroT/slurm_periodic72_hybrid_cpu.sh
# 144 site: 8 presets + 21 random => --array=0-28
```

修改随机模式须使用新 OUT_ROOT。每个种子依然全扇区 PAV 筛查，默认
2 个独立 TR 类 VAP，强制保留目标小群表示及 dominant/competitive
候选；不代表穷举变分基态。test_pf_irrep_seeds.py 检查三个生产几何的
全目标覆盖、TR 配对、真实 Fock 动量及零超胞字符条件。

新计算也可直接用 `slurm_periodic72_sector_aware_cpu.sh`：默认
144-site（L1=2,L2=1）8个物理非配对 seed 加21个 TR 不等价
Q/irrep 随机起点，共29个，array 0–28。288-site L1=L2=2
默认共53个，需显式 `sbatch --array=0-52`；PLAN_ONLY=1
检查实际 roster。随机种子不加配对源，但 PF 变分空间保持完整。
旧 hybrid 脚本及旧 seed mapping 不改，已有任务可按原命令续算。
本脚本和 Slater 一样可用 RAW_SWEEP_SIZE/RAW_THIN 与
VAP_SWEEP_SIZE/VAP_THIN 分开设置，未设置兼容旧 SWEEP_SIZE/THIN。

PF 可另外分配原始关联样本和最终关联预算：
`RAW_ORDER_SAMPLES=2048`（不设则等同原 ORDER_SAMPLES），
`RAW_COMPETITION_ONLY=1`（要求 RAW_BASIS=off）只测原始
LC/CO/CDW；`ORDER_COMPETITION_ONLY=1` 在投影测量的 basis
为 off 时使用同一个 exact fast 路径，如最终也不看超导可设
`BASIS=off`。若 BASIS=ab/extended，最终仍按原路径求 pairing；
旧默认全部保留。最终 order 的长 sweep 可通过
ORDER_SWEEP_SIZE/ORDER_THIN 选择，不传给 raw/VAP SR 训练。
若已完成旧 checkpoint，不建议为改变测量设置重算训练，
直接走 frozen order remeasurement 独立 tag。

新算例使用 RANDOM_KIND=sector_irrep 和 IRREP_START_TRIALS=16
可在给定 Q 后进一步检查目标点群 irrep 的精确 Slater 初值权重，
只在权重低于0.10时重试近费米面占据（无 pairing source）。
后续完整 Pfaffian 参数仍可自由变分。72/144/288-site 默认
RNG_SEED=2026 分别检验18/21/45个 TR 不等价扇区，所有目标
初始权重≥0.10。默认0保留旧run和seed roster；新用法见
README_SLATER_SYMMETRY_zh.md。

RAW_OVERLAP_FRACTION=0.5 是可选的早期 raw overlap trust region，
跳过候选参数的重加权能量计算，后半段恢复 energy control。
默认0；72-site 小规模严格配对试验中早期更新恰好全部被两种
方法接受，终态逐位一致，PF raw 训练用时约减少15%–20%。
这不是一般等价优化器，实际使用仍需独立检验能量。

全扇区 scan 原本保留 raw-to-raw continuation。另可针对已得到的
低能竞争态（非固定 Gamma）在新 V 做独立 final-to-final continuation：
使用 slurm_continue_vmc_sector_cpu.sh 指定 SOURCE_RUN、TARGET_V、
OUT_ROOT，直接读取真实 Q/irrep/TR 和保存的 restricted/full chart。
还可在 high-precision remeasure 时设置 WITH_V_SLOPE=1，以同一个
冻结样本池得到任意 V 的能量估计与统计误差，用于挑选要续算的
分支。两种方法都不替代所有 seed 的 raw 探索；使用方式与测试
见 README_SLATER_SYMMETRY_zh.md。

OPTIMAL_TR_PHASE=1 可选对自共轭真实空间群扇区，从已完成复态
energy pool 的 2×2 real-subspace 广义本征问题选择实部的相位，
兼容周期 chart 避免两次独立相位 PAV，full 路径只训练一个
最佳估计初值。不改变实际 Q/irrep，不用于 K/K' 等复扇区；
默认0不改变历史行为，独立能量验证及复态参考仍保留。
这是可选的优化路径加速，不保证有限迭代下达到两相位中最低能。

另新增 VAP_OVERLAP_FRACTION（默认0）为可选 early-overlap
优化控制；最后恢复 energy control，并保持最终独立完整投影。
它不改变每个物理扇区的变分空间或采样预算，但可能改变有限
迭代轨迹。对 Slater→PF promotion，精确嵌入和优化态都会进入
新产生的 frozen remeasure plan，防止短程 PF 优化丢失较低
Slater 候选。相近两态还可以用新的
slurm_remeasure_vmc_pair_bridge_cpu.sh 的双方概率采样 bridge
方法估计能量差；若 overlap 不足则返回独立结果。
完整命令和144-site实测见 README_SLATER_SYMMETRY_zh.md。
