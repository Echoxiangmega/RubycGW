# 原 ring3 超胞几何上的全实空间 K-BFGS

入口 `run_unrestricted_supercell.py` 沿用旧 `run_supercell_vscan.py` 的物理几何：

    M = [[1,1],[-1,2]] @ diag(L1,L2)
    Ns = 18*L1*L2

2x2 是 72 格点；4x4 是 288 格点，1/4 filling 对应 72 粒子。
保留物理 PBC，但不要求波函数在 18 格点超胞平移下为本征态。
不使用 Bloch 分块、不固定各 k 的粒子数、不投影 C3 或平移，不锁定 CO/LC/SDW/配对对称性。
旧 primitive benchmark 入口及其 `Ns=6*L1*L2` 定义保持不变。

## 变分空间与优化

默认 Pfaffian，直接优化整个复数反对称 F[Ns,Ns] 的上三角：

    Psi(n) = Pf[(T(n) F T(n).T)_occ,occ] exp(J(n))
    T(n) = I + sum_k eta_k B_k diag(n-Nf/Ns)

F 有 Ns*(Ns-1) 个实参数，不绑定不同超胞的矩阵元素。
默认沿用 7 个 bond-aware Jastrow 通道与 4 个复数 backflow 通道
（t_A、t_B、t1、t2）。这些相关因子的通道参数共享，但不会使自由的 F 满足平移对称性。
可用 `--backflow none` 关闭 backflow。`--ansatz slater` 可使用任意 Q[Ns,Nf]，
此时必须通过 `--seeds` 排除配对初态。Pfaffian 要求偶数 Nf。

沿用最新版有限深度 K-BFGS：同一采样池两端计算 secant，新端重要性重加权；
相关采样回溯检查；不保存完整样本 Jacobian 或 P*P Hessian；
每 K 个接受步重启，非正曲率跳过。**这里 K 是 `--bfgs-depth`，不是动量 k。**
Python 默认 K=min(L1,L2)，超算脚本明确设 K=10，可通过 BFGS_DEPTH 修改。
没有新增 BFGS/SR 比较，结果表为 `branch_scan.csv`。

## ESS 与 MC 更新控制

ESS 在这里指 importance-weight effective sample size（重加权有效样本数）：

    w_s = |Psi_new(n_s) / Psi_old(n_s)|^2
    ESS = (sum_s w_s)^2 / sum_s w_s^2

它检查旧波函数采样能否代表一个新候选波函数。1024 个等权重样本的 ESS=1024；
若权重几乎全落在一个样本上，ESS 接近 1。默认要求 ESS >= 0.3 * 样本数。
这是权重集中度诊断，不包含链自相关修正，也不能保证没有采样池过拟合或重加权偏差。
旧 `run_supercell_large.py` Slater 主训练使用 VMC_SR/shared_SR/普通 SR，
每次基于当前态采样后直接做带 SR 预条件的更新，没有这一套候选态相关采样线搜索。
ESS 不是 Pfaffian 专属的计算；本入口的 Slater K-BFGS 同样使用它。

MC K-BFGS 默认增加以下步长控制，不改变 F/Q 的自由度：

- 对 F/Q、Jastrow、backflow 三块分别限制 `std(delta log Psi)`，默认每块上限 0.1。
  灵敏度由当前训练样本的解析导数分块流式计算，额外存储仅为 samples*3；
  不保存完整 Jacobian、不求解 SR。BFGS 仍从单位逆 Hessian 开始，更新方向再受步长限制。
  这避免高维、含噪声的 F 方向通过统一参数范数裁剪把相关因子更新也压得过小。
- 默认将 25% 的完整 Markov 链留出，不参与梯度与 secant 的估计。
  16 条链时为 12 条训练、4 条验证；1024 个保留样本中 768 个用于梯度，256 个用于验证，
  不额外增加采样数。验证链也必须满足 ESS 阈值，且重加权能量默认不得上升。
  少于 2 条链或每链少于 4 个保留帧时，自动关闭留出检查。
- 跨步记住可用的回溯尺度，成功后温和增大，失败后缩小；
  一次拒绝保留 BFGS 历史，连续 3 次拒绝才重启。默认最多回溯 12 次，
  防止所有候选在到达足够小的步长前就被耗尽。

验证链用于选步长，仍不是最终独立能量估计；最终 EVAL_SAMPLES 测量保留不变。
主日志 `E` 是该步更新前、全部链重新采样的能量；`E_fit` 和 `[validation]` 是候选检查，
不要把候选的更低能量直接当作最终结果。`history.csv` 保存 fit/validation 样本数、
候选验证变化及误差、分块切向标准差/裁剪因子、步长尺度与重启原因。
若整步拒绝，validation 字段表示最后一个完成能量计算的候选，`accepted=False` 表示未采用它。

sh 中可直接调整：

```bash
WAVEFUNCTION_RADIUS="${WAVEFUNCTION_RADIUS:-0.1}"
VALIDATION_FRACTION="${VALIDATION_FRACTION:-0.25}"
VALIDATION_SIGMA="${VALIDATION_SIGMA:-0}"
MAX_BACKTRACKS="${MAX_BACKTRACKS:-12}"
MIN_ESS_FRACTION="${MIN_ESS_FRACTION:-0.3}"
```

Python 对应 `--wavefunction-radius`、`--validation-fraction`、`--validation-sigma`、
`--max-backtracks`、`--min-ess-fraction`。radius=0 关闭分块限制，validation-fraction=0
关闭留出检查；validation-sigma>0 允许验证能量在指定倍数的配对误差内上升。
不建议为了通过更新而降低 ESS 门槛。上述求解器控制允许在原目录续跑时修改；
旧 checkpoint 或改变验证链比例时，首次恢复会清空不匹配的曲率历史，保留参数、链及 RNG。
新的 checkpoint 同时保存步长尺度和连续拒绝计数，后续中断续跑精确恢复它们。

本地 4x4、V=3.5、lc_same、depth=15、固定 lr=0.03 的短测中，
每步 256 样本（192 fit + 64 validation），4 次更新全部在首次候选接受。
更新前重新采样能量依次为 -67.689、-69.760、-69.773、-72.311；
第 4 次更新后另取 512 样本的独立最终测量为 -72.689 +/- 0.364。
这是优化行为检查，不能用 4 步结果声称基态收敛。

## SR 的两种 Woodbury 加速与一步计时

`--optimizer sr` 与 K-BFGS 共用缓存 determinant/Pfaffian Woodbury 采样和 hopping 内核。
采样接受后的矩阵更新按链批量执行，直接利用坐标选择列，避免构造稠密 E/U 及重复大矩阵乘法；
仅计算能量振幅比时不分配接受提案才需要的逆矩阵更新工作区。

SR 方程另有样本空间 Woodbury 求解（生产入口默认 `--sr-solver auto`）：

    (R.T R + lambda I) delta = g
    R = stack(real(J), imag(J))

R 使用实数连续布局，与原复 Jacobian 的 Re(J^dag J) 完全相同、存储字节数相同，
减少 CG 中的复数矩阵乘法。对于 g=R.T f，样本空间公式为

    delta = R.T solve(R R.T + lambda I, f)

auto 在 2*samples <= SR_DUAL_MAX_ROWS（默认 2048）且参数数大于 4 倍行数时使用此路径。
样本空间 Cholesky 后仍检查原参数空间方程残差；不满足原 cg-tol 时自动回退 CG，
保留原自适应阻尼机制，不通过放宽容差来提速。一般 RHS 也支持完整 Woodbury，
不会默认扔掉零空间分量。`--sr-solver cg` 保留参数空间 CG 对照，
`--sr-solver woodbury` 可强制样本空间求解；样本空间 Gram 的额外内存随 samples^2 增长。

MC force 使用完整复协方差，减去复数局域能量的样本均值；
此前只减去均值实部，会使复数态的整体相位方向产生有限采样伪力。
现在有全局相位不变性、实/复 metric 等价性、一般 RHS 与原方程残差的独立测试。
首次恢复此前 force 版本的 checkpoint 时，会重建不兼容的 BFGS 曲率历史，保留参数、链和 RNG。

sh 可设置 `OPTIMIZER=sr`、`SR_SOLVER=auto/cg/woodbury`、`SR_DUAL_MAX_ROWS=2048`。
生产 sh 为 SR 的大采样阶段传入 `MAX_JACOBIAN_MIB=32768`，BFGS 仍不存储完整 Jacobian。
这些求解器选项允许在 checkpoint 续跑时修改。

在自己的计算节点实测完整训练步，可运行：

```bash
python ed_benchmark/vmc_zeroT/benchmark_unrestricted_steps.py \
  --L1 4 --L2 4 --samples 1024 --steps 2 --chains 16 \
  --burn 16 --thin 2 --sweep-size 90 --chunk-size 32 --depth 15 --threads 3 \
  --output results/unrestricted_step_timing
```

两种优化器串行运行，各自从相同初态开始；第 1 步为零初始 backflow，第 2 步检查训练后的非零 backflow。
保持同一总保留样本预算，K-BFGS 默认 768 fit+256 validation，SR 使用全部 1024 个样本。
timings.json 保存逐步时间分解、求解器、CG 迭代数及源文件 hash；
时间不含初始化、最终测量及该步之后的 checkpoint 写盘。
最终测量仅用小样本验证流程，不应当作物理结果；正式 EVAL_SAMPLES 设置不受此 benchmark 影响。

2026-11-30 本地串行实测（AMD EPYC 9V74，3 个 BLAS 线程，上述默认参数）：

| 版本 | 优化器 | 初始零 backflow 第一步 | 非零 backflow 第二步 |
|---|---|---:|---:|
| 83d6181 | K-BFGS | 91.1 s | 149.2 s |
| 本次更新 | K-BFGS | 89.9 s | 142.3 s |
| 83d6181 | SR 参数空间 CG | 170.2 s | 228.6 s |
| 本次更新 | SR 样本空间 Woodbury | 86.3 s | 147.3 s |

新 SR 第二步：采样约 80.2 s、当前能量约 26.1 s、梯度/Jacobian 约 12.1 s、
线性求解约 3.0 s、候选能量/线搜索约 25.8 s。
原 SR 第二步求解约 86.5 s；新解的原方程相对残差约 2.2e-15。
K-BFGS 的总时间只小幅缩短；当前瓶颈仍是采样及两次局域能量，不能把求解器的
约 3 秒说成完整训练步约 3 秒，也不能用零 backflow 的首步时间估算后续扫描。
更大样本预算还需另行计时。这组数值没有减少 samples、sweep 或删除 backflow。
更新同时修正了复数 MC force，且旧 CG 曾启用更强的自适应阻尼，因此不同版本轨迹不要求相同。
完整计时分解和源文件 hash 见
`reference_results/unrestricted_step_timing_4x4_1024/timing_comparison.json`。

## V 连续扫描与方向

默认 `--scan-mode continuation --direction up`，扫描 V=0.5,0.7,...,3.5。
可通过 `--V-min/--V-max/--V-step` 指定区间，也可使用 `--V-values` 给出任意列表；
这两种指定方式互斥。step 始终为正；up 按从小到大排列，down 按从大到小排列。
如果步长未恰好落在 V-max，最后仍包含 V-max。

每个 seed 单独形成连续分支：第一个端点由该 seed 初始化，之后的 V 完整继承
前一个 V 的最终 F/Q、Jastrow、backflow 参数，不重新加随机扰动。
跨 V 时重置 K-BFGS 历史并重新预热采样链；同一 V 内中断续跑则恢复其完整历史、链和 RNG。
`summary.json` 保存初/末参数 SHA256 及前一个 V 的路径，便于核对参数确实传递。
`--scan-mode independent` 可保留各 V 独立初始化的运行方式。
up 与 down 分别从各自区间端点的 seed 开始，互不借用另一个方向的结果。

## 三阶段训练与 anchor/后续点预算

生产入口和 sh 默认 `--schedule three-stage`。anchor 是每个 seed 在扫描方向上的
第一个 V：up 的 V-min 或 down 的 V-max。后续点使用 cont 配置。
independent 模式的每个 V 都独立初始化，因此每个点都使用 anchor 配置。

| 点类型 | 总迭代数 | early | late | refine |
|---|---:|---|---|---|
| anchor | 230 | 第 1–80 步 | 第 81–180 步 | 第 181–230 步 |
| 后续 V | 160 | 第 1–50 步 | 第 51–120 步 | 第 121–160 步 |
| 训练样本数/步 | | 1024 | 2048 | 4096 |
| anchor 学习率 | | 0.03 | 0.015 | 0.005 |
| 后续 V 学习率 | | 0.015 | 0.0075 | 0.003 |

switch1/switch2 是已完成的累计步数，不是各阶段长度。阶段按迭代次数切换，
不按线搜索接受步数切换；K-BFGS depth 仍按接受步数计数。
切换阶段时清空 K-BFGS 历史并重置其重启计数，Markov 链和 RNG 继续使用。
每步 history.csv 记录 point_role、stage、train_samples、learning_rate、stage_bfgs_reset。
断点续跑从完整 checkpoint 的绝对步数恢复阶段；已通过阶段边界的点不会重新执行前一阶段。
最终独立测量始终由 EVAL_SAMPLES 控制，默认 8192，与三阶段训练样本数分开。

在 sh 开头可直接改这些设置的默认值：

```bash
SCHEDULE="${SCHEDULE:-three-stage}"
ANCHOR_ITER="${ANCHOR_ITER:-230}"
ANCHOR_SWITCH1="${ANCHOR_SWITCH1:-80}"
ANCHOR_SWITCH2="${ANCHOR_SWITCH2:-180}"
CONT_ITER="${CONT_ITER:-160}"
CONT_SWITCH1="${CONT_SWITCH1:-50}"
CONT_SWITCH2="${CONT_SWITCH2:-120}"
TRAIN_SAMPLES_EARLY="${TRAIN_SAMPLES_EARLY:-1024}"
TRAIN_SAMPLES_LATE="${TRAIN_SAMPLES_LATE:-2048}"
TRAIN_SAMPLES_REFINE="${TRAIN_SAMPLES_REFINE:-4096}"
```

学习率对应 ANCHOR_LR、ANCHOR_LR_MID、ANCHOR_LR_REFINE 和
CONT_LR、CONT_LR_MID、CONT_LR_REFINE，全部已在 sh 中列出。
Python 参数为 `--anchor-iter/--cont-iter`（也接受 `--anchor-steps/--cont-steps`），
`--anchor-switch1/2`、`--cont-switch1/2`、`--train-samples-early/late/refine`，
以及相应的 `--anchor-lr`、`--anchor-lr-mid/refine`、`--cont-lr`、`--cont-lr-mid/refine`。
所有训练样本数必须为 chains 的正整数倍，切换点满足 0 <= switch1 <= switch2 <= 总步数。
三阶段使用各阶段学习率；旧全局 learning-rate 和优化器专用 learning-rate 不覆盖它们。

`SCHEDULE=constant` 或 `--schedule constant` 恢复旧的固定 STEPS/SAMPLES/LEARNING_RATE。
直接使用 Python 做旧式短检查时，显式 `--steps/--samples` 且未指定阶段参数会自动选 constant。
旧检查点默认仍按 constant 恢复，不能在同一输出目录内切换训练日程。
三阶段下 STEPS/SAMPLES 不决定训练预算，应改 ANCHOR_ITER/CONT_ITER 和三个 TRAIN_SAMPLES 参数。

## 采样 sweep 设置

采样 sweep 控制可直接在 sh 中修改 `SWEEP_SIZE="${SWEEP_SIZE:-auto}"`：
auto 表示每条链每个 sweep 尝试 Nf 次更新；例如改成
`SWEEP_SIZE="${SWEEP_SIZE:-16}"` 即每条链每个 sweep 尝试 16 次更新。
Python 对应 `--sweep-size 16`，同时作用于训练和最终独立测量。
`THIN` 是相邻保留样本之间的 sweep 数；`BURN` 和 `EVAL_BURN` 也以 sweep 为单位。
因此每条链相邻保留样本之间尝试约 THIN*SWEEP_SIZE 次更新，
每次训练采样的尝试总数为 chains*SWEEP_SIZE*(BURN+ceil(samples/chains)*THIN)。
修改 sweep_size 不改变每阶段的保留样本数，但会改变计算量和样本相关性。
为保持完整续跑的 RNG/Markov 轨迹，不能在同一输出目录的 --resume 中更改 sweep_size；
旧检查点未指定该参数时仍按 Nf 恢复。

## 初态

全部 seed 只决定初值，优化时使用相同的全实空间自由度。
SD/ISD 的初始键型使用旧 18 格点 pattern 的平铺，避免把一个局部 star 当作全系统周期初态。

| array | seed | 初值 |
|---:|---|---|
| 0 | normal | 正常态低能轨道 |
| 1 | sd | 旧 SD 键型 |
| 2 | isd | 旧 ISD 键型 |
| 3 | ps_co_even | 三角形内零迹电荷型 (1,-1/2,-1/2)，A/B 同号 |
| 4 | ps_co_odd | 同一电荷型，A/B 异号 |
| 5 | lc_same | A/B 同向 loop current |
| 6 | lc_opposite | A/B 反向 loop current |
| 7 | sdw | 三 M 点 tetrahedral pseudospin 场 |
| 8 | pf_s | Slater 嵌入加 s 配对源 |
| 9 | pf_dplus | Slater 嵌入加 d+id 配对源 |
| 10 | random_normal | 正常态轨道加全实空间复随机扰动；初始 F=Q J0 Q.T |
| 11 | random_pair | 同样的随机轨道，加虚轨道空间内复反对称随机配对 |

`random_normal` 在任何 jitter 下仍是 Slater 的 Pfaffian 嵌入，初始 rank(F)=Nf；
`random_pair` 的额外配对由 seed-amplitude 控制，jitter=0 时仍存在，通常 rank(F)>Nf。
这一区别指固定 N 波函数是否超出单个 Slater，不用 F 是否非零来区分。
两个随机 seed 都可通过 `--rng-seed` 重现。

配对仅考虑 s 和 d+id，沿用已有 E-orbital A–B 的反对称源；
名称指辅助源的 form factor，F 初值是在嵌入 Slater 的 F 上加源，不是旧 BdG 自洽解。
配对源当前要求 t1=-t2。SDW 要求两个 ring3 重复数都为偶数，否则报错；
奇数尺寸可指定不包含 sdw 的 seed 列表。所有尺寸均先验证粒子数为整数。

## 直接运行

依赖 numpy、scipy>=1.14、matplotlib；Windows 另需 psutil。无 JAX/NetKet 依赖。
在仓库根目录：

```bash
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 python ed_benchmark/vmc_zeroT/run_unrestricted_supercell.py \
  --L1 4 --L2 4 --filling 1/4 --t 1 --t1 -0.5 --t2 0.5 \
  --V-min 0.5 --V-max 3.5 --V-step 0.2 --direction up \
  --bfgs-depth 10 --schedule three-stage --anchor-iter 230 --cont-iter 160 \
  --eval-samples 8192 --pair-samples 128 --pair-origins 4 --chunk-size 32 \
  --output results/unrestricted_ring3_4x4/continuation/up
```

默认依次跑表中 12 个 seed，各 seed 的连续扫描参数互相独立。
down 扫描将 `--direction up` 改为 `--direction down`，并使用另一个 output 目录。
不指定 output 时，程序根据 L1/L2、scan-mode、direction 自动选择不同目录。
可用 `--seeds lc_same lc_opposite ps_co_even ps_co_odd pf_s pf_dplus random_normal random_pair`
选择部分。快速流程检查可先使用 2x2、`--steps 2 --samples 32 --eval-samples 64
--chains 4 --burn 1 --eval-burn 2 --pair-samples 16 --pair-origins 2`。
这组小样本仅检查流程，不用于物理判断。

## 超算数组

```bash
mkdir -p logs
sbatch --export=ALL,L1=4,L2=4,V_MIN=0.5,V_MAX=3.5,V_STEP=0.2,DIRECTION=up,ANCHOR_ITER=230,CONT_ITER=160,BFGS_DEPTH=10 \
  ed_benchmark/vmc_zeroT/slurm_unrestricted_supercell_cpu.sh

sbatch --export=ALL,L1=4,L2=4,V_MIN=0.5,V_MAX=3.5,V_STEP=0.2,DIRECTION=down,ANCHOR_ITER=230,CONT_ITER=160,BFGS_DEPTH=10 \
  ed_benchmark/vmc_zeroT/slurm_unrestricted_supercell_cpu.sh
```

默认 array=0–11，每个任务跑一个 seed 的整条 V 扫描。结果放在
`results/unrestricted_ring3_4x4/continuation/<direction>/seed_<seed>/V_<V>/pfaffian/<seed>/bfgs/`。
单个 seed：使用 `sbatch --array=11 ...`。多 V 可提前
`export V_VALUES='1 1.5 2.5 4'`，再 `sbatch --export=ALL,...`。
使用 V_VALUES 时不要同时导出 V_MIN/V_MAX/V_STEP；单点检查仍可使用 `V=1.5`。
默认不设置任何 V 参数时扫 0.5–3.5、步长 0.2，而非单个 V。
`SCAN_MODE=independent` 切换为独立初始化，每个模式和方向使用不同输出目录。
多组独立 RNG 请设置不同 RNG_SEED 和 OUT_ROOT，避免覆盖。

相同提交命令会自动续跑已有输出。checkpoint 原子保存参数、Markov 链、RNG、
BFGS 历史和计时；已完成任务跳过。某个 V 在 time-budget 内未达到目标步数，
会保存该点并暂停整条扫描，不把未完成结果传到下一个 V；再次提交相同命令即可继续。
已有下游 V checkpoint 后不允许直接增加 STEPS 或 ANCHOR_ITER/CONT_ITER，以免使它们的初值来源失效；
要整体增加预算，请另设 OUT_ROOT 重跑。旧版独立扫描仍按原模式恢复，
不能在同一输出目录内切换为 continuation，也不能切换 up/down。
旧 constant 扫描通过 Python `--resume --output ...` 自动继承旧配置；用 sh 续跑时设置
`SCHEDULE=constant`。要改为三阶段，请设置新的 OUT_ROOT，不覆盖旧扫描。
Python 入口只给原目录即可恢复：

```bash
python ed_benchmark/vmc_zeroT/run_unrestricted_supercell.py --resume \
  --output results/unrestricted_ring3_4x4/continuation/up
```

数组任务结束后汇总：

```bash
python ed_benchmark/vmc_zeroT/collect_unrestricted_supercell.py results/unrestricted_ring3_4x4
```

汇总保留 scan_mode、direction、seed，图中 up/down 分开绘制，不会连成同一条曲线。

## 最终关联量

最终 MC 能量与 hopping 关联量共用一次流式计算。每个样本块只计算一组物理键的
振幅比，同时累加能量、键密度矩阵、LC、BOW 和 pseudospin 的矩阵；
不再为这些关联量做第二轮相同的 hopping 扫描。
缓存仅限当前 chunk 的 hopping 数组及累积矩阵，不保存 samples*edges 全量缓存；
用于 MC 分块误差的三角形电流局域值仍保存。
配对关联有独立的四费米算符及 PAIR_SAMPLES，不能由这一轮单粒子 hopping 完全替代。

重复振幅评估会先准备固定参数快照：Jastrow 合并为一个加权矩阵，
backflow 按“自身+图邻居”的稀疏支撑精确计算 R F R^T 或 R Q；
避免每次提案都构造全部 Jastrow features、稠密选择矩阵及相同的参数矩阵。
零 backflow 时直接提取占据子矩阵。保留原稠密解析导数实现作为独立校验路径。
默认 `--amplitude-kernel cached`（sh 中 `AMPLITUDE_KERNEL=cached`）：
每条采样链缓存当前配置矩阵及逆矩阵，单跳只重建移动粒子和受占据变化影响的
backflow 邻居行。Slater 用 determinant lemma / Woodbury；Pfaffian 用反对称
低秩 Pfaffian 比值和 Woodbury 逆矩阵更新。F 的长程矩阵元全部保留，
不会把非零 backflow 当成单行变化，也不施加超胞平移约束。
局域能量为每个根样本只求一次逆矩阵，所有 hopping 共用它；线搜索候选使用各自的新参数缓存。
接受局域更新后每 32 次重建一次矩阵，每 8 次检查逆矩阵残差；
病态根或更新失败时自动用完整目标振幅/矩阵重建，并在进度中报告 full fallbacks。
原有 5% 全配置提案仍走完整振幅计算，采样提案和随机数调用顺序不变。
`--amplitude-kernel full` 保留逐个目标完整重算的对照路径；
两种内核可在同一 checkpoint 续跑时切换，缓存会根据当前参数和链占据重新构建。
浮点误差接近接受阈值时可能使长链轨迹分开，二者的目标分布相同。

本地单 BLAS 线程、4x4 (Ns=288,Nf=72)、非零复 backflow/Jastrow 短测：

| 相同输入的任务 | full | cached |
|---|---:|---:|
| 16 个根构型的全部 hopping / 能量 | 5.51 s | 0.43 s |
| 16 条链、32 保留样本、burn=2、thin=1、sweep-size=90 | 8.67 s | 2.47 s |

能量最大绝对差约 4.6e-12，采样占据及接受率一致。
这些是内核短测，不代表 1024/16384 样本完整训练/测量的总时间；实际耗时还包含梯度、
线搜索、关联量和硬件差异。可运行 `benchmark_unrestricted_kernels.py` 在目标机器复测。
相关采样线搜索会先检查 ESS；低于原接受阈值的候选直接回溯，
不再先花时间计算一个必定被拒绝候选的局域能量。接受阈值和变分目标不变。

最终测量使用最后一步波函数和独立预热的 MC 链，不使用训练最低噪声能量挑选参数。
所有 seed 都计算相同的观测量，不把 seed 名称当作优化后相的标签。

- `site_density.csv`：每个格点密度及真实坐标。
- `bond_observables.csv`：全部 t/t1/t2 键的 rho、实键序和定向电流；图中包含三角形外的键。
- `triangle_observables.csv`：每个三角形的粒子数及按旧约定定义的定向平均环流。
- `charge_structure.csv`：全部允许 q 的六分量 CO 最大本征值，raw/connected。
- `pseudospin_map.csv` / `pseudospin_structure.csv`：E 双态的对齐 pseudospin，
  使用 sigma_a、无额外 1/2；全部 q 的 A/B even/odd 分量和 connected 关联。
- `correlations.npz`：完整密度二阶矩、密度协方差、三角形电流二阶矩/协方差、
  pseudospin 二阶矩/协方差、坐标、torus matrix 与各三角形占据数概率。
- `observables.json`：历史同归一化的 LC same/opposite、CO_E/CO_N、
  local/intertriangle 分解、B_star 及二阶矩和单占据概率等。
- `pair_correlations.csv/npz`：多个明确位置的远距离三方向 3x3 配对关联矩阵，
  以及 s/d+id form factor 的投影。每个 origin 使用其最远 minimum-image partner；
  各 origin 的数值与最终平均都保留。没有假定不同 origin 等价。
- `spatial_observables.png`：密度、全系统各类键电流和远距离配对关联。
- `branch_scan.csv/png`：所有初值分支的最终独立能量与关联量。

配对算符和旧 competing 脚本一致：P_(R,u)=sum_ij M_ij c_i c_j；
C_uv=<P_(a,u)^dag P_(b,v)>；报告 f^dag C f，其中 f 的三方向范数归一为 1。
PAIR_SAMPLES/`--pair-samples` 控制成本，0 关闭配对测量。
MC 配对样本按完整链帧从最终测量中间隔抽取，向下取整为 chains 的倍数；
非零时至少为 chains。误差按链与时间分块估计，短链需要增加采样检查。
固定 N 的 <cc>=0；远距离配对关联仍需多尺寸分析后才能判断超导。

LC/pseudospin 二阶矩用 Hermitian 算符的局域估计量 Gram 矩阵。
小体系 exact 模式直接计算 O|psi>，保留波函数精确节点上的贡献。
通常 MC 的随机复初值有完整支撑；若刻意保留具有精确节点的特殊态，
局域估计量二阶矩可能遗漏节点贡献，需 exact 检查或加入小随机扰动。

这是 CPU 全矩阵参考实现，F 参数数目、部分中间数组随 Ns^2 增长，
采样与关联测量会反复评估完整 Pfaffian。4x4 的耗时不能从旧 Bloch/Slater
Woodbury 版本直接外推；先短跑检查每步时间，再决定训练与最终采样预算。

## 启动、首步与测量进度

之前只在完整训练步结束后打印一行，首步的预热、采样、局域能量和多次线搜索
可能持续多分钟。因此只有 geometry/scan 两行不能判断是初始化还是采样。
现在会立即打印 launch、worker、init、step，再分别打印 sampling、energy、gradient、
line-search、final sampling、final energy + orders、final correlations 的进度。
去除了父进程和 worker 对同一个初态重复构造 trial/对角化的开销。

sh 的 `PROGRESS_INTERVAL="${PROGRESS_INTERVAL:-30}"` 控制环节内部提示的秒数间隔，
Python 对应 `--progress-interval 30`。例如改成 10 就约每 10 秒提示一次；
提示在计算块/提案之间发出，单个块很慢时会超过该间隔。
0 关闭这些周期提示，但保留启动、每步和线搜索事件。
进度不改变采样 RNG、sweep、保留样本数或训练日程，可在 resume 时调整。

更新后的源码只对新启动进程生效；不要依赖正在运行的旧 Python 进程自动切换实现。
已有 checkpoint 可用原提交命令恢复，保留已完成步的参数、链、RNG 和 BFGS 历史。
若训练完成而最终测量未完成，resume 会只补做最终测量。

开发验证：49 项测试覆盖稠密/稀疏振幅一致性、复数 Jastrow/backflow、
精确节点、融合/独立测量的一致性、禁止第二轮 hopping、低 ESS 跳过能量以及续跑。
288 格点、16 构型的单次振幅检查中，固定参数快照路径在零相关因子时约快 7.5 倍，
非零 Jastrow/backflow 时约快 2.5 倍；这是振幅内核计时，不代表完整任务的加速倍数。
4x4、Nf=72、V=3.5、32 个训练样本的同初态短测中，
ESS 提前检查跳过 5 次必拒候选的局域能量，把首步从约 70.4 秒降到 17.4 秒，
最终参数逐项相同。这些短测不证明能量收敛，也不承诺 16384 样本的完整测量耗时。

验证：`OPENBLAS_NUM_THREADS=1 python -m pytest tests/test_unrestricted_vmc.py
tests/test_unrestricted_resume.py tests/test_unrestricted_supercell.py -q`。
