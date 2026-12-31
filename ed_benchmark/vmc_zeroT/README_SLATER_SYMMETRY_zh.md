# Slater 独立全空间对称性恢复 VMC

新入口 `run_slater_symmetry_vscan.py` 与 `slurm_slater_symmetry_cpu.sh`。
与 PF 独立保存，波函数始终是 number-conserving Slater determinant +
Jastrow + bond backflow（可指定 `BACKFLOW=none`），没有配对变分参数，
也没有 SC 测量。支持奇数粒子数。默认 full-space orbital chart，不强制
72-site 内在周期性；72/144/288 site 对应 L1,L2=1,1 / 2,1 / 2,2。

## Slurm

从仓库根目录：
```bash
mkdir -p logs
# 默认 144-site, 8 个物理种子 + 21 个随机种子（全部 TR 非等价 q/irrep）
PLAN_ONLY=1 L1=2 L2=1 bash ed_benchmark/vmc_zeroT/slurm_slater_symmetry_cpu.sh
L1=2 L2=1 NF=44 V_VALUES="3.9 3.6" sbatch --array=0-28 ed_benchmark/vmc_zeroT/slurm_slater_symmetry_cpu.sh
```
对于 72 site 默认 26 个种子（0–25），288 site 默认 53 个（0–52）。
推荐先 PLAN_ONLY 检查当前几何的实际 roster；若改 RANDOM_SEEDS、PRESET_SEEDS、
L1、L2，必须同时调整 Slurm 数组。RANDOM_SEEDS=-1 自动计算 TR 非等价
(q, irrep) 数，正整数覆盖完一圈后重复并改变 order background。
初始 Slater determinant 的 **总晶格动量严格检查**；随机背景包含 LC opposite、
LC same、CO even/odd、normal。每个随机种子还绑定一个实际小群 irrep，
该 irrep 一定进入 VAP 候选；未投影 raw determinant 不一定是点群本征态。
不是把 LC 的关联峰 q 和总动量 Q 混为一谈。

## 流程和参数

- raw 四阶段优化、raw->raw 续算（后一个 V 不覆盖前一个 raw）。
- 对所有允许的 Q 和真实小群 irreps 做共享、节点安全的 PAV 权重/能量筛选；
  默认 `SECTOR_BUDGET=2`，随机种子保留指定 q/irrep，另一候选优先 raw 支持或 PAV 低能。
  `SECTOR_BUDGET=0` 穷举，有限预算绝不保证找到全局最低扇区。
- 每个候选直接联合空间投影 VAP，默认 SECTOR_STEPS=90；自共轭扇区再分别
  对实部和虚部的 TR 投影优化（TR_STEPS=40）。非自共轭扇区保留 complex，
  其 TR 共轭态等能，绝不强行取实。保留各观察到的最低能态。
- RAW_STEPS/CONT_STEPS/RAW_SAMPLES、ANCHOR_LR 等与 PF raw 四阶段命名一致。
  SAMPLES 是投影训练样本数，EVAL_SAMPLES 独立能量验证，
  ORDER_SAMPLES 独立 LC/CO/CDW 测量；都必须被 CHAINS 整除。
- 只算 raw: `SECTOR_MODE=raw-only`。保留同一个 OUT_ROOT 与 raw 物理/优化参数，
  再以 `SECTOR_MODE=all` 提交相同数组即可复用完成的 raw。
  或者用另一个 OUT_ROOT 加 `START_RAW_ROOT=results/old_slater_root`，
  入口会校验 raw 物理模型及参数文件哈希。不是读取 PF 波函数。
- 检查点原子保存 theta、链构型、RNG 和历史；兼容设置自动恢复。
  改训练/评价设置建议新目录，避免混用旧结果。
- 相关量使用原 PF 的共同归一化（LC / |t|/sqrt(3), CO 密度赝自旋、
  CDW 三角形粒子数；intertriangle 排除同一三角形的局域项）。
  样本量与 seed 结构均独立记录。默认原生行列式低秩更新计算
  节点安全的双算符比值（支持奇偶 Nf）。CORRELATION_ENGINE=embedding
  可用 Pf(Q J Q^T)=det(Q) 精确代数恒等式作为偶数 Nf 的交叉验证，
  没有增加配对自由度。direct 为独立慢速参考。
- 运行中分析：`python ed_benchmark/vmc_zeroT/analyze_slater_symmetry_scan.py --root results/slater_symmetry_2x1`。
  Slurm 形式：OUT_ROOT=results/slater_symmetry_2x1 sbatch ed_benchmark/vmc_zeroT/slurm_analyze_slater_symmetry_cpu.sh。生成 scan/correlation_scan.csv、
  best_per_seed.csv、correlation_vs_V.png、各 V 能量-关联图及两种 LC–CO 轨迹。
  任何未完成阶段不计入最低测量能量。

依赖 NumPy、SciPy、Numba、threadpoolctl、matplotlib（沿用 PF 环境）。
`test_slater_symmetry.py` 独立检查奇偶 N 的符号、投影局部能量、解析导数、
节点及完整扇区权重。无 pairing 训练、无 pairing seed、无 pairing measurement。

## 可选 72-site Bloch 混合路线

RAW_CHART=bloch72 使用固定的 72-site Bloch 占据块做 raw 和兼容扇区的初期
VAP，轨道参数从 Ns*Nf 复数降到 72*Nf 复数。Slater 允许非零的 72-cell
总动量，故 **不能** 使用 PF 不变 F 的零超胞动量限制。实际物理投影按右陪集
和 Slater 的真实平移字符合并，权重与导数逐配置验证；不兼容的扇区早期解除限制，
兼容的扇区优化后增加 RELEASE_STEPS（默认 24）步全空间优化，RELEASE_JITTER
为解除限制时在原 Bloch 块正交补内的小扰动。保留 restricted 与 release 的实际能量，
不假定 release 必然降低 Monte Carlo 测量能量。固定 Bloch 占据不是最终全空间
变分的约束。此路线严格恢复选定扇区，但 raw 的变分空间较小；建议至少对竞争态
用默认 RAW_CHART=full 或延长 release 做独立检验。

## 已有旧 Slater72 raw 的导入

START_LEGACY_ROOT=results/old_slater72_root （另设新的 OUT_ROOT）可直接寻找旧
run_slater72_vscan.py 的已完成 raw 点，验证几何、物理参数、占据块、相关通道及
哈希后精确 lift，不继续 raw 训练，而是用当前共同归一化独立重测 raw，继续扇区
筛查/VAP。旧 random seed 只分配 supercell momentum，不能事后标成新随机种子的
目标物理 Q/irrep。指定 RANDOM_SEEDS/PRESET_SEEDS 和 V 列表与旧数据一致。

匹配同一 Slater 波函数、128 个样本、8 chains、3 CPU、sweep55（不含 JIT
编译）的核对测量：144-site 平移投影 24→12 images、12687→6351 实变量，
能量+切向梯度 1.092→0.500 s；288-site 48→12 images、50703→12687 变量，
8.281→1.721 s。最大单配置能量误差 6.5e-14、折叠后切向误差 1.0e-13
（含非零超胞动量样例）。采样分别 0.276→0.184 s 和 0.959→0.388 s。
这是固定波函数/相同根上核函数的对比，不能等同于含 release 与独立测量的
完整生产任务倍数；约束图与全空间图的 SR 路径不同。复现：运行
benchmark_slater_bloch_chart.py --samples 128 --chains 8 --threads 3 --micro 55。

采样选项 BALANCED_PROBABILITY=0.4 是保留三角形相互作用的对称提议；
LOCAL_FILTER=1 / GLOBAL_FILTER=1 是严格 detailed-balance 的 factorized
acceptance，非近似。默认保持 0 / off：144-site 一个 V=4 代表性关联
波函数（2048 samples、16 chains、3 CPU、sweep124）的 ESS/s 对比中，
balanced 虽提高 inner acceptance（.192→.258 raw），却未提高能量
ESS/时间；filter 进一步降低 ESS。不要只按接受率判断效率。每项可
独立实测，test_slater_sampler_balance.py 用 24-site 2 粒子全枚举检查
原始和 Γ/TR 投影采样均值（六种组合的最大偏差约 1.35 个链标准误）。

INTERMEDIATE_ORDER_SAMPLES 默认 2048（若 ORDER_SAMPLES 更小则使用后者）。
各 sector/TR/release 中间态独立测量这个样本数；对每个已完成候选的
实际最低能 checkpoint 再用完整 ORDER_SAMPLES 独立测量 order，不重复
高样本计算所有中间态。设置 INTERMEDIATE_ORDER_SAMPLES=0 可恢复每阶段
都用 ORDER_SAMPLES；RAW_ORDER_SAMPLES 单独控制 raw（默认 ORDER_SAMPLES）。
比较图标明中间/完成候选，保留每个原阶段文件。

## 冻结竞争态后只测能量（Slater 和 PF 通用）

```bash
# 分析完成/中途态后冻结名单；每个 ansatz、物理模型、V 独立取前3个
# seed/sector，加 LC/CO preset 和实际关联最强的候选。
python ed_benchmark/vmc_zeroT/remeasure_vmc_competitors.py plan \
  --csv results/slater_symmetry_2x1 results/your_pf_scan \
  --plan results/final_energy_plan.json --top 3
python ed_benchmark/vmc_zeroT/remeasure_vmc_competitors.py list --plan results/final_energy_plan.json
# 按 list 显示的候选数量修改 --array；示例 12 项。
PLAN_PATH=results/final_energy_plan.json OUT_ROOT=results/final_energy_eval \
  EVAL_SAMPLES=262144 sbatch --array=0-11 ed_benchmark/vmc_zeroT/slurm_remeasure_vmc_competitors_cpu.sh
python ed_benchmark/vmc_zeroT/remeasure_vmc_competitors.py collect --output results/final_energy_eval
```

原参数、真实 Q/irrep/TR 和所用 quotient 严格复核；只抽新链测量能量，
不优化、不改变原状态、不估算配对序。每 8192 样本保存 RNG/链/能量 trace，
续算无需重复热化（除第一次），可调 CHUNK_SAMPLES。最终 CSV 含 chain SE、
ESS、split R-hat、同物理模型的 ΔE 和 combined SE。不是重新选择扇区或
将所有结果强制进 Γ。若实际测得的误差仍覆盖能量差，则不能宣布唯一最低态。

## 稀疏反向邻接与同像缓存

只收集被改变密度列影响的已占据 backflow 轨道行，精确小行列式与
Jastrow 局域场；两体 LC/CO 关联也使用原生双替换。原始链接受同一
symmetry image 连续段时保留行列式矩阵、逆矩阵及 8/32 次重建检查，
外层投影拒绝或切换 image 则清空缓存。逆矩阵只按占据行重排对应列。
均为精确比值；不删减任何投影 image、采样数或关联算符。

72/144/288-site 独立完整行列式单/双替换测试最大相对标度误差
1.18e-13。相同 RNG、64 samples、8 chains、sweep55、3 CPU 的
原始/12-image quotient 重放（普通、balanced+filter 两种）链末态、
测量配置与计数完全一致，能量/导数最大绝对差4.3e-14。测试入口：
test_slater_sparse_ratios.py、test_slater_symmetry.py。
比较上一个版本的可复算入口 benchmark_slater_sparse_replay.py 和
benchmark_slater_matched_steps.py。基准脚本中明确区分 raw、restricted
quotient、full release，不把约束空间的速度冒充完整任务速度。

后续精确优化：复用 sampler 已生成的每个有符号 image log；
只有确认逐个 Jastrow 通道在所有实际置换下不变才复用物理 Jastrow
局域场、振幅，并共享同一个 Q A^-1 用于 backflow 导数。节点仍走
原有完整 Hψ 回退。288-site/256 样本/3 CPU/12-image quotient
交替3次测量，同一 RNG 轨迹与全部关联/能量/切向通过数值检查，
E+grad 中位数 2.477→1.832s（1.35×）。
288-site/8192/32 chains/sweep124 生产预算，稀疏与缓存优化（早于
此次 log 复用）匹配同一初态，raw 40.31→38.48s；
12-image quotient 138.48→122.27s，采样末态哈希完全一致；
后者 E/N、SR shift、更新方向均在浮点精度内一致。

Slater 与 PF 的同一物理波函数比对：以 Pf(QJQᵀ)=det(Q) 精确嵌入
为测试，不训练配对。72/144/288 的相同根、同完整平移投影，局部能量
最大差约 1.4e-12。288 site 全空间 50703 个 Slater 实参数 vs 82671
个 PF 实参数，但相同48图像上的能量核约3.29 vs3.06s（128 samples，
3 CPU），E+grad 约3.69 vs3.94s：Slater 并非在所有尺寸都显著快，
优势还取决于变分参数、SR、72 字符约简、实际扇区和采样接受率。
原始数据在 reference_results/slater_symmetry_speedups_20261231/。

实际 288-site 8192/32 chains/sweep124/3CPU、12-image quotient 的匹配
单步中，verified shared-log/Green 复用再将 133.55→110.76s
（1.21×），其中能量+导数61.60→40.75s，采样末态及更新在浮点精度
内完全一致。独立同一软件/硬件配置的最新 144-site 8192 样本
full→72 chart：raw 12.47→10.27s、物理平移 VAP 24→12 images
51.41→32.20s，均保持 shift=.05；不同变分空间与 (投影) Markov 提议
不能称为同一优化轨迹。原始逐阶段计时、残差和 SHA 在 reference_results。

remeasure 可设 MAX_CHUNKS=8 运行8块后主动暂停（仅改变本次执行长度，
不改变冻结样本总数/随机流）；继续提交同一参数即可续算。每个块另写
progress.json。实际同一冻结投影态，32 样本/块，暂停与连续执行的
采样末态、完整局部能量序列及 RNG 状态逐位一致。高精度结果以完整
summary.json 为准，中间 progress 不参与最终选态。

### 额外的严格 gauge 方向验证（实验模块，未改变生产默认）

`slater_grassmann.py` 对 occupied orbital 正 QR 归一化，保留 determinant
的正实缩放，因此连实 TR 投影也不变。复波函数去掉 occupied-orbital
旋转的 SR 零方向；实 TR 保留真实影响投影的整体相位方向。72/144
full/Bloch raw/TR 的同一物理状态、同一阻尼 SR 测试中，方向最大误差
小于 7e-16（16 samples 的高精度小矩阵检验）。
144-site、8192 samples、3 CPU 的原始态实际 SR 数据见
`reference_results/slater_symmetry_speedups_20261231/slater_grassmann_144.json`：
Bloch SR（含变换和设计矩阵）1.841→1.393 s，但 full 4.911→6.191 s，
且 full z 和投影后的 z 暂时均驻留内存。该模块因此仅作可复现的研究
备选，未接进默认 driver；避免为了少几个冗余参数损失整步性能。

Slater 的逆矩阵数值保护也改用更保守的 l1 majorant 和原精度残差检查。
独立单线程同一健康根微基准 72/144/288-site 约 1.7/1.9/1.9 倍；
这只是逆矩阵检查，不是整个训练步骤。72/144/288 的逆矩阵近节点、
稀疏跳跃及 24-site 有限态详细平衡回归通过；实际 144/288 样本池
同一批 E、导数与链轨迹完全匹配。复用完整 Green 矩阵做采样的
实验反而慢，未加入生产代码。详细结果见上述 reference_results。

### 可选：从已经优化的 Slater checkpoint 提升到 PF（不修改 Slater）

对于偶数 Nf，通过 `F = Q J Q^T` 精确嵌入 Slater 波函数
（包括 Jastrow、backflow 和整体相位）。这里不采用可能改变 TR 实部的
任意复 QR 相位，也不添加配对种子。随后的 PF VAP 才独立在更大空间
优化。它不是替代独立 seed/扇区扫描的默认规则，只是节省重复初始
优化的备选。任何非平凡 72-cell Bloch character 也可以精确提升，
目标总是 full-space PF，不会错误地强制周期约束或 Gamma。

```bash
SOURCE_RUN=results/slater_symmetry_2x1/task_0/V_4/normal/raw \
OUT_ROOT=results/pf_from_slater_normal_v4 \
STEPS=90 SAMPLES=8192 EVAL_SAMPLES=65536 \
sbatch ed_benchmark/vmc_zeroT/slurm_promote_slater_to_pf_cpu.sh
```

SOURCE_RUN 也可指向完成的 `complex_0`、`real_0` 或 `release` 等
Slater stage。脚本自动继承其真实 Q、little-group irrep、TR/phase；
raw 仍然 raw，不自动投影 Gamma。输出 `exact_pf_start`（验证完全
相同状态）及 `pf_vap`（独立优化），`EXPORT_ONLY=1` 只转换，
相同配置重新提交时可用 `RESUME=1`。72 K/A2 实际 32 根幅度比
误差 4e-15、逐点能量误差 1.8e-14，已续算两步；144 TR (φ=.31) 以及
nonzero 72-cell Q=(1/2,0) 的真实 Bloch 输入均通过，误差 <5e-14。

如果 SOURCE_RUN 是 raw，还可以指定 `ALL_SECTORS=1` 直接跳过 PF
raw 初始化训练，使用完整的 PF PAV 扇区 screen，然后选择
`SECTOR_BUDGET=2`（或 0 穷尽）进行 VAP。输出 `raw`、
`sector_search`，对称性绝不固定为 Gamma。源若已经投影则不允许
用 ALL_SECTORS 重新解释其物理态。这个入口也通过了 72-site 的
全部 27 个允许扇区 screen（权重和为 1）、指定 K/A2 及真实 VAP
更新和关联测量。原始 LC/CO/CDW 与能量是精确相同态的继承值，
明确标注 inherited_exact_slater，不伪造 pairing observables。

在 72-site Nf=22 V/t=4 的同始态、同 raw30 + PF VAP16 步的
小预算比较，Slater raw 转 PF 和直接 PF 路线分别得到：
LC opposite -0.350195(247) vs -0.348804(268)；
CO even -0.346308(776) vs -0.330635(1056)。
其训练累计时间分别 143 vs 148 s、72 vs 142 s（不同阶段的
云端负载有波动）。这提示可以先 Slater 再放开 PF，尤其对 CO
分支有限步数的收敛有利，但并不是基态相结论或所有参数下保证更快。

重复提交相同输出/seed 现在会阻止第二个写入者（POSIX 文件锁），
避免同时覆盖 checkpoint；不同 seed/候选可照常并行。

### Raw 与 VAP 分别调采样（不改变旧默认）

`RAW_SWEEP_SIZE` / `RAW_THIN` 只作用 raw；`VAP_SWEEP_SIZE` /
`VAP_THIN` 只作用投影/筛选。未设置继续继承旧 `SWEEP_SIZE` /
`THIN`。有效 raw 参数不变时，可以调整 VAP 的采样参数而复用
原来的 raw checkpoint，72 PF / 144 Slater 的实际复用均通过。
VAP 不是只看能量 ESS：144 CO 分支 8192 样本下，Slater 的
CO-even 密度 proxy ESS 从 sweep124 的371提高到 sweep248 的915，
PF 从971提高到2779。因此不建议为了省时间把所有投影阶段 sweep
降为55；raw 根据接受/混合情况可用55，投影124起步，
必要时更长。原始能量和密度 mixing 数据在 reference_results。

可选 `SR_MIXED_ITERATIONS=300` / `RAW_SR_MIXED_ITERATIONS=300`
也传递给独立 Slater 的公共 SR 求解器，仅在实际采用 sample-CG
时使用 early 单精度矩阵向量乘积，最终原始 FP64 方程严格验收。
默认 0，旧计算不变；内存不足或数值不满足时自动退回全精度。
需要新的 OUT_ROOT 来改变数值优化路径。

### 冻结态的独立高精度 LC/CO/CDW 测量

沿用前面创建的 frozen energy plan，不再训练或重新选扇区，另一次
独立 MCMC 只测 LC、CO、CDW，不测超导。建议 final order 的 sweep
可以大于训练，尤其 CO 慢模。默认 ORDER_SWEEP_SIZE=248、
ORDER_THIN=2、ORDER_CORRECTION_SPAN=2、ORDER_SAMPLES=16384。
例如（数组范围以 plan list 输出为准）：

```bash
PLAN_PATH=results/final_energy_plan.json OUT_ROOT=results/final_remeasure \
MEASURE_ORDERS=1 ORDER_TAG=long_sweep ORDER_SAMPLES=16384 \
ORDER_SWEEP_SIZE=248 ORDER_THIN=2 \
sbatch --array=0-2 ed_benchmark/vmc_zeroT/slurm_remeasure_vmc_competitors_cpu.sh

python ed_benchmark/vmc_zeroT/remeasure_vmc_competitors.py collect-orders \
  --output results/final_remeasure --tag long_sweep
```

输出每个 candidate 的独立 order 测量及
`remeasured_orders_long_sweep.csv`，自动与同一冻结 candidate 的
高精度 energy measurement 合并；没有独立 energy 时明确标示使用
source energy 或（ORDER_ENERGY=1）同一次 order pool energy。
真实 Q/irrep/TR、有效图像数、源参数 hash 保留。重复提交相同
tag/设置自动复用，改变采样需新 tag。

所有新的 exact coherent correlation 测量也报告 **真实的 Gamma
LC opposite/same 总关联与去掉同三角形项的 ESS/split R-hat**，
并报告 CO/CDW 各 q 固定模式的对角算符乘积 ESS/Rhat。
LC 此处使用每帧的直接二电流算符，不是 local current 均值的平方；
非 Gamma 的 LC 仍只有 chain-resolved 误差，不伪造帧 Rhat。
Rhat/ESS 是对所测算符的经典混合诊断，不能保证整个波函数已遍历
所有模式。24-site signed-Fock 与 native/direct/PF embedding
交叉验证通过，72-site raw 及 K/A2 projected 的 Slater/PF
冻结 order 测量和重复复用均实测通过。

### 更快的 LC/CO/CDW-only 测量与最终 order sweep

`COMPETITION_ONLY=1` 可用于独立 Slater 扫描，或上述
`MEASURE_ORDERS=1` 冻结态测量。完整投影、直接 LC 二算符、
CO/CDW 对角密度乘积和原来归一化均不变；省去未要求的 orbital
pseudospin bilinear Gram、额外 bond map 和其他图。full raw
所有三角形显式测量时利用不同三角形电流的对易性，同一乘积
只算一次并镜像。这样不影响 LC/CO/CDW 的误差/ESS/Rhat。
默认 false，原有完整输出不变。

`ORDER_SWEEP_SIZE` / `ORDER_THIN` 还可专门给 Slater 最终 order
增加采样间隔，不拖慢训练。不同设定生成独立 final_order_m..._t...
目录，训练向量不修改。PF 用上述 frozen order 测量也可这样设置。
实测 72 K/A2 128 samples 完整测量 Slater 3.69→2.37s、
PF5.07→3.79s；144 mature LC 投影的固定 kernel 约1.18x，
144 raw 全48 anchors 约2.24x Slater /2.40x PF。所有共同关联量
与 frame mixing 诊断一致。仅加快关联测量，不是每一步 SR。

### 更充分的 random seed 初始点群支持（可选）

之前的 sector-aware seed 严格给定整体 Q，但 raw determinant 未必
已经具有足够的目标 little-group irrep 权重。现在可设
IRREP_START_TRIALS=16，先精确计算行列式的初始投影权重
w_r=Σ_g c_g det(Q_occ^† U_g Q_occ)，只在不足 0.10 时重试
固定 Q 的近费米面占据；逐步放宽 shell 随机扰动，最多重试
指定次数。不添加 pairing，也不限制随后的优化变分空间。
保留每个 seed 的背景、总 Q 以及实际目标 irrep。
用 72/144/288-site、填充 11/36、RNG_SEED=2026 的完整 roster
测试，Slater 的目标权重≥0.10 从 14/18、20/21、45/45
改善至 18/18、21/21、45/45；PF 从 13/18、20/21、45/45
改善至相同的完整覆盖。不是说每个 raw seed 是点群本征态；
后续仍然需要精确 PAV/VAP，且不能由初始权重推断基态。
新参数默认 0 保持历史 seed 及恢复计算不变。
config.json 的 momentum_seed 包含精确 initial_point_weights
及 initial_target_point_weight；若重试仍低于阈值，也如实记录。
切换该选项应使用新 OUT_ROOT；START_RAW_ROOT 导入时使用
原 checkpoint 的实际 chart 和初始化信息，而不是重新抽 seed。

### 可选的早期 raw overlap trust region

RAW_OVERLAP_FRACTION=0.5 对每个 V 的 raw 阶段前一半采用原
SR 梯度及 overlap/ESS trust region，但暂不计算候选参数的
重加权局域能量，节省一次 energy evaluation；后一半恢复 energy
control。默认 0，raw 参数原有学习率/shift/sample 四段调度不变；
VAP、最终独立能量和 order 测量不受此选项影响。不能把它视为
数学上等价的优化路径，因为早期候选能量可能上升。72-site 两个
LC/CO 种子、40 steps/1024 samples、前30步 overlap 的同初值
试验中四条轨迹都恰好和全程 energy 相同（最终参数逐位一致），
训练时间节省约10%–20%；更难的体系未必重复该结果，建议默认
保持0，想做新算例对比时设0.5并检查独立最终能量。

成熟 144-site LC 原始状态做 24 个实际图像的投影，同一 1024
样本池/3CPU 完整 order vs LC/CO/CDW-only：Slater 10.03→7.97s
（1.26×），PF12.63→9.08s（1.39×）。288-site 的 LC raw 选出
K/A1 投影（72个实际图像）、同一512样本池/3CPU，Slater
36.42→29.58s（1.23×），PF43.47→36.33s（1.20×）。
同一检查点的共同关联量误差均不超过3e-17。

额外的实测确认：Slater 288 raw /144 full projection 各8192
samples、3CPU，实际自动 SR 选择 parameter-CG 而不是 sample-CG。
因此设 SR_MIXED_ITERATIONS=300 也自动不用混合精度，两个 matched
更新完全相同。Slater 的主要瓶颈此时是采样及投影能量与梯度，
不建议仅为了提速增加 SR_MIXED_ITERATIONS。

### 扇区内的跨 V continuation 与冻结态能量预筛选

不要用前一个 V 的最终对称化态替代所有 raw seeds（可能丢失新
竞争态）。现在可以独立沿前一个 V 已经优化好的竞争态的真实
Q/irrep/TR 续算，不必在这一条分支重复 raw 训练或猜测扇区。
Slater 和 PF 共用新脚本，实际 source projector 必须存在，默认
保留 source 的 exact restricted chart（如果有），可用
RELEASE_CHART=1 精确 lift 到 full-space 参数。此 release 不添加
jitter；若需要打破 intrinsic 周期性，可另外从原本 release
阶段续算。原 source 及已有原始 V scan 不被修改。

    SOURCE_RUN=results/.../selected_state TARGET_V=3.75 \
    OUT_ROOT=results/lc_V3p75_cont STEPS=40 SAMPLES=8192 \
    CHECK_INITIAL_SAMPLES=16384 \
    sbatch ed_benchmark/vmc_zeroT/slurm_continue_vmc_sector_cpu.sh

也可用先前 high-precision remeasure 的冻结 roster PLAN_PATH，
通过 --array=0-2 并行独立续算几个竞争态（array 范围以 plan 为准）。
CHECK_INITIAL_SAMPLES 可选独立测量新 V 的初始能量，默认0；
最终独立 LC/CO/CDW、能量及源 hash 均保存。
python ed_benchmark/vmc_zeroT/collect_vmc_continuations.py results/lc_V3p75_cont
输出 continuation_scan.csv，供和原来 raw-route 结果比较。
同一设置断点自动恢复，改设置或源态需要新的 OUT_ROOT。

高精度 frozen energy 测量还可追加 WITH_V_SLOPE=1：

    PLAN_PATH=results/final_energy_plan.json OUT_ROOT=results/final_remeasure_slope \
    WITH_V_SLOPE=1 EVAL_SAMPLES=262144 \
    sbatch --array=0-2 ed_benchmark/vmc_zeroT/slurm_remeasure_vmc_competitors_cpu.sh

    python ed_benchmark/vmc_zeroT/remeasure_vmc_competitors.py frozen-v \
      --output results/final_remeasure_slope --V-values 3.6 3.75 3.9 4

对固定参数和同一 MC pool，H(V')=H(V)+(V'-V)Σ_{△,i<j}n_i n_j，
所以存下每个样本的三角形内占据对数即可计算任意 V' 的冻结态
能量；包含样本 E 与占据对数的协方差，误差不需独立拼凑。
这提供很便宜的 cross-V 分支优先级筛选，不是对新 V 的优化基态
或排除任一扇区的证明。旧的无 slope checkpoint 无法事后补出
每个样本占据对数，需新 OUT_ROOT。
72/144 raw/投影 Slater/PF 直接换 V 重算局域能量与冻结公式
逐样本相符（误差<4e-14）；72 split/resume 及 144 exact quotient
的实质 cross-V step 均通过验证。

t1=t2=.5 的点群更大；72-site 27 个 TR 不等价目标，16 trials
覆盖 25/27（Slater）和24/27（PF）达到0.10，增加到64 trials
两者均27/27；144-site 28个目标在16 trials 两者均28/28。
此结果仅针对所测模型、粒子数和 RNG，不保证任意参数所有初值
都会达到0.10，未达到的权重仍记录并保留对应 VAP 扇区。

### 可选的真实 TR 实部相位选择加速

对已有真实自共轭空间群扇区的复波函数 ψ=a+ib，H 为实矩阵。
最优 real component 是在 {a,b} 空间求 2×2 广义本征问题
Hc=ESc，对应 Re(e^{iφ}ψ)。用已有的独立复态能量样本构造这
两个矩阵，不必每个 φ 再消耗一轮投影能量。设置 OPTIMAL_TR_PHASE=1
可只优化一个估计最佳的 real component；若权重/数值不可靠则
还原原有双相位路线。对 K/K' 或其他非自共轭扇区不使用这个方法，
真实 Q 和 irrep 均不改变。默认0保留旧的两相位 Slater VAP、
PF 兼容 chart 下两相位 PAV 筛选。对于 Slater 至多节省一条
real-component VAP；对于 PF 兼容 chart 节省额外相位 PAV。
默认不改是因为相位初始 PAV 优势不保证有限 SR 迭代后也优势。
实际成熟144 LC Q=(0,1/2)/A1 复态，2048 samples 得到估计
φ=1.5465、最优 PAV E/N=-.354255；独立复测
φ=0:-.352512(412)，π/2:-.353704(386)，φ=1.5465:-.354082(375)。
两者统计误差很接近；实际独立训练8步的固定相位0才是当时最低
观测值。不要将这一加速理解为严格保证相同最优能量。
精确 signed-Fock 2×2 含节点/秩亏测试、144 Slater、PF quotient
和 full-space CLI 均通过。

### 高精度复测 roster：按实际竞争态而非仅 seed 名

例如希望在每个 V 选出最低观测能量附近、以及有明显 LC/CO 的
竞争态，可以使用：

    python ed_benchmark/vmc_zeroT/remeasure_vmc_competitors.py plan \
      --csv results/scan/correlation_scan.csv --plan results/competing_plan.json \
      --top 3 --within-sigma 2 --within-gap 0.0002 --order-window 0.7

在原有 top、指定 seed、最大 LC/CO 的基础上，within-sigma
保留距最低观测能量不超过所给倍数合并标准误的 seed/sector，
within-gap 是绝对能量/site 窗口（t=1 时0.0002t/site）。
order-window=0.7 另外在每个实际关联量达到该 V 最大观测值
70% 的 checkpoint 中选最低能量者，包括有不同序的中间态。
不能用初始 seed 名来判断最终物态。可选 --sector-winners
保留每个已测物理 Q/irrep 的最低者（任务数可能大幅增加）。
--csv 可同时传原始 scan 和 continuation_scan.csv；后者自动
按实际 Q/irrep 归并，同一模型的数值字段统一比较。它没有将
交换的 Q/Q' 或不同点群扇区误当同一态。
这只是高精度复测候选的规则，不证明统计窗外或未计算的扇区
不存在基态。冻结 plan 的旧默认选择顺序保持不变。
实际 144-site 两 seed V=4 的 smoke scan 产生三个复测候选，
包括低能 LC、低能 CO 以及另一 strong-CO 中间 checkpoint。

### 真实投影 VAP 的可选早期 overlap 加速

VAP_OVERLAP_FRACTION=0.5（默认0）可分别给每一个 sector VAP /
TR / release 优化阶段最初一半省去候选态的重加权局域能量，仅
使用原来的 SR 梯度、shift 和 overlap/ESS 控制。后半段恢复
energy control，最终独立能量和关联量测量保持完全不变。
不改变 raw 调度，也不减少投影图像数或采样数。Slater、全扇区
PF hybrid、独立 PF VAP、Slater→PF promotion 和 cross-V
continuation 的相关脚本均可选。旧设置默认0并保留 resume key。
改变选项需新的输出目录；不能理解为严格同一优化轨迹。

实际成熟144 LC，Q=(0,1/2)/A1、real TR、2048 samples、
6步VAP中前4步 overlap 与全程energy相比，原先全部更新都被接受，
最终参数和独立4096样本能量逐位相同，训练117.18→96.61s
（1.21×，1CPU同时有其他计算负载）；候选控制耗时
45.65→21.71s。72 PF 的2步 CLI 小测试同样得到完全相同终态。
但近收敛态可能在有限样本中产生非单调能量，缺乏独立检查时
优先保持 energy control，尤其关键竞争态。

### Slater/PF 的变分包含与 promotion 后的严格比较

固定物理扇区的 Slater→PF promotion 完成时，自动保存
promotion_comparison.json 以及 promotion_compare_plan_*.json，
保留精确嵌入的 Slater 基线和优化后的 PF 两个参数 checkpoint，
不会因 PF 有限步训练而丢掉更低的 Slater 候选。原来的
source 能量在嵌入时严格保留；同时比较 PF VAP 前/后的独立
测量，不把训练能量当最终证据。已有旧 promotion 可设置
AUDIT_ONLY=1（同 SOURCE_RUN、OUT_ROOT）只生成这两个文件，
不重新采样、不优化。计划可直接用于 262144 样本复测与 order
测量。如果两个参数完全相同，仅保留一个待复测候选。

实际144、V/t=4、Nf=44、相同物理投影和源 Slater determinant，
从源嵌入继续 PF 20步2048 samples、前后独立8192样本：
LC: -.353687292(126) → -.353630862(164)，差0.000056(207)，
没有显著改善；CO: -.349541333(287) → -.348607062(286)，
差0.000934(405)，这条短程 PF 优化反而略高。两者不是 PF
全局最优的证据，20步2048的优化预算尤其可能在大小约2万的
变分参数空间中拟合采样噪声。PF 变分空间包含 Slater 的数学
事实仍成立。保留精确嵌入作为 PF 合法候选；用更多训练样本、
更保守的学习率和独立测量再 refinement。

### 可选的双方采样 bridge 高精度能量差

如果两个已优化的波函数很相近，独立测量能量的误差会掩盖很小
的差值。新脚本同时从两者各自的真实概率分布独立取样，使用
双方样本的并集进行 bridge normalization（不假定二者归一化常数
相同），在同一批配置上计算双方完整投影局域能量。
通过 leave-one-independent-chain-out jackknife 同时传播相对
归一化和能量协方差。某一态的节点在其加权能量中贡献严格为0，
双方取样避免单向重加权遗漏另一态 support 的问题。
如果样本的概率重叠不足，先用投影幅度筛查并跳过昂贵的双方
交叉能量，自动只报告独立估计。这不是无误差的归一化估计；
仍应查看 overlap、ESS、Rhat 和独立/bridge 结果。

    PLAN_PATH=results/promotion/promotion_compare_plan_xxx.json \
    INDEX_A=0 INDEX_B=1 OUT_ROOT=results/pair_bridge \
    EVAL_SAMPLES=8192 SWEEP_SIZE=124 EVAL_THIN=2 \
    sbatch ed_benchmark/vmc_zeroT/slurm_remeasure_vmc_pair_bridge_cpu.sh

也可直接指定 SOURCE_A 和 SOURCE_B。两个源必须是同一 Ns/Nf、
t,t1,t2,V 的模型，物理 Q/irrep 可不同，独立源不修改。
summary.json 输出两态的独立 E、差值/SE、bridge E、差值/SE、
概率 overlap 和 mixing diagnostics；EVAL_SAMPLES 是每个态的
样本数。

实际144 PF LC 精确 Slater 嵌入 vs 20步 PF 后：2048样本/态，
概率 overlap=.989，独立差值 SE=4.609e-4t/site，bridge
SE=1.298e-4，约3.55倍标准误改善（方差约12.6倍）。
bridge 差值为 +1.203e-4±1.298e-4，仍未分辨能量胜负。
对于本次相距较远的 Slater LC/CO 两态，概率 overlap=.273，
标准误仅从5.175e-4降到4.283e-4，未必抵消双份能量计算成本；
此时独立复测仍合理。不要普遍宣称 bridge 会提速多少倍。
带节点的有限 Fock exact overlap/能量校验、未知相对归一化、
不交叠 support 的诊断、72 真实投影 checkpoint 以及144 实际
数据均有测试和 reference results。

进一步的144成熟投影视角验证（共同初值/seed/2048 samples、
6步，前4步 overlap）：CO 训练296.28→220.81s（1.34×），
最终参数逐位相同、4096独立样本 E/N=-.349289486(389)。
这些是1CPU同路对比，其他并行工作有负载波动；不保证其他优化
路径也保持完全相同的更新，所以默认 energy control。

真实 TR 投影态的 MCMC：144 LC 状态、1024样本、匹配总 raw hop
数和 warmup，micro124/thin2/span1（每个保存样本2次 coherent
MH correction）对比124/2/2（只有1次；等价于248/1/1）：
Slater exact order 测量20.97→15.14s，LC ESS771→738，
CO ESS262→236；PF29.86→21.83s，LC ESS807→334、
Rhat1.008→1.058，CO ESS426→338。虽然少测试一次更快，
PF LC 的每秒有效样本反而变差。故最终关键关联量建议明确设
ORDER_CORRECTION_SPAN=1（或统一 CORRECTION_SPAN=1），
如加长 ORDER_SWEEP_SIZE=248 则应保留足够多 outer correction，
看实际 LC/CO 的 ESS/Rhat，而不是只看训练能量的误差。

PF CO promotion 的实际 bridge 复核，2048样本/态：
概率 overlap=.965，独立差值 SE=.000652→bridge .000166，
约3.92倍标准误改善；PF 优化后相对精确 Slater 嵌入的
E/N 差值 +.000463±.000166。这条有限采样短程优化确实
比起点差，不是 PF 变分空间比 Slater 小。保留嵌入基线。

对于相近 LC PF 这条 bridge 路线，另取同一512样本/态固定池、
1CPU 交替比较两次计算成本：双方交叉完整能量数组与各自独立
重算一致，energy evaluation 成本约1.98倍（双态交叉），
包含同样 MCMC 采样的总耗时约1.42倍。
配合2048样本试验的12.6倍差值方差改善，预计对于这类相近态
同目标误差需要的总计算更少；实际倍数依状态和样本预算而变，
不可直接当作全部 VMC 迭代的提速。

### 对少数竞争态进行独立验证分块 refinement

Slater→PF 精确嵌入后的有限步 SR 有时会比原始 Slater 变差。
针对少数竞争态（不是对所有随机 seed），新提供独立的
slurm_refine_vmc_competitor_cpu.sh，每个 block 仍在真实的
同一 Q/irrep/TR 下使用完整精确 VAP 与 energy control，
但 block 结束时保留 checkpoint、独立较大样本能量和
LC/CO/CDW 测量。起始态及每一 block 都保留为冻结候选，
即使后续优化变差也不丢掉较低能量起点。按 block 减小 LR
可选；默认不根据噪声早停。

    SOURCE_RUN=results/.../exact_pf_start OUT_ROOT=results/CO_refine \
    BLOCKS=3 BLOCK_STEPS=20 SAMPLES=8192 EVAL_SAMPLES=16384 \
    LR=0.003 SHIFT=0.1 LR_DECAY=0.8 \
    sbatch ed_benchmark/vmc_zeroT/slurm_refine_vmc_competitor_cpu.sh

可选 RESTART_RISE_SIGMA=2：若在独立验证中比先前最低观测值
上涨超过两倍合并标准误，则下一 block 从旧的最低态开始并
额外将 LR 乘 RESTART_LR_FACTOR（默认.5）。这是稳健优化
启发规则，不能依据噪声直接宣布基态。未启用则始终从上一个
block 续算。支持 PLAN_PATH 及数组任务并行多个竞争态。输出
refine_scan.csv 和 refine_summary.json，其 remeasurement_plan
包含该分支初值与每个独立验证 block 的冻结参数，可直接进行
高精度复测或 bridge 比较。该 refinement 只测 LC/CO/CDW，
不排除 PF 参数空间中的 pairing。这一路线不代替原来所有
物理扇区、所有 raw seed 的独立扫描。实际72 PF两独立block
和冻结 roster 均已通过测试。

## 规范补偿点群

对于 t1=-t2 的偶数 Nf，新可选 GAUGE_SECTORS=1 将普通小群进一步细分，
见 [README_GAUGE_SECTORS_zh.md](README_GAUGE_SECTORS_zh.md)。

### 同一个 Slater 态的不同 PF 初始切向方向

对偶数 Nf，有 Pf(Q J Qᵀ)=det(Q) Pf(J)。默认 J 为相邻占据轨道成对的反对称
标准块。任选实正交 R∈SO(Nf)，用 Q R 构造 F，Pf(J) 仍为 +1，所有粒子构型
的振幅（含全局复相位）以及 Jastrow/backflow 完全相同；不引入配对源或改变总动量、
点群、TR。PF 虚–虚块变化对应的双激发切向方向却可以不同，因而有限步 PF SR
优化可能有不同结果。没有普遍收敛加速保证。可对同一已收敛 Slater checkpoint
分别用默认和 OCCUPIED_ROTATION_SEED=17 等不同新目录做匹配优化，保留所有
实际测量竞争态；并非增加原始 Slater seed 或 SC 假设。
```bash
SOURCE_RUN=results/slater_state OUT_ROOT=results/pf_from_slater_rot17 \
  OCCUPIED_ROTATION_SEED=17 STEPS=60 SAMPLES=8192 \
  sbatch ed_benchmark/vmc_zeroT/slurm_promote_slater_to_pf_cpu.sh
```
默认不改变。实际 144-site 非平凡 Bloch character / real TR 两种来源的
转移验证，旋转的最大采样振幅比误差 <1.2e-14、局部能量误差 <3.0e-14。
当前 promotion 采用完整 PF 空间；零总超胞动量并不保证能够精确放入
固定周期的受限 PF pair chart，不应在未验证 F 的情况下折叠。

### 多竞争态一次提交 Slater→PF 精化

避免手动寻找每个 V/seed/sector 的最佳 checkpoint。先从已完成的 Slater
扫描结果冻结候选列表，保留最低能、物理 LC/CO seeds、统计接近最低能的
态和强序参量态，不在 Slurm array 节点重新排序。
```bash
python ed_benchmark/vmc_zeroT/remeasure_vmc_competitors.py plan \
  --csv results/slater_signed144/scan/correlation_scan.csv \
  --plan results/slater_signed144/to_pf.json --top 3 \
  --include-seeds lc_opposite ps_co_even --within-sigma 2 --order-window 0.8
python ed_benchmark/vmc_zeroT/remeasure_vmc_competitors.py list \
  --plan results/slater_signed144/to_pf.json
# 使用实际列出的候选数 N，把下方最后索引改为 N-1。
PROMOTION_PLAN=results/slater_signed144/to_pf.json OUT_ROOT=results/pf_from_slater \
  STEPS=60 SAMPLES=8192 EVAL_SAMPLES=65536 \
  sbatch --array=0-5 ed_benchmark/vmc_zeroT/slurm_promote_slater_to_pf_cpu.sh
```
每个任务保存 candidate_NNNN/exact_pf_start 和 pf_vap，校验永久候选哈希、
物理模型和实际 sector，支持 RESUME=1/AUDIT_ONLY=1。可另在不同 OUT_ROOT
设置 OCCUPIED_ROTATION_SEED=17 作精确等价的切向初值对照。只接受 Slater
候选，不能把 PF checkpoint 误当成 determinant。这个精化方案用于补充独立
PF 多 seed 搜索，不是事前排除可能不同于 Slater 的配对或低能态。

### 大规模 VAP 的可选同构型差分统计 acceptance gate

288 site 的 SR 训练不总是慢在解线性方程。代表性 288-site/88粒子、8192
samples、32 chains、sweep124、3 CPU、同一个成熟 Slater determinant 及其
精确 PF 嵌入，K/lg_A1 实际 288 投影 images、受限对称 quotient 72 images：

| 单步（seconds） | Slater | PF |
|---|---:|---:|
| raw | 22.15 | 56.34 |
| 同一物理空间扇区 VAP（72 computed images） | 581.85 | 778.23 |
| VAP energy+gradient | 270.56 | 370.08 |
| VAP SR | 2.01 | 11.04 |
| VAP full energy control | 260.09 | 332.28 |

两种 ansatz 的初态振幅完全相同、采样粒子构型逐项相同，初始能量差
<6e-17 t/site，但切向变分维度和优化方向不同。实际机器并发运行过少量
其他测试，不能直接等同于超算墙钟。raw 约 2.54 倍、该 projected step 约
1.34 倍的 Slater/PF 耗时差。尤其大投影群不能从 raw 时间简单外推。

若希望降低 full line search 消耗，额外设置 **CONTROL_SUBSET_SAMPLES=2048**
（训练 SAMPLES=8192），默认 0 完全保留旧 full energy control。
先计算全部候选振幅及真实重加权 ESS；在均匀选取完整独立链帧的子样本上，
精确计算候选局部能量，用同一构型前后能差及 leave-one-chain-out jackknife，
只有 ΔE 加 4 倍 SE 依然满足 Armijo 才提前接受；否则原完整能量验收，
已算的子批局部能量原样复用。样本数小于预算的 raw 早阶段自动走原路径。
CONTROL_SUBSET_SIGMA 默认 4，最小 3。实际训练能量设置
reweighted_E_is_subset_estimate 标记；最终独立能量和 LC/CO/CDW 测量仍完整。
这只是可选随机优化 acceptance gate，不是数学上保证和完整 line search
每一步的接受决定都一致，也不应单纯根据当前训练能量决定基态。

同一个 144-site LC real-TR 成熟初态，4 steps、2048 train、512 subset、
4096 independent eval、1 CPU，Slater 有 2/4 步提前接受，其余完整回退，
总训练 103.06→83.82 s (1.23x)；PF 有 4/4 步提前接受，
215.25→188.50 s (1.14x)。本次两种 ansatz 各自的最终 theta 均逐位相同，
独立 E 分别 −0.35354514(284) 和 −0.35335831(219)；这不是相互比较两种
ansatz 的最低能量，也不是所有实际运行的加速保证。

### 严格全对称性最低能和真实 TR 分支

分析额外输出 strict_full_symmetry_per_seed.csv、strict_full_symmetry_winners.csv
和 strict_full_symmetry_vs_V.png；旧 best/final 仍是实际观察的最低变分
上界（包括未取实的复态），不会将其误标为全 TR 恢复。
对于新 Bloch-release run，若存在实际已优化的实 TR 分支，优先由该分支
释放到 full-space，原有 completed/partial release 则保留实际保存的父波函数。
非 self-conjugate Q 不强行取实。若启用 OPTIMAL_TR_PHASE=1，可用
TR_PHASE_BUDGET=2 训练最优实分量及其正交分量；默认未启最优时仍两条。
PF signed 相位审计及原因见 README_GAUGE_SECTORS_zh.md。

补充：seed metadata 里的 compatible_periodic72 指目标 Q 能否属于
不变 pair-matrix 的 PF chart，Slater 的 Bloch chart 并不要求它为 true。
新版按实际 (Q, irrep) roster 重算该诊断；旧 Slater 仅保存错此诊断标志
而其他 seed 信息与物理态均一致时，仍允许原目录严格续算。

非 self-conjugate 的 TR 共轭 sector 不必重复优化：Slater 和 PF 搜索的
已完成候选现在均保存精确复共轭 TR_partner（完整参数 checkpoint），
包括 source hash、实际 Q/irrep、相等能量及 independent_mc=false 标识。
Slater 复共轭 Q、backflow 后始终保持 determinant，完全没有配对。
覆盖分析标记 TR_equivalent_not_independently_optimized，与独立优化
明确区分；该 checkpoint 可以通过冻结候选流程独立重新测量。
72-site 实际 K/K' Slater partner 和 PF partner 各做了小样本独立测量
入口核对；36-site 奇数 Nf 普通和 54-site 偶数 Nf signed 的非自共轭
扇区直接验证复振幅共轭，不假定符号相同或强制取实。

### 超算中途 / 结束后统一绘图

大型 array 可设置 AUTO_SCAN=0，避免每个 seed 任务结束时重复生成全部
图，训练参数及关联测量不变。中途任意时刻从仓库根目录：
```bash
OUT_ROOT=results/slater_signed144 sbatch ed_benchmark/vmc_zeroT/slurm_analyze_slater_symmetry_cpu.sh
OUT_ROOT=results/pf_signed144 sbatch ed_benchmark/vmc_zeroT/slurm_analyze_fullpf_symmetry_cpu.sh
```
也可以用 Slurm `--dependency=afterany:<array-job-id>`，即使部分 seed
失败，也分析当时已完成的全部可验证结果。两者输出
scan/energy_vs_order_all_V.png，纵轴同一 V 的每格点能差、横轴
统一归一化的 intertriangle LC opposite / CO full。
灰空心 raw、蓝最佳 observed VAP、紫方框 strict fully symmetry-resolved
每 seed，金星为 observed 最低、紫十字为 strict 最低；若同一状态
则金星紫边。物理 seed 用红绿箭头连接。同一 CSV 可下载到本地：
```bash
python ed_benchmark/vmc_zeroT/plot_vmc_energy_vs_order.py correlation_scan.csv \
  --strict-csv strict_full_symmetry_per_seed.csv --V 3.9 3.6 \
  --highlight lc_opposite ps_co_even random_0015
```
strict 文件与主 CSV 放同目录时自动读取；缺少 strict 证据则不猜测。
不同物理模型需分开绘制。这个分析只读取 CSV，不重新 VMC。

实际 SR previous-direction recycle 也做过受控试验：成熟 288 raw PF、
4096 samples、1 CPU，两个新样本池的前一步方向都未通过当前固定
shift 残差 guard；精确冷启动/尝试 warm 均120次 CG，7.90/8.06s 对
8.11/8.15s，没有收益。保留到 reference_results/sr_recycle_experimental_20261231，
未改生产 SR。144 LC 的等价 Slater→PF SO rotation17 20步测试，独立终态
−0.353568±0.000166 与默认相邻占据配对 −0.353631±0.000164 的能差
亦未分辨，保留各自真实候选，不声称改变坐标就一定降低能量。


### 量子数的独立检查（不重新训练）

Slater 流程对每个已优化候选的实际最低能 checkpoint（以及不同的
strict full-symmetry checkpoint）自动保存 `quantum_numbers.json`；
`QUANTUM_SAMPLES=128` 默认只做小规模独立采样，不计算能量或配对序。
0 可关闭；非整 chain frames 的请求向上补齐到至少4帧。
结果包含 Nf、fermion parity、总 Q、实际 little-group irrep、平移
和适用点群生成元的 overlap 及其数值 residual。spinless TR 是
反幺正操作，不存在独立 ±1 的 TR quantum number；报告的是实规范
残差/相位不变的 overlap modulus。与能量/关联的排序无关。

对于已经完成的任意 Slater/PF checkpoint（包括 raw），可单独诊断：
```bash
python ed_benchmark/vmc_zeroT/measure_vmc_quantum_numbers.py \
    --source results/.../release --output results/quantum_check --samples 128
```
也可 Slurm 提交：
```bash
SOURCE=results/.../release OUT_ROOT=results/quantum_check \
    sbatch ed_benchmark/vmc_zeroT/slurm_measure_vmc_quantum_numbers_cpu.sh
# 或 QUANTUM_PLAN=results/frozen_plan.json OUT_ROOT=results/quantum_plan \
#    sbatch --array=0-实际最后索引 ed_benchmark/vmc_zeroT/slurm_measure_vmc_quantum_numbers_cpu.sh
```
`--plan` 和 `--index` 读取冻结能量复测计划。原始参数
哈希与 projector 均需匹配，使用真实 chart quotient，不改变源文件。


### 分扇区覆盖及实际祖先轨迹

两种 ansatz 的分析脚本均输出 `sector_coverage_by_V.csv`（相同
模型和 signed/ordinary family 分组的每个物理 Q/irrep），
`sector_coverage_totals.csv`（已严格覆盖、待完成、缺失 labels）
及 `sector_missing_by_V.csv`（缺失 label 的最强 raw support 或
最低已分辨 PAV 来源）。TR 共轭 checkpoint 计为严格覆盖，不是
独立训练或额外的独立 MC 统计。物理 labels 数不等于 TR-distinct
随机种子数；有覆盖也不代表已经找到全局真基态。

Slater `fixed_final_V*.png` 现在只选择严格恢复后实际最低能态，
从其 source_run 追溯 raw/复 VAP/实 TR/release 的真实祖先；
`fixed_strict_lineage_V*.csv` 给出每点数据。没有严格完成的态
时不会用能量更低的未取实复态代替，也不混入另一个实相位的低能
checkpoint。PF 保留原 observed winner 图，另输出
`scan/symmetry_paths/strict_sector_winners/` 的严格同类祖先图。


### 已有真实对称性态的多点 cross-V branch

`continue_vmc_sector.py --V-values 3.9 3.8 3.6` / Slurm
`V_VALUES="3.9 3.8 3.6"` 可将上一个已恢复态续算到一个 V 序列，
保留各态原有完整 projector 和 parent hash；原始 V 自动绘为
branch_scan.csv/png 的第0行。用 SOURCE_RUN 或冻结 PLAN_PATH
选择一个/多条分支，可设置 RELEASE_CHART=1 首次解除内在超胞
限制。设置 CHECK_INITIAL_SAMPLES 时还保留每个目标 V 上旧参数
的独立 initial_state，可和更新态再做 frozen energy/bridge 复测。
主 raw-to-raw/全扇区路线不变；不因某次带 MC 误差的能量
较高而丢弃分支。单点 TARGET_V 仍兼容。示例见
README_VMC_20261231_SUMMARY_zh.md。
