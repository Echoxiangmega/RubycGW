# Ruby VMC: Slater 与 PF 的对称性恢复和提速

后续的[全空间 PF 导数、投影能量和关联函数测试](reference_results/fullpf_rows_20270101/README.md)
分别列出完整优化步、短构型批次和固定自旋粒子数的结果。

[Pfaffian 整步计时、长链采样和断点复核](reference_results/fullpf_vector_20261231/README.md)
单列 216 和 288 格点全自由度的结果。运行命令和已有普通 VMC 末态均可沿用。

PF 后续更新见[单跳、轨道行缓存和固定自旋投影的对照](reference_results/fullpf_signed_hops_20261231/README.md)。
原有无约束计算、分扇区训练和 release 命令均可沿用。完整优化步以同一初态、
随机流和投影群重跑，单独报告受限和解除约束的计时。

以下总结 2026-12-31 的代码更新。Slater 是原生 number-conserving
Slater determinant + Jastrow + backflow，不含独立 pair matrix 或
SC seed/测量；PF 仍保留完整配对变分自由度和可选 SC 测量。

## 1. 提交 Slater 和 PF

从仓库根目录 `git pull`，`mkdir -p logs`。首次在新 conda
环境运行时可先 `python -m pip install -r requirements-vmc.txt`，
或 `python -m pip install -e '.[perf]'`；这包含 Numba 与
threadpoolctl（此前设置 SR_BLAS_THREADS 时缺失后者会报错）。以 t1/t=-0.5、t2/t=+0.5、
144 sites、44 个 spinless fermion 为例。下面的 V 列表和步数可按需要替换。
先用 PLAN_ONLY 列出实际初值和目标扇区，不要沿用旧的 array 范围。
如果以前把 sh 复制到了仓库根目录，`git pull` 不会更新那个副本；
建议直接使用下面仓库路径，或重新复制新版 sh 再改参数。

```bash
# Slater，空间全自由度为默认；新签名扇区选择
L1=2 L2=1 NF=44 GAUGE_SECTORS=1 IRREP_START_TRIALS=16 PLAN_ONLY=1 \
  bash ed_benchmark/vmc_zeroT/slurm_slater_symmetry_cpu.sh

# 144 的 8 presets + 28 个涵盖全部 TR-distinct signed q/irrep 的随机种子
L1=2 L2=1 NF=44 GAUGE_SECTORS=1 IRREP_START_TRIALS=16 \
  OUT_ROOT=results/slater_signed144 V_VALUES="4 3.9 3.6" \
  AUTO_SCAN=0 sbatch --array=0-35 ed_benchmark/vmc_zeroT/slurm_slater_symmetry_cpu.sh

# 如果要采用先 72-site Bloch chart 后 release 的更快路线
# 在以上 sbatch 前额外设 RAW_CHART=bloch72 RELEASE_STEPS=40
# 重要：固定 Bloch chart 是 raw/中期约束，不是完整 full-space
# 变分空间；最终解除限制，并同时保留实际较低的 restricted reference。

# PF 独立全种子搜索（新入口；仍含 PF 配对变分参量）
L1=2 L2=1 NF=44 GAUGE_SECTORS=1 IRREP_START_TRIALS=16 PLAN_ONLY=1 \
  bash ed_benchmark/vmc_zeroT/slurm_periodic72_sector_aware_cpu.sh
L1=2 L2=1 NF=44 GAUGE_SECTORS=1 IRREP_START_TRIALS=16 \
  TR_PHASE_BUDGET=2 SECTOR_BUDGET=2 BASIS=ab INTERMEDIATE_BASIS=off \
  ORDER_COMPETITION_ONLY=1 OUT_ROOT=results/pf_signed144 V_VALUES="4 3.9 3.6" \
  AUTO_SCAN=0 sbatch --array=0-35 ed_benchmark/vmc_zeroT/slurm_periodic72_sector_aware_cpu.sh
```

Slater 默认 RAW_CHART=full，即从一开始不限定 72-site 内在周期；
RAW_CHART=bloch72 是可选提速。PF 新入口仍是原 periodic72 hybrid + release
路线，并修正随机种子、对称性和测量。旧已运行的 sh/OUT_ROOT 不应混用
新 roster，保留旧任务文件；新设置推荐新的 OUT_ROOT。仅算 raw：
SECTOR_MODE=raw-only；从完成的 raw 续算对称性，保持相同原始参数、seed
及 ROOT 再设 SECTOR_MODE=all，或在 Slater 新 ROOT 使用 START_RAW_ROOT。

已有旧 PF raw 无需重算，可以对它们重新进行 signed sector 筛查并另存优化；
先生成冻结 raw 计划，使用实际输出的两个 array 范围：
```bash
python ed_benchmark/vmc_zeroT/run_fullpf_sector_search.py \
  --raw-root results/old_pf_raw --write-plan results/pf_signed_plan.json --gauge-sectors
# 预筛查：array 最后索引为计划输出的 raw states 数-1
SECTOR_PLAN=results/pf_signed_plan.json SCREEN_ONLY=1 SECTOR_SCREEN_SAMPLES=4096 \
  sbatch --array=0-5 ed_benchmark/vmc_zeroT/slurm_fullpf_sector_search_cpu.sh
# 等预筛查结束，冻结各 raw 的两个候选
python ed_benchmark/vmc_zeroT/run_fullpf_sector_search.py \
  --plan results/pf_signed_plan.json --write-shortlist-plan results/pf_signed_top2.json --sector-budget 2
# 使用实际 shortlist job 数-1；该示例 6 raw × 2
SECTOR_PLAN=results/pf_signed_top2.json TR_PHASE_BUDGET=2 \
  sbatch --array=0-11 ed_benchmark/vmc_zeroT/slurm_fullpf_sector_search_cpu.sh
```
示例索引只是示意，不应照搬。新分析目录 gauge_sector_search 不覆盖旧
ordinary sector_search，也不把旧随机种子的 irrep 标签强行改成新标签。

| Ns | Nf (11/36) | 普通 TR-distinct sectors | signed TR-distinct | signed 8+random |
|---:|---:|---:|---:|---:|
|72|22|18|27|35 (0–34)|
|144|44|21|28|36 (0–35)|
|288|88|45|57|65 (0–64)|

RANDOM_SEEDS=-1 已自动覆盖上表的每个 TR-distinct momentum/little-group
标签；增加数量会按 roster 循环并改变随机背景。实际 144 signed 的
28 个随机初值中 14 LC opposite 背景，其余分别 normal、CO even/odd、
LC same。IRREP_START_TRIALS 16（或64）搜索实际 determinant 的 irrep
权重并精确校验总 Q；不是只给 seed 命名为某个扇区。小权重仍进入指定
目标优化。SECTOR_BUDGET=2 默认优化两个 TR-distinct 候选，不能声称
穷举基态；取0可穷举全部。
实际144两种 raw（LC opposite / CO even）signed PAV 筛查，
1024样本约20–22s、2048约39–43s、4096约73–77s（1 CPU），
这两个起点在两个1024随机流及较大预算下均选中相同的两个 label
（LC M 双态、CO Γ 双态），但 LC 可分辨权重 label 数从3增至9，
CO 从2–6增至13。预扫可取1024；稳妥搜索尤其随机/弱重叠种子
仍建议4096，不依据小样本权重排除低能扇区。
下午新增可选 `SECTOR_SCREEN_METHOD=commuted`，利用 [H,P]=0
将 PAV 分子移到 raw bra 的 H 上，保留**所有对称性 image 的投影
权重**，不需要为每一个 image 计算完整 H。非零 raw amplitude
使用 E_loc* (Pψ/ψ)，若 raw ψ 在相邻构型 y 有 node，沿真实 hopping
H_xy 把该项 Hψ(y)*Pψ(y) 重新分配给 raw support，采用未排序
粒子槽的费米符号和 signed gauge。不是简单忽略节点，不是 VAP
训练中随机挑图片。普通/signed 的精确有限 Fock 测试（含节点、
有限 cutoff 分割，Slater/PF）权重和 numerator 均与原 direct
一致至1e−10；两种实际 Slurm 入口72-site流程也跑通。
实际144 CO Slater 2048样本1 CPU 原 direct 43.08→commuted10.78 CPU秒
(4.00倍)，PF144 LC underlying raw 1024样本2 CPU 53.07→12.24
CPU秒 (4.33倍)，两例的 shortlist 相同，权重逐项一致。
实际288 LC Slater 1024样本、1 CPU、144个不同 image roots：
direct290.25→commuted53.66 CPU秒 (5.41倍)，相同 shortlist
K/lg_A1 与 (1/6,2/3)/lg_A2。该初值只有 K/lg_A1 权重充分解析
(.9832)，另一扇区为探索候选，不能误解成两个精确能量排序。
K PAV E/site −.337171(.00074) 与 −.337123(.00075)，权重及
Hamiltonian completeness ~1e−15。见 pm_screen_commuted288_slater_LC.json。但 PF
弱权重扇区 PAV 方差可明显增加，故**默认仍为 direct**。
`SECTOR_SCREEN_METHOD=commuted-guarded` 会在任一已解析 PAV
能量误差>0.01|t|/site 或数值检查失败时重新使用完整 direct
screen；此时不保证总时间更短。正式选相推荐 direct 或 guarded，
同时增加 screen samples。未经穷举不能宣称唯一基态。实验性的
随机 residual image probe 在 CO 弱扇区使 SE 膨胀至0.02–0.11，
未接入生产训练。

## 2. 为什么增加 signed 点群和 TR 分量

t1=-t2 的 Ruby 系统在普通点群之外还有规范补偿的真实空间操作：
交换 A/B 三角形的某些空间操作需要附加 B 轨道乘 -1。固定偶数粒子数
时可构造单值 signed Fock 表示，奇数则需双群；因此 GAUGE_SECTORS=1
明确要求偶数 Nf（Slater 普通模式仍支持奇数；实际72-site Nf=21
已跑通无配对 raw/VAP/关联/quantum-number）。72/144/288 的普通
D3/Cs/D3 被细化为真实 signed D6/D2/D6；实际小群依赖 Q，K 的某些
标签不改变。旧普通结果是有效变分上界，但不能把其当作已解析出所有
signed labels。

真实 144-site LC raw（V=4）在 Q=(0,1/2) 的普通 lg_A1 权重约 .935，
其中 sg_A1 和 sg_B1 分别约 .453 和 .482。用同一复态计算两个 real
TR 分量时，PF A1 对应 π/2 的权重 97.23%，B1 对应0的权重97.12%；
不能给两个扇区都强制 φ=0。实际同源 PF 12步2048 train、8192 eval：

| signed sector / phase | E/site | LC opposite (intertriangle) | CO full (intertriangle) |
|---|---:|---:|---:|
|A1 / 0|−0.350041 ± 0.000435|.35688|.02936|
|A1 / π/2|−0.353427 ± 0.000218|.38743|.02779|
|B1 / 0|−0.353736 ± 0.000210|.40580|.02235|

纠正 A1 的初相位降低 0.003386 ± 0.000486 t/site，正确 A1/B1 的
能差约 0.000309 ± 0.000302，不足以判断哪一个更低。上面是刻意
固定不同初相位的匹配试验，并不表示旧 all-sector PF 代码一直固定
phase0（此前已经用两次 PAV 选择一个实分量）。TR_PHASE_BUDGET=2
新增真正从同一复态优化两个分量的路径，更严格但多一次 TR VAP。
Slater 同样从各自已优化的 signed 复态出发独立完成两个 TR 分量
（每个 8 步，2048 train、8192 eval、2048 order）：
| signed sector / phase | E/site | LC opposite (intertriangle) | CO full (intertriangle) |
|---|---:|---:|---:|
|A1 / 0|−0.352386 ± 0.000195|.37745|.02241|
|A1 / π/2|−0.353199 ± 0.000237|.39371|.02191|
|B1 / 0|−0.352807 ± 0.000168|.38228|.02487|
|B1 / π/2|−0.352752 ± 0.000239|.38620|.03021|

A1 π/2 比 phase0 低约 2.65 个合并标准误；最优 A1 与 B1 的
能差 0.000391±0.000291 仍未充分分辨。所有实态的独立 symmetry
overlap residual 在数值误差内；仅有2048个 order samples 时部分
CO Rhat 仍大于1.15，所以不能仅据能量误差判断关联收敛。

对非 self-conjugate 的 Q 或 irrep，保存直接复共轭 TR_partner；
相等能量是严格的时间反演等价，标记 independent_mc=false，避免
将同一个态当作独立采样或重复优化。

进一步用两个 144-site signed Slater 态的独立混合样本测得
量纲一致的 q=0 LC opposite 非对角元平方约 .397（8192 samples/state
重复验证）；两态总 LC structure factors .426 和 .402，几乎由这一
对态的转变解释。LC same 与0相容，CO/CDW 对应双态矩阵元极小。
对于已严格取实 TR 的 PF A1(π/2)/B1(0)，独立混合测量也得纯虚 LC
非对角元，模²=.38766±.00326，相对两个总结构因子 .40563 和 .42375
约 95.6%/91.5%；CO even/odd 模²仅约 8.5e−5/1.3e−5。
新 Slater 严格实态 A1(π/2)/B1(0) 也完成4096 samples/state
独立混合矩阵元：LC opposite 模=.63499±.00210，模²=.40321±.00267；
对应各自的总 q=0 结构因子 .41213±.01371 和 .40043±.01036，
在误差内几乎饱和。CO even/odd 模²仅1.8e−6/8.7e−6。
相对 ±i 组合具有相反 LC 期望 ±.635，能量为−.353003 t/site，
相对较低母态名义成本 .000196±.000145 t/site。
独立的4096 samples/state bridge 复测给 B1−A1 =
−.000155±.000282（独立估计 +.000062±.000489），能量排序
仍未分辨，不能据微小差别认定一个 signed irrep 是唯一低能态。

两个实 signed PF trial 态的相对 ±i 组合（同一 Q、不同 signed C2）
可直接形成相反 LC 期望 ±0.623，能量均为两个母态的平均
−0.353581 t/site；相对较低母态的名义成本仅 0.000155±0.000151
t/site（误差按独立估计），这是两态线性张成空间的有限尺寸试探态，
不是新的单个 PF 优化态或真基态。
同 Q/sg_A1 的实际 Slater 与 PF 两个已优化实态另做8192/state
bridge：PF−Slater = −0.000708±0.000108 t/site，重叠 .980、
差值 SE 比独立估计缩小3.15倍。此 Slater 是 restricted chart、
PF 是 full-space，优化步数不同，只说明这对冻结态的 PF 较低，
不能把它当作所有 seed 或两种方法的普遍能量排序。sg_B1 同样的
8192/state bridge 对照 PF−Slater = −.000794±.000076，
重叠 .982、SE 改善4.50倍。两态证实这两个已优化 PF trial 更低，
仍须保留其它种子竞争。

这是有限系统 LC 对称恢复双态的强证据，不是排除别的低能 seed/sector
或证明热力学长程序。详细数值见 README_GAUGE_SECTORS_zh.md。

## 3. 实测性能：哪些真的加速

下表为同一云 CPU 配额 3 threads、8192 samples、32 chains、sweep124、
成熟 Slater 波函数与其数学上完全相同的 PF 嵌入；初始能量与 MC
粒子构型逐项相同，但之后 SR 切向方向不同。计时包含单步 sampling、
能量/梯度、SR、line search，不含独立最终 order eval。具体超算时间
依 seed、扇区、硬件和步长而变，不能简单乘以所有 V/seed。

| Ns/route | Slater 秒/步 | PF 秒/步 | PF/Slater |
|---|---:|---:|---:|
|72 raw, 72-site chart|2.93|6.37|2.17|
|72 K/lg_A2, 72 images|42.86|68.70|1.60|
|144 raw, chart|8.13|26.09|3.21|
|144 M/lg_A1, chart, 24 images|48.36|72.73|1.50|
|144 M/sg_B1, chart, 48 images|68.83|94.78|1.38|
|144 raw, full space|10.98|24.72|2.25|
|144 M/lg_A1, full space, 48 images|96.94|127.87|1.32|
|144 M/sg_B1, full space, 96 images|120.89|154.98|1.28|
|144 M/sg_B1, full space, subset gate|105.42|150.09|1.42|
|144 M/sg_B1, chart, subset gate|51.19|75.10|1.47|
|144 M/sg_B1, chart, 16384 train samples|150.10|189.83|1.26|
|144 M/sg_B1, chart, 16384 train /4096 subset|147.98|173.81|1.17|
|144 M/sg_B1, full space, 16384 train samples|259.66|369.05|1.42|
|144 CO-even raw, chart|6.60|31.50|4.77|
|144 CO-even Γ/lg_A1, chart, 24 images|47.53|67.62|1.42|
|288 raw, chart|22.15|56.34|2.54|
|288 K/lg_A1, chart, 72 computed images|581.85|778.23|1.34|
|288 K/lg_A1, chart, CONTROL_SUBSET=2048|442.69|656.30|1.48|

以上同源基准 72 使用已做40 raw steps 的 LC fixture、其独立 raw
能量已验证；不是额外求得的收敛物理态。72/144/288 所有 matched
pairs 的样本 endpoint hash 完全一致，初始能量差小于数值精度。
实际144 signed chart 将8192 train样本翻倍到16384，Slater
单步约2.18倍耗时、PF约2.00倍；full-space signed 路线实测
8192→16384 为 Slater 120.89→259.66s (2.15倍)，PF
154.98→369.05s (2.38倍)。不是所有步都必然线性。

Slater 最明显的优势在 raw（LC 约2.2–3.2倍，144 CO 例4.77倍）；恢复对称性后
真实投影图像本身主导成本，所以不能将 raw 倍率外推到整个任务。
在144实际默认 full-space Slater 路线，raw 2.25倍、普通投影
1.32倍，不能把这些与 chart 数值混为一谈。


在 144 的独立参数化对照，Slater raw 22.76→15.28s；同一非零
Bloch character 的 translation VAP 24→12 images、90.0→42.44s，
这是 chart early-stage 2.12 倍，不含 full release。PF 以前在
288 样本 SR 固定 shift 精度失败后错误地进入更大的自适应阻尼并
重算，守住原 residual 的精确重试后实际 148.15→61.36s，阻尼 .05
而非5.0。不能把两条不同阻尼更新称为逐项相同的优化轨迹。
下午 PF sampler 新增**精确 deferred inverse products**。对 rank2/3
单粒子 backflow 更新，只在提议阶段计算 Pfaffian minor 所需收缩，
完整 U/A^{-1} 及最后一个 D/A^{-1} 乘积在接受后才计算。小 minor
发生消去时回退原来的完整收缩，保留原 residual 检验和 rebuild
间隔；没有近似或图像/采样截断。Nf≥40 默认启用。144/288 LC/CO
八种实际 raw 8192-sample（32 chains、sweep124、2 CPU）旧/新相同
所有构型、接受和 rebuild 统计，sampler CPU 倍率：

| PF raw | uniform | balanced=.4 |
|---|---:|---:|
|144 LC|1.187|1.079|
|144 CO|1.181|1.209|
|288 LC|1.228|1.198|
|288 CO|1.335|1.242|

另外实际144 LC full raw 和 signed 96-image projected 各一步
2048 samples，旧/新 E、gradient norm、端点和最终参数逐位一致；
projected sampler wall 27.13→23.57s，整步 CPU138.20→128.74s，
即整步约1.07倍。其它 wall 差有共享机器负载影响，不能将 sampler
倍数外推为整步加速。144/288原始 dense hop/commit 及 raw/projected
7/55/124 sweep regression 验证通过。详见
reference_results/pf_lazy_move_products_20261231_pm/README.md。

最大的 projected 成本是所有真实图像的局域能/梯度和能量验收。
新增可选 CONTROL_SUBSET_SAMPLES=2048 (在 8192 train 下)：
同链同构型的候选能量差、4SE+Armijo 通过才提前接受，否则完整精确
回退且复用小批能量，最终独立测量仍完整。默认0保留原完全精确
line search。实际144 LC 4步2048 train/512 gate，Slater1.23倍、
PF1.14倍，并且本次分别与原路线最终 theta 逐位相同。真实288/8192 train、
2048 subset 的同源一步也通过：Slater 581.85→442.69s (1.31倍)，
PF 778.23→656.30s (1.19倍)。144 signed chart 48 images 的
实际8192/2048 subset 对照也通过：Slater 68.83→51.19s (1.34倍)，
PF 94.78→75.10s (1.26倍)，同初始构型、梯度和首次接受。144 signed full-space 对照中
Slater 120.89→105.42s (1.15倍)，PF 154.98→150.09s (1.03倍)；
该例整体加速较小，不能把 gate 的节省外推到所有态。
16384 train /4096 subset 实际 signed chart 测试中，Slater 候选
未通过4SE，自动回退全样本，150.10→147.98s（约1.01倍）；
PF 通过提前验收，189.83→173.81s（约1.09倍），同构型、同梯度且
两者均首次接受。保守门槛在接近收敛时确实会回退。288 对照中两种方法各自的初始 E、样本 endpoint、
梯度范数与原路线一致且都首次接受；control 分别260.09→96.64s、
332.28→149.50s。候选 E 是明确标记的 subset estimate。
这是可选随机
优化路径，不保证每一步都和完整能量验收一样。
下午新增 `CONTROL_SUBSET_PROGRESSIVE=1`（需配合非零
CONTROL_SUBSET_SAMPLES）：同时用原 paired gate 与利用完整
旧能量和候选概率的控制变量，最多一次扩大至两倍子样本、
缓存已经算过的根，较保守阈值、多种估计显著冲突时完整回退。
默认仍是原方法，新增模式不改变旧 paired resume key。
144 signed Slater 2048样本三步固定 full-candidate replay，
512预算的旧 paired 有一步必须评估全部1219个根，full-old
控制变量当步仅499根即可通过；1024预算的另一案例反而旧
paired 更好，因此合并两种检查而非宣称普遍加速。
Slater/PF 两个实际72-site Slurm smoke 中 progressive
trace 确已执行，精确回退复用和零候选权重单测均通过。
这仍是可选统计优化，最终独立测量保持完整物理投影。
不建议通过少量 PROBES 来提速最终优化。实际 144-site signed PF 实态
（96 个 computed images、512 个 MC 样本，同构型）用24个 probes
时梯度/局域能评估快约3倍，但 SR 方向与精确方向的余弦只有
.40–.41，真实梯度预测下降量仅20–22%，且样本协方差 trace 膨胀
约4.9–5.7倍。增至2048样本、72/96 probes 的固定池测试，
平均 E/site 偏差仅3.2e−6，SR 方向余弦却仍只有 .696，预测
下降量约58%。这说明光看训练能量曲线不足以验证这种近似。
建议 PROBES=0；优先 exact quotient、减少不必要的
order 测量，以及可选的 CONTROL_SUBSET_SAMPLES，而非牺牲 SR 方向。
实际能量训练与慢 CO 相关的采样可分开：建议先以 RAW_SWEEP_SIZE=55、
VAP_SWEEP_SIZE=124、ORDER_SWEEP_SIZE=248（尤其 CO 混合慢时）做
独立对照，保留 ESS/Rhat；不能把削减 sweep 当作无损提速。
另一个实际144固定态4096 sample 的 chain-count 比较（16/32/64/128）
表明增加到128条链不等同于更好混合：每链帧数降到32，burn 成本
增加，若干 CO 对角代理 Rhat 升至1.25–1.49；16–32链在这两个
状态的采样效率更好。8192 train 默认32链合理，最终误差以实际
ESS/Rhat及完整 LC/CO/CDW 独立测量为准，对角代理不能替代 LC。
实际 Slater signed A1 冻结态从2048个 order samples、sweep124
改为8192、sweep248/thin2/span2 独立复测：LC .3937±.0136
→.3972±.0062，CO .02191±.00318→.02069±.00154，
CO Rhat 1.153→1.011，ESS241→2232。PF signed A1 实态
同样复测：LC .3874±.0114→.3841±.0044，CO .02779±.00506
→.02056±.00137，CO Rhat1.116→1.006，ESS279→3848。
两个冻结态保存强 LC，不是对全部竞争态的基态证明。
这是样本数和 sweep/
thin 同时提高的结果，不单独归因于某个设置。

`PROBES` 审核可用 benchmark_pf_image_probes.py 独立重复。
另测试 determinant 低秩 lemma、L1 guard、rank4 展开、共享行权重；
虽精确，但144/288投影提速不稳定，没有替换生产内核。

其他提速包括 native determinant 稀疏更新、缓存与实际 symmetry quotient、
共享 PAV 及 node-safe numerator、较小 intermediate order budget、
仅竞争相关测量（Slater 默认 signed COMPETITION_ONLY=1），均在详细
README 记录实际数值和反例。无需盲目加 CPU 或采样接受率。

## 4. 如何挑最终态并高精度测量

不应仅看训练 E 或挑最高 LC 的 seed。先临时或全部结束后分析：
```bash
OUT_ROOT=results/slater_signed144 sbatch ed_benchmark/vmc_zeroT/slurm_analyze_slater_symmetry_cpu.sh
OUT_ROOT=results/pf_signed144 sbatch ed_benchmark/vmc_zeroT/slurm_analyze_fullpf_symmetry_cpu.sh
```
两个 analyzer 新增 sector_coverage_by_V.csv、sector_coverage_totals.csv
及 sector_missing_by_V.csv，区分 signed/ordinary、已优化/精确 TR
伙伴/未完成标签，附缺失 label 的最强 raw/PAV 来源。Slater 的
fixed_final_V*.png 只取最终严格恢复的最低能态真实父链；
PF 增加 scan/symmetry_paths/strict_sector_winners/，与原 observed
winner 轨迹分开。不凭空补齐未实际计算的阶段。

两份 analysis sh 还自动生成 runtime_by_stage.csv、runtime_by_phase.csv
和 runtime_by_seed_V.csv：
读取现有 trace 的实际中位秒/步与 sampling/energy-gradient/SR/control
耗时占比，对已启动阶段的同样本数/验收方式估算剩余训练时间。
若下一阶段的样本数还没测过则标记未知，不将 raw 的速度外推到
投影、尚未启动的扇区或排队时间。也可独立本地运行
`python ed_benchmark/vmc_zeroT/report_vmc_runtime.py results/your_run`。

新输出 strict_full_symmetry_winners.csv 和 strict_full_symmetry_per_seed.csv
只列实际全部适用空间/TR 恢复结果；保留旧 observed/final best 作为
有限步变分上界。energy_vs_order_all_V.png 以同一归一化比较 raw、最优
观察 VAP 与 strict，标明它们若不一致。Slater 默认 QUANTUM_SAMPLES=128 在各候选最终最低态及 strict 态上
独立核验 Q、little-group 生成元、TR 实规范残差和粒子数，并输出
quantum_numbers.json；0 可跳过。旧 Slater/PF checkpoint 可直接用
measure_vmc_quantum_numbers.py 检验，不训练、不测 SC。
不参与测量的投影节点不做
局域估计替代；LC/CO/CDW 均排除同一三角形贡献后给出常规竞争量。

用 remeasure_vmc_competitors.py plan 冻结实际 checkpoint、物理 projector
和哈希；若只比较严格全适用对称性恢复的候选，直接使用
scan/strict_full_symmetry_candidates.csv 作为输入（保留各已完成 sector，
不只是每个 seed 的一个最低态）。选择能差小、强 LC/CO 或不同扇区的候选。若 V-scan 很耗时，
可先设 ORDER_SAMPLES=2048–4096 作为所有候选的初步关联图，
能量独立测量仍维持大样本；之后只对冻结的竞争态使用
MEASURE_ORDERS=1、ORDER_SAMPLES=16384 或更大预算（可与
能量复测表合并）。初步小样本关联不能替代出版级复测。能量复测可用
slurm_remeasure_vmc_competitors_cpu.sh 独立 65536 或262144 samples，
分块存储链及随机状态。以下例子让实际已完成的 strict checkpoints 中
能量最优、LC/CO 强、且能差小于 3 个合并标准误的候选进入复测：

```bash
python ed_benchmark/vmc_zeroT/remeasure_vmc_competitors.py plan \
  --csv results/slater_signed144/scan/strict_full_symmetry_candidates.csv \
        results/pf_signed144/scan/strict_full_symmetry_candidates.csv \
  --plan results/final_competitors.json --top 3 --within-sigma 3 --order-window 0.8
# 上一步输出实际索引；假设0–7，必须按你实际的最后一个索引替换7。
PLAN_PATH=results/final_competitors.json OUT_ROOT=results/final_remeasure \
  EVAL_SAMPLES=262144 CHUNK_SAMPLES=8192 WITH_V_SLOPE=1 \
  sbatch --array=0-7 ed_benchmark/vmc_zeroT/slurm_remeasure_vmc_competitors_cpu.sh
# 中断时使用原命令和 OUT_ROOT 续算；不要改冻结 plan/链/样本设置。
python ed_benchmark/vmc_zeroT/remeasure_vmc_competitors.py collect \
  --output results/final_remeasure
```

72-site Slater 与 PF 两种独立 262144-sample 功能测试均已实际完成；
PF 严格实 signed M/sg_A1、48 images、32 chains、sweep124、
thin2、3 threads、每块8192，先暂停在32768，再原参数续至262144，
累计计时 748.63s，energy ESS 94627，split Rhat 1.00035，
能量/斜率及 cross-V 冻结态结果均正常输出。该 PF 是仅做很少优化的
功能性 smoke fixture，特意不拿其能量作为物理结果或生产耗时保证。
见 reference_results/slater_symmetry_speedups_20261231/
pf_frozen_262144.json 及 resume/collect 记录。
如果最终262144样本单个任务太慢，下午新增**独立链分片 Slurm**：
四个任务各8 chains、65536 samples，仍然每链8192个 frame。
各自独立 RNG、独立 checkpoint，完全可以在四个节点并行。不是
将链反复截断或把四个误差简单平均。合并时按照 frame-major 顺序拼接
链列，重新计算全部32条链的 ESS、Rhat、标准误以及 E−V 协方差。
例如仅一位候选，或有 n 个候选时 array 取 0 到 4n−1：
```bash
PLAN_PATH=results/final_competitors.json OUT_ROOT=results/sharded_eval \
SHARDS=4 EVAL_SAMPLES=262144 CHAINS=32 CHUNK_SAMPLES=8192 WITH_V_SLOPE=1 \
sbatch --array=0-3 ed_benchmark/vmc_zeroT/slurm_remeasure_vmc_sharded_cpu.sh
# 等对应四个 shard 已完整结束；合并时可指定 --index 0
python ed_benchmark/vmc_zeroT/merge_vmc_remeasurement_shards.py \
 --plan results/final_competitors.json --source-root results/sharded_eval \
 --output results/sharded_eval_merged --shards 4 --index 0 \
 --expected-samples 262144 --expected-chains 32
```
如果某个 shard 中断，仅重新提交对应 array index 和原设置即可。
不同冻结参数哈希、物理 projector、采样设置、重复 RNG seed/状态
或不完整 checkpoint 都会拒绝合并。最后合并的 checkpoint 只供
collect/frozen-v，并不是可以继续采样的单个链状态。实际 72-site PF
8192-sample 四分片（8 chains/shard），第一片暂停后续算、合并、
跨 V 能量全部实际通过，保留32条链256 frames/chain。该例为功能
验证，不能把四任务用额外 CPU 的并行耗时误说成单核算法提速。
实际成熟 144-site signed M/sg_A1 实 Slater（48 computed images），
16384 样本、32 chains、sweep124、thin2：单1 CPU wall 411.26s，
四个独立各1 CPU shard 并行 wall 273.83s（1.50 倍；共享机器有其它
任务，CPU 总工作量382.92→573.11s，不能视为单核提速）。
E/site −.352920(145) 对 −.353006(123)，差在合并统计误差内；
合并 ESS10080→12568、Rhat 1.00059→1.00018 是这次独立随机流
的实测，并不保证每次 ESS 上升。见 pm_sharded144_slater_production.json。

近态还可用 bridge 相关能差，LC 与 CO 等
相距较远的态不一定有好概率重叠，必须保留原独立结果。
可直接比较两个冻结 checkpoint：
```bash
SOURCE_A=results/.../state_A SOURCE_B=results/.../state_B \
OUT_ROOT=results/bridge_AB EVAL_SAMPLES=8192 \
sbatch ed_benchmark/vmc_zeroT/slurm_remeasure_vmc_pair_bridge_cpu.sh
```
下午新增：同一组 frozen wavefunctions 可一次算出整个 V 区间的**配对能差**
及误差，不需对每个 V 重新算投影局域能。把 `V_VALUES="3.6 3.8 4 4.2"`
加在同一 bridge sbatch 前即可。源态也允许各自在不同 V 优化所得（但
必须有相同 hopping graph、粒子数等），先把两态局域能转换到相同参考 V，
再比较。缓存每个配置的三角形相邻占据对数 D，利用
E_ψ(V)=E_ψ(Vref)+(V−Vref)⟨D⟩_ψ。在每个 delete-chain jackknife 中
同时求 E_A,E_B,D_A,D_B 的全 4×4 协方差，因此跨 V 的能差 SE
不把截距和斜率当成独立。样本池首次生成以后，用相同 SOURCE_A/B、
OUT_ROOT 及采样参数只调整 V_VALUES 即可重绘/重新生成
frozen_V_pair.csv（旧 cache 无 D，需新 OUT_ROOT）。不等于新 V 的重新
优化能量，也不跨不同物理模型比较。低重叠时仅给各自独立统计。
72-site 不同 source V 功能例（2048 samples/state，2 CPU）Slater 和 PF
均跑通，overlap .99223/.99346；Slater 原采样+评估 40.62s，缓存重新
生成9个 V 值 4.63s（含 Python 启动，机器负载不同），无需新的投影评估。
PF 原采样+评估 56.68s。单位测试与直接逐 V jackknife 一致至1e−11。
原例波函数仅做很少步骤，不能用于判断物理基态。数据见
reference_results/slater_symmetry_speedups_20261231/pm_bridge72_*。
进一步用成熟144 signed Slater V=3.9 冻结父态及6步更新态
4096 samples/state 测到 overlap .998949。在共同 V=3.9
配对更新态−父态 = −0.000233710±0.000021389 t/site；
同一抽样的两份独立均值差 +0.000265142±0.000285544，符号
甚至相反且误差大13.35倍。一次能量和斜率估计在3.6→4内差值
仍从−.0002311到−.0002346；只说明这两个冻结态，不是每个 V
重新优化或相竞争全局结论。见 pm_bridge144_slater_scan.csv。

若有 frozen plan，也可用 PLAN_PATH、INDEX_A、INDEX_B。结果保留
各自独立估计、bridge 差值误差及概率重叠；重叠不够时不报告
不可靠的 bridge 差值。
### 可选：在多个 V 上续算已恢复对称性的低能分支

all-sector 主流程仍保持 raw-to-raw，避免把前一个 V 的最低扇区
当作下一点的唯一可能。若已有真实 frozen final state，可另开独立
Slater/PF branch，保持实际 Q/irrep/TR，并将每个 V 的完成态用于
下一点。默认保存原有 chart，也可 RELEASE_CHART=1 在首点解除
内部周期限制。此路线用于追踪已知竞争相，不代替 all-sector 搜索；
即便后一点能量较高也保留该分支。示例：

```bash
SOURCE_RUN=results/.../real_0 OUT_ROOT=results/slater_LC_branch \
V_VALUES="3.9 3.8 3.6" STEPS=40 \
sbatch ed_benchmark/vmc_zeroT/slurm_continue_vmc_sector_cpu.sh
```

也可用 PLAN_PATH=results/final_plan.json、--array=实际范围来续算
多条冻结分支；原 V 自动作为图/CSV 的第0行，不放入 V_VALUES。
每点独立 checkpoint、祖先哈希及 branch_scan.csv/png（实际
训练时间、若 CHECK_INITIAL_SAMPLES>0 则包括旧态在新 V 的独立
能量、更新后的能量与差值），重启不重复
已完成的优化。若 CHECK_INITIAL_SAMPLES>0，旧态在新 V 的
独立能量及完整冻结 initial_state 也保留，避免有限步优化较差时
丢掉已有变分上界。实际144 A1 实态 V=4→3.9→3.6 的
full-space 每点6步2048训练测试，Slater E/site
−.354099/−.356409，PF −.353661/−.356924（独立评估4096）。
LC opposite intertriangle 在.381–.395范围；PF 在3.9的更新态
独立能量甚至比冻结父态高约 .000969±.000466，正是保留父态的
理由。这几条有限优化分支不能代替全部随机 seed/sector 搜索。
另外对两个 V=3.9 父/更新态做4096/state 独立 bridge：Slater
更新态−父态 = −.000242±.000028，PF = +.000011±.000038。
概率 overlap .99895/.99852，差值 SE 比不配对独立估计缩小15.0/
12.3倍。PF 的独立 MC 差值在两次测量中甚至改变符号；真实差值
仍未分辨，所以不根据一次带噪能量把父态丢掉。
可选 CONTROL_SUBSET_SAMPLES 用于较快验收，独立
能量仍完整；旧单点 TARGET_V 用法不变。

Slater 低能竞争者可成批精确提升为 PF（PROMOTION_PLAN），保持所有构型
振幅且不添加 SC 源，随后独立 PF 优化；这是一条补充搜索、节省重复
raw 训练的路线，不应替代独立 PF 随机初值。实际 144-site 同一个
Slater determinant 以两个 SO(Nf) 轨道基嵌入 PF；初始波函数相同，
但 PF 切空间不同。LC 的两个 20-step 结果能差不显著；CO 的默认嵌入
20 步使独立能量变差 0.000934±0.000405 t/site，而旋转嵌入仅
+0.000316±0.000373（未分辨），两种都未证实比原 Slater 起点更好。
因此初始精确嵌入及阶段中间的最佳 checkpoint 应保留，不能把最后一步
必然当作最低能量。

同一 full-space Slater final state 与其精确 PF 嵌入的短等时预算
测试（144/Nf44/V4，2048 train、8192 eval，1 CPU，实际训练约
145–185s），两种变分切空间产生不同轨迹。独立 bridge 冻结复测：

| 起点 | Slater 步/秒 | PF 步/秒 | PF−Slater E/site，bridge |
|---|---:|---:|---:|
|LC ordinary real|3 /145.13|3 /164.24|+0.0000475 ±0.0000228|
|CO ordinary complex|3 /184.62|2 /164.87|+0.0000764 ±0.0000290|

概率重叠约.999/.998，差值 SE 比独立估计缩小14.5/15.3倍；
两个有限预算 PF 结果并不优于 Slater，和上述较长/不同 chart
的 signed PF 结果并不矛盾。变分包含关系保证理论最优值而非
优化器的任意有限时间结果。

详细命令、参数及原始验证：README_SLATER_SYMMETRY_zh.md、
README_GAUGE_SECTORS_zh.md、README_ALL_SECTORS_zh.md；
reference_results/slater_symmetry_speedups_20261231 和
reference_results/gauge_symmetry_20261231 含数值及 Fock 检查。


### 同一 V 的针对性 refinement（少算不代表排除相）

先对所有初值/扇区做 scout 优化，保证 momentum/irrep coverage；
如果每个 seed 都跑高精度长 VAP 很耗时，可以冻结各 V 的实际候选，
再只给竞争态额外步数。以下保留每个**已测量**物理扇区的最低观测态、
强 LC/CO、能量在统计误差窗口内的候选；尚未探索的扇区仍需检查。
不同 V 的候选可放在同一个 Slurm array，无需手工指定 TARGET_V：

```bash
python ed_benchmark/vmc_zeroT/remeasure_vmc_competitors.py plan \
 --csv results/slater_signed144/scan/strict_full_symmetry_candidates.csv \
       results/pf_signed144/scan/strict_full_symmetry_candidates.csv \
 --plan results/scout_refine_plan.json --top 3 --within-sigma 3 \
 --order-window .8 --sector-winners

# 假设 plan 输出 12 项，按实际索引范围替换 0-11。
PLAN_PATH=results/scout_refine_plan.json OUT_ROOT=results/refine_same_V \
REFINE_SAME_V=1 STEPS=80 CHECK_INITIAL_SAMPLES=16384 \
SAMPLES=8192 EVAL_SAMPLES=65536 \
sbatch --array=0-11 ed_benchmark/vmc_zeroT/slurm_continue_vmc_sector_cpu.sh

# 中途可收集；全部完成后可 REQUIRE_COMPLETE=1
PLAN_PATH=results/scout_refine_plan.json OUT_ROOT=results/refine_same_V \
sbatch ed_benchmark/vmc_zeroT/slurm_collect_vmc_refinements_cpu.sh

# 强竞争态和近简并态再高精度复测，自动保留所选 refinement 的父/子两态。
python ed_benchmark/vmc_zeroT/remeasure_vmc_competitors.py plan \
 --csv results/refine_same_V/refinement_candidates.csv \
 --plan results/refine_pair_remeasure.json --top 3 --within-sigma 3 --order-window .8
```

输出 refinement_candidates.csv、refinement_comparison.csv、
refinement_status.json 和 refinement_energy_order.png（每个 V 的
LC/CO 横坐标、相对 E/N 纵坐标、父态→更新态箭头）。父态和更新态
始终保留，进入最终选择的 refinement pair 不再因同 seed/sector
去重而隐含丢掉另一态；尤其需要区分统计波动和实际能量下降。
实际混合 V 的72-site Slater V=3.9、PF V=3.8 两个1-step smoke 均从
新 Slurm 入口完成，四个冻结候选、成对计划和图全部通过验证。
这是一条可选减少总体训练成本的 refinement 流程，不是证明较高能
seed 不会在更多迭代后胜出的严格剪枝。

### 下午追加：PF 的精确 LC 关联矩阵缓存

在保持原有完整投影和物理扇区不变、无 probes 的条件下，竞争序 LC 的双跃迁关联可复用同一批单跃迁 Pfaffian 小矩阵。新实现对活跃 backflow、至少 144-site 的适用路径自动启用；投影幅度近乎抵消时回退至原算法。四个实际可支持的 144/288-site LC/CO 冻结样本池，关联值与旧核最大差 (1.11\times10^{-16})，LC 关联核的 CPU 加速约 1.19–1.35 倍（加入额外保守回退前的匹配计时，非整个训练任务）。独立含本征节点、近抵消节点、signed/TR 的 Fock 与随机跃迁回归测试也通过。参考 `reference_results/pf_lc_minor_cache_20261231_pm/README.md`。不改变采样预算、扇区数、目标波函数或序参量定义。

### 下午追加：只补缺失物理扇区，不重算 raw

分析输出的 `sector_missing_by_V.csv` 有 momentum、point 与建议 raw 来源。可用
`SECTOR_LABELS="1/3,1/3:lg_E1"`（实际以 CSV 的 momentum:point 为准，或实际 sector ID），
显式选择这个扇区，而不是再由 top-2 筛选。原 raw 以及旧结果不改；新输出中
若 raw hash、完整扇区表、筛查参数与物理模型兼容，自动复用已完成的筛查。
Slater 继续使用原始 seed array 索引、参数和原 raw 根目录：

```bash
START_RAW_ROOT=results/slater_signed144 OUT_ROOT=results/slater_signed144/coverage_fill \
SECTOR_LABELS="1/3,1/3:lg_E1" V_VALUES="4" GAUGE_SECTORS=1 \
NF=44 L1=2 L2=1 AUTO_SCAN=0 \
sbatch --array=0-0 ed_benchmark/vmc_zeroT/slurm_slater_symmetry_cpu.sh
```

上面索引 0 仅为示例，必须替换为 CSV 建议 raw 对应的原索引，并保留原始
RNG_SEED、PRESET_SEEDS、RANDOM_SEEDS、模型和 screening 设置。PF 可直接指定
单个完成的 raw 目录（不是 array）：

```bash
RAW_INPUT=results/pf_signed144/task_0/V_4/lc_opposite/raw \
OUT_ROOT=results/pf_signed144/coverage_fill/seed0_V4 \
SECTOR_LABELS="1/3,1/3:lg_E1" GAUGE_SECTORS=1 \
sbatch ed_benchmark/vmc_zeroT/slurm_fullpf_sector_search_cpu.sh
```

以 72-site 两个实际 Slurm 路径检验指定 g016，复用原 screen，不重训 raw。
不自动把这个指定扇区与低能竞争态等同；支持弱也不等于物理扇区不存在。
普通/签名完整小系统 roster 的 ID、momentum:point 和 TR partner 单测通过。

### 下午追加：精细复测分阶段分配、训练诊断

所有候选可设定最终 `EVAL_SAMPLES=262144 CHUNK_SAMPLES=8192 MAX_CHUNKS=2`，
先各自存 16384 samples 的精确能量检查点。然后读已有 frozen plan 和输出：

```bash
python ed_benchmark/vmc_zeroT/plan_vmc_remeasurement_resume.py \
  --plan "$PLAN_PATH" --output "$OUT_ROOT" --min-samples 16384 \
  --keep-per-group 3 --sector-winners
```

会生成 `remeasurement_screen.csv` 和 `remeasurement_resume.json`，其中
`resume_array` 可直接传给原 Slurm 的 `--array`，其余参数完全不变，
`MAX_CHUNKS=0` 完成余下样本。默认保护 lc_opposite、ps_co_even；只有同一
Hamiltonian 的全部候选都有可靠的独立链统计，才可将远离最低能量宽容差带
的候选暂缓复测。缺少样本、混合不佳、身份不一致均不会被当作高能排除。
这只是资源分配启发式，不是经过 sequential testing 校准的置信区间；
若要精确比较最终几个态，保留原状态后用新 RNG/目录独立确认。
实际 72-site 四个冻结候选各4096/32768 samples 均保留，因为宽误差带重叠。
原262144完整 checkpoint 准确识别为已完成。训练分析的两个 sh 另自动
输出 `scan/convergence_review.csv`：同阶段尾部下降量、轨迹趋势、接受率、
reweight ESS、独立能量 SE/Rhat 等。帮助区别“优化尚在下降”“混合或精度问题”
和“候选需要独立复测”，不自动提前终止优化。

### 下午追加：Slater 完整 raw 四通道关联的精确对称镜像

不同三角形上守粒子数的双线性算符相互对易。只有所有三角形都是显式
anchor 时，可把 Gram 的 `[i,a,j,b]` 直接镜像到 `[j,b,i,a]`（不是复共轭），
同三角形及投影中的部分 anchor 坚持原算符次序。144/288 raw LC/CO 四个
实际固定池（64 samples），完整 LC/CO Gram kernel CPU 加速 1.70–2.18 倍，
最大关联差约1.6e-15；不是整个 VMC 步的提速。odd/even 粒子数、普通、
signed/TR、全/部分 anchor 均有回归测试。

144 PF 的另外一组高重叠 parent/update 配对复测，V/t=3.9，4096/state：
独立差为 −1.78e−5±3.27e−4，配对差为 +2.67e−5±5.15e−5 t/site，
误差缩小6.34倍（重叠0.99834）；差值仍未显著，不能据此说 update 能量更好。
冻结跨 V=3.6–4.0 的差值均未显著。对应的具体测试数值见
`reference_results/vmc_20261231_pm/`。

### 下午追加：独立冻结能量的可选严格条件无偏控制变量

只用于完成优化后的固定波函数复测，不改变 P 的物理扇区、Markov 采样目标、
VAP 梯度、SR 或 order 测量。独立 pilot 比较真实 little group 不变子群的
部分投影 Q（PQ=P），选择预期有收益且泄漏小的 Q；若无合适子群，回到完整
H。对每条独立链的完整帧，随机无放回挑选比例 f（默认约 1/4）的帧，以完整
P 局域能量校正便宜的 Q 残差。每帧估计量为
`E_Q + I/f * (E_P - E_Q)`。固定整个 Markov 池和独立 pilot 后，对随机
校正抽样的均值严格等于该池完整 P 局域能量均值。即使部分估计方差较大，
也没有通过省略校正来压低能量；数值不安全时对应 chunk 回到完整 H。
可恢复独立采样与校正 RNG，保留每条链的 ESS、Rhat 和校正误差。
原精确独立复测 sh 仍是正式默认，CV 是独立可选路径。

```bash
PLAN_PATH=results/final_candidates.json OUT_ROOT=results/final_cv \
EVAL_SAMPLES=262144 PILOT_SAMPLES=1024 CORRECTION_FRACTION=0.25 \
WITH_V_SLOPE=1 sbatch --array=0-3 ed_benchmark/vmc_zeroT/slurm_remeasure_vmc_commuted_cv_cpu.sh
```

只对 plan 中已有非 raw 的物理投影态使用；数组范围按实际候选数替换。
144-site、Nf=44、同随机流、8192 samples/32 chains、2 CPU、sweep124/thin2
实测的强 LC 冻结态（不是两个模型的全局基态）：

| 路径 | Q/P images | 完整 H CPU(s) 含 sampler | CV CPU(s) | 完整 SE | CV SE |
|---|---:|---:|---:|---:|---:|
| Slater | 8/48 | 202.42 | 144.39 | 2.180e-4 | 2.354e-4 |
| PF | 24/96 | 479.45 | 342.78 | 1.884e-4 | 2.035e-4 |

两者相同样本数 CPU 约1.40倍，同精度估计 CPU 效率约1.20倍，**不含一次性
pilot 的成本**；PF 此次争用机器 wall 362.93→351.81s，Slater 227.63→134.16s，
不要把 CPU 比率当作普适 wall 比率。长预算才值得摊薄 pilot。两次完整 P
独立重放的随机流/最后配置/逐帧 dH/dV 计数完全相同。CV 与完整 P 的配对
差分别 +9.63e-6±4.71e-5、−9.87e-5±8.61e-5，均不能判定偏移。
小72-site 强制 full fallback 的暂停续算和完整重放逐样本相同。
小完整 Fock 空间 ordinary、signed/TR、非 Gamma 与内禀节点的 Slater/PF
能量恒等式测试及独立链校正的条件均值测试均通过。详见
`reference_results/vmc_20261231_pm/pm_cv144_*_audit.json`。
最终竞争态若差值接近误差，仍建议完整 P 的独立262144样本复测确认；
CV 不是提前删扇区、缩减物理投影或证明 LC 竞争态最优的理由。

### 下午追加：PF 完整独立三角形关联

已有 LC-only 精确缓存已扩展到 standalone 四通道 LC/pseudospin/CO 关联；
raw 全 anchor 的不同三角形双线性双算符同样采用精确 Gram 镜像。
144-site 固定 LC/CO 样本池，raw 完整关联 kernel CPU 2.84/2.87倍；
合法投影的 LC/CO 完整关联 kernel 1.30/1.24倍。投影输出逐位相同，
raw 最大差1.31e−15；含内禀节点的 ordinary/signed 和精确 Fock 回归通过。
联合 pairing+LC 测量时主要耗时在 pair kernel，试验没有稳定整体加速，
因此默认不启用新增联合缓存路径。参考
`reference_results/pf_full_correlation_cache_20261231_pm/README.md`。
两种 ansatz 都没有削减扇区或 Monte Carlo 样本数。

### 下午追加：Slater→PF 对照及有针对性的提升计划

两类结果分别运行分析 sh 后，可直接对比各个 *相同实际扇区* 的严格候选：
```bash
python ed_benchmark/vmc_zeroT/compare_vmc_ansatz_promotions.py \
  results/slater_signed144 results/pf_signed144 \
  --output results/compare_slater_pf144
```
读取各自 `scan/strict_full_symmetry_candidates.csv`，也可输入已经冻结的
remeasurement plan。使用实际 torus、Nf、Hamiltonian、Jastrow/backflow 和 Q/irrep，
根据真实 character 判断是否需要实 TR（不是简单假定 Q=−Q 就要求实态）。
输出 `ansatz_sector_comparison.csv`、按 V/模型分组的 LC/CO vs E 对照图，以及
`slater_to_pf_promotion_plan.json`。计划保留最优 Slater、能量有竞争力但 PF
覆盖缺失/未显著更低的扇区及强 LC/CO 分支；奇数 Nf 不尝试不支持的 PF chart。
可加 `--all-missing` 扩展所有 Slater 已看到但 PF 未覆盖的扇区。
这只是建议补算的路线，不能把未入计划的 PF-only 态排除掉。

```bash
PROMOTION_PLAN=results/compare_slater_pf144/slater_to_pf_promotion_plan.json \
OUT_ROOT=results/compare_slater_pf144/pf_promoted \
sbatch --array=0-2 ed_benchmark/vmc_zeroT/slurm_promote_slater_to_pf_cpu.sh
```
数组范围按 planner 打印为准。实际 144 signed Q=(0,1/2),sg_A1 的两个冻结
候选 PF−Slater=−0.0002280±0.0003221 t/site，尚无显著差别；新 plan 实际
export 精确 Slater→PF 后完整投影幅度比误差6.4e−14、总局域能误差7.82e−14。
72-site 两类 strict 候选的不同扇区不会强行比较。已精确嵌入的同一波函数
标为 exact_embedded_same_wavefunction，不当成两个独立统计结果。
真正确定最优结果仍需要独立 PF seeds、完整扇区恢复与独立复测。

进一步完整测量验证：Slater raw 144/288，1024/512 样本，实际独立
order 测量包括 Gram 全通道、密度、图和输出，CPU 20.05→12.14s、
43.93→25.70s（1.65/1.71倍）；加上共同采样成本分别1.43/1.43倍。
输出数组逐项对照。PF 的 288-site 补测试（**冻结 Slater 的精确 PF 嵌入，
不称为优化后的 PF 基态**）：raw 64样本/96 anchors 的 LC/CO kernel
CPU 2.60/2.31倍；合法投影16样本的 K/lg_A1 quotient72 LC 与非 Γ
(3/4,1/4)/none CO，CPU 1.16/1.14倍，投影数组逐位相同。
这些都是关联测量速度而非训练迭代速度。

### 下午追加：更大系统 CV 与可选自适应校正

同一严格物理 K/lg_A1 投影的288-site、Nf=88、72 computed images
固定 PAV 试验，2048 samples、32 chains，Q=6 images。
Slater full CPU433.59→261.96s（1.66倍），同SE效率1.68倍；
其精确 PF 嵌入的 full CPU600.19→385.32s（1.56倍），同SE效率1.61倍。
后者是 Slater-equivalent PF 试验，**不是已训练 PF 基态**。配对的 CV−full
分别 −4.49e−5±3.20e−5 与 −5.95e−6±2.69e−5 t/site。
不含一次性 pilot，不是整个 VAP 任务。

可另设 `AUTO_CORRECTION_FRACTION=1`：独立 pilot 以实际 CPU、残差二阶矩
及独立链保守余量在 0.125/0.25/0.5（及用户设定的分数）中选校正比例，
不变更已冻结的优化参数。默认固定校正比例仍是0.25，原 checkpoint 可续算。
上述288 Slater 采用自适应 f=.125，同一 full pool 的 CPU434.78→233.10s
（1.87倍），SE4.04e−4→4.10e−4、同精度 CPU 效率1.81倍，配对差
+2.44e−5±4.53e−5。是降复测计算量，不是减训练步。

还可选 `CORRECTION_STRATA=4`：在每条固定链上按 |Qψ/Pψ−1| 分层，用独立
pilot 残差确定各层预算，层内均匀无放回抽样，校正乘 (N_h/m_h)。
每一层都有非零采样概率，条件均值严格与完整 P 一致，安全时才启用，
不足时回到均匀校正。144 Slater/PF 的独立链交叉验证＋500次校正重抽样
表明仅校正方差约缩小1.50–2.19倍，**全部能量方差**的预计改善更小
（约1.02–1.12倍）；暂保持可选。实际144 Slater 自动和分层两条4096样本
Slurm 暂停续算均执行，完整 P 重放相同随机流、末配置、dH/dV 计数；
配对差 +1.12e−5±4.76e−5 与 +2.54e−5±3.36e−5。
两者均不能声称能量偏移。正式竞争态仍建议用完整 P 独立复测确认。

### 下午追加：PF 超导序的独立、可并行测量

若本轮主要研究 LC/CO，可以把原 PF 训练 shell 的 `BASIS=off`（以及
适用的 `ORDER_COMPETITION_ONLY=1`）设为跳过 pairing **测量**，不会删掉
Pfaffian 变分波函数中的配对自由度。等低能竞争态确定，再单独对已冻结的
PF 物理投影态计算 pair-RDM、n(k)、远距离与 connected vertex。
新脚本可以把 16,384 次 order samples 分成4个独立链 shard：

```bash
# 示例：两个冻结 PF 候选，每个32条独立链、四个 shard
jid=$(PLAN_PATH=results/pf_final_candidates.json OUT_ROOT=results/pf_pair_final \
  PAIR_SAMPLES=16384 CHAINS=32 PAIR_SHARDS=4 PAIR_BASIS=ab \
  PAIR_ORIGINS=2 sbatch --parsable --array=0-7 \
  ed_benchmark/vmc_zeroT/slurm_remeasure_pf_pair_orders_cpu.sh)
PLAN_PATH=results/pf_final_candidates.json OUT_ROOT=results/pf_pair_final \
  PAIR_SHARDS=4 sbatch --dependency=afterok:$jid --array=0-1 \
  ed_benchmark/vmc_zeroT/slurm_merge_pf_pair_orders_cpu.sh
```

候选下标 i 的 shard job index=i*PAIR_SHARDS+j。每个 shard 独立 RNG、完整
链帧、精确 physical P、无 probes，已完成 shard 可以重复提交而不会重算。
合并检验 model/参数 hash、RNG、basis/torus、链和样本数、二进制 payload，
然后**连接完整链级 pair/rho/spatial blocks 后重新进行 discovery/holdout**
及 Wick/vertex 分析，绝不平均各 shard 自己选出的最大特征值。
最后运行
`python ed_benchmark/vmc_zeroT/remeasure_pf_pair_orders.py collect --output results/pf_pair_final`
生成 `pair_order_scan_default.csv`。图中建议优先看 `sc_m2_cv`、`sc_far_cv`
及 connected 对应量和误差，不是仅看样本内最大 `sc_lambda_max`。
实际 72-site 128 samples/8 chains，2 shard，独立测量与合并均成功，
重复提交不重算，pair/rho/spatial 和 frame-major origin 逐位等于原 shard
拼接，nk_sum=22、4条 discovery/4条 heldout；独立重新分析所有 SC 汇总
数值通过。该未充分优化的72-site fixture只验证功能，不作为超导结论。
并行 shards 的目标是缩短 wall，非减少总 CPU；大样本最后竞争态才需要。

PF pairing shard 进一步支持可恢复的**链内分块**：如总16384样本、4 shard，
每个 shard 为4096样本，可设 `PAIR_CHUNK_SAMPLES=512 MAX_CHUNKS=2` 先算两块，
再保持原参数、改 `MAX_CHUNKS=0` 重提。保存每条独立链末配置、采样和 origin
RNG、按帧数累加的 pair/rho/spatial blocks；不将 chunks 当成新独立链，也不平均
chunks 的最大特征值，而是在该 shard 完成后重新分析。默认 `PAIR_CHUNK_SAMPLES=0`
保持原来一块完整测量。分块主要防止长 pair 测量被中断后白算，不保证计算更快。
72-site 实际128样本/8链/2 shard，32样本/chunk，首 shard 暂停后续算与独立
同随机流连续执行的 pair/rho/spatial、origin、mode **逐位完全相同**；
最终合并和 holdout 重算通过。该功能不改变原 PF 变分优化。

### 可选：条件 RDM 测量（不近似投影，不改训练）

另一个独立的 pair measurement estimator 可以对固定波函数的 pair-RDM
以及一体 RDM 做条件抽样。每帧从真实完整投影态的采样构型选择一个已占据
物理 pair（或 site），移走相应粒子后遍历相同 pair basis 的全部可插入位置，
构造条件振幅外积。pair-RDM 每个样本是 PSD；没有可删除 pair 时输出零，
但仍计作一个样本，绝不丢弃。不对自然占据数或特征值做人工裁剪。
这不是略去投影项，也不影响 PF 优化或 Slater LC/CO 测量。详见
`README_PF_CONDITIONAL_RDM_RESEARCH.md` 和独立精确 Fock 检验。

沿用上面的 shard 提交命令，增加以下环境变量（合并脚本不变）：
```bash
PAIR_ESTIMATOR=conditional_psd PAIR_REMOVALS=1 RHO_REMOVALS=1
CONDITIONAL_DENSITY_DIAGONAL=psd
```
默认仍然是旧 local estimator；不同 estimator 不能混合为同一测量的 shards。
可使用 `PAIR_REMOVALS=2` 或 `RHO_REMOVALS=2` 把每帧多个独立条件外积
取平均，通常增加 CPU；建议通过固定模式误差和 cost 选择，而非追求最大的
样本内特征值。已有 144-site、Nf=44、完整96-image signed LC 与48-image CO
两个冻结态的512 samples/32 chains配对比较：pair+rho kernel CPU
342.2→89.0s、161.49→43.25s（3.84/3.73倍），固定模式配对误差为
−0.0882±0.0645、−0.0635±0.0615（分别1.37、1.03个标准误），
不是物理超导值的最终收敛结果。完整 pair/RDM 的72-site 128 samples、
8 chains、2 shards、2 removals、32 samples/chunk 暂停续算与相同 RNG
连续计算在 pair/rho/spatial、逐帧 source IDs 上逐位一致，合并同样通过。

可通过独立 discovery mode 比较不同 RNG 的冻结态，不重选最大特征值：
```bash
python ed_benchmark/vmc_zeroT/compare_pf_pair_fixed_mode.py --help
```
实际144-site冻结LC的旧 local 二 origin 256 samples / 32 chains
1×1CPU 和 2×1CPU shards，wall180.45→109.55s（1.65倍），
aggregate CPU176.51→189.86s。两布局部分随机流共享；固定 discovery
mode 用另一个独立 shard 的 heldout 链比较，m²差−.001915±.002871，
远距差−.000231±.001130。不能拿两次各自最大谱值直接判断 SC。

### 完整一步的线程数对照

对同一个冻结的144-site strict LC候选，Nf=44、8192 samples、
32 chains、sweep=124、96个完整投影 image，同一初始参数和随机流：
| 每任务CPU | Slater wall (s) | Slater CPU (s) | PF wall (s) | PF CPU (s) |
|---:|---:|---:|---:|---:|
| 1 | 386.10 | 235.63 | 524.89 | 511.25 |
| 2 | 255.37 | 229.83 | 252.90 | 480.46 |
| 3 | 152.29 | 236.57 | 183.62 | 502.49 |

所有线程数比较的采样末构型逐位一致，参数更新相对偏差仅≤3.6e−9
(Slater) /≤2.3e−11 (PF)。wall 受共享机器负载影响，CPU work 是
实际进程所消耗的核秒。这个表不是超算的排队耗时保证；推荐仍然先采用
每任务3核与 SR_BLAS_THREADS=3，而不是默认提高到6核。
上述实测记录在云工作目录恢复前已核对；原始逐步 JSON 暂未恢复，
因此这里保留汇总而不伪造原始文件。

### 独立恢复验证：条件 RDM 的样本效率

在不同随机流的独立1024 projected samples、32条新链上，仅复测先前
256样本发现的固定 K′ 模式（没有重新选最大特征值）。仓库跟踪的144-site
Nf=44 lc_opposite **短训练** PF冻结态，Q=(0,1/2),lg_A1，48物理像经
严格周期商化为24计算像：
| estimator | pair+rho CPU (s) | 固定模式 λ | paired Δ vs old |
|---|---:|---:|---:|
| 旧2 origins | 178.795 | .337087±.029250 | — |
| 条件1 pair removal | 48.390 | .340625±.011667 | +.003538±.032680 |
| 条件2 pair removals | 79.533 | .339133±.008050 | +.002046±.030161 |

共同 sampler 19.553核秒。测量 kernel 加速3.69/2.25倍；由同一固定
模式方差和核秒估计同SE总CPU效率18.35/26.43倍，独立链bootstrap
95%区间[7.79,39.30]/[10.63,56.83]，不是整个训练速度或未来保证。
远距相关仍与零的距离很小，不据此宣称SC。pair mode/far不受一体对角
替换影响；上面独立 benchmark 的 n(k)/Wick/vertex 采用直接密度对角，
要复现这部分口径需设 CONDITIONAL_DENSITY_DIAGONAL=direct；纯PSD
仍是不同的无偏一体估计方式，不能直接套用该口径的误差比例。
两次 pair removals可选提升固定模式精度，但一对随机source重复率仅2.25%，
不值得增加复杂的去重内核。强烈建议先确定竞争态，正式大样本独立复测再
比较 LC/CO/pair correlations；本次为短训练冻结态的 estimator 验证。

288-site Nf=104 (electron doped，非此前Nf=88)、短训练 PF pf_dplus
Q=(5/6,1/3) lg_A1，96物理→24计算 images，256 samples/32 chains，
pair/rho CPU109.331→47.937/61.376s，固定mode paired Δ
−.02083±.08143/−.03836±.07517，预计同SE包括采样5.06/11.49倍，
误差区间仍宽，不做物理SC判断。完全可复现的测试与独立bootstrap
见 `reference_results/pf_conditional_psd_20261231_pm/recovery`。

### 可选固定阻尼 SR 参数空间行预条件器

`SR_PARAMETER_ROW_RANK=64`（或仅 raw 的
`RAW_SR_PARAMETER_ROW_RANK=64`）是新可选加速，默认0保持旧行为。
若原 solver 已选 sample-space 或小规模直接解，不改变该路线；在需要
parameter-space CG 时，选择64个高范数真实 Jacobian 行。预条件器
$$P=R^T R+\mathrm{diag}(S_{ii}-(R^TR)_{ii}+\lambda)$$
CG 的实际
矩阵仍为完整 $S+\lambda I$。使用指定阻尼，全精度矩阵向量积和
独立原方程残差验证；内存不足/未收敛时先回到原请求阻尼的旧solver，
才允许原来的显式自适应阻尼。不会缩小变分空间，不改对称性投影、
训练样本或随机流。开启后旧训练配置 hash 可能不同，建议新 OUT_ROOT。
要求新脚本或旧复制的 sh 补传 `--sr-parameter-row-rank`，raw-only
则补传 `--raw-sr-parameter-row-rank`。

实际在仓库已有144-site Nf44、12步预训练 LC PF raw 72-periodic
冻结测试态，32 chains、sweep124、3 CPU，每项一个完整 SR update：
| samples | 旧 CPU (s) | row64 CPU (s) | 旧 CG / row64 CG | λ实际旧/新 |
|---:|---:|---:|---:|---:|
| 4096 | 38.064 | 仍走样本空间 | 264 / — | .05 / — |
| 8192 | 121.421 | 93.164 | 623 / 301 | .5 / .05 |
| 16384 | 158.783 | 118.079 | 332 / 205 | .05 / .05 |

相同初始参数与 RNG 下，8192、16384 measured 原能量及末构型相同，
16384更新后的重权能量差仅1.02e−10 t/site；8192旧solver触发加大阻尼，
新solver准确解原请求阻尼，不能强行要求更新参数相同。从同一个8192
Jacobian独立比较旧自适应、强制sample64、row64及完整compact direct，
solver CPU 83.97 / 51.01 / 43.82 / 52.88秒；新row64原方程残差9.67e−7，
直接 Cholesky 2.73e−15。原始0.05阻尼没有被拟合掉。
整步CPU改善1.30/1.34倍；共享机器 wall 随负载变化（旧41.71/55.19s，
新49.82/56.98s），不承诺固定 wall 加速。不要用这个短训练测试态判断物理基态。

同样在独立新短训练的144-site Nf44 **full-space Slater** raw，
8192 samples，32 chains/sweep124/3CPU，固定λ=.05：
旧→row64 整步 CPU45.86→35.95s（1.28倍），wall17.89→14.20s，
SR7.72→4.88s，CG109→68；原采样 E 及末构型完全相同，更新后重权
能量差3.02e−10 t/site。根据密集矩阵的独立精确测试，PfDesign、
RealTRDesign 和普通 real Jacobian 的选行、原方程方向和 memory guard
全部通过。该可选功能是训练加速，不是仅测量加速。

补充：同一144-site短训练 PF LC，明确投影 Q=(0,1/2),lg_A1，48物理像
经精确商化到24计算像，8192样本/32链/124 sweep/3核：
row64 CG209→121，均为固定 .05 原方程残差<1e−6，原能初始与采样末端
完全相同，更新后重权 E 差3.93e−10/site。完整 step CPU258.64→265.48、
wall151.11→195.29（共享机器负载不同），因此这个实际投影步**未表现整步
提速**；该方法只减少 SR 迭代次数，投影态仍主要受导数和候选能量评估支配。

### 直接独立测量脚本（可选条件 PSD；不是训练）

可使用一个已完成 physical PAV/VAP state 的目录，独立提交完整 LC/CO/CDW、
quantum-number 和 pairing 测量，不重复训练：
```bash
STATE=results/.../state OUT=results/.../order_independent \
PAIR_ESTIMATOR=conditional_psd PAIR_REMOVALS=2 RHO_REMOVALS=1 \
ORDER_SAMPLES=16384 CHAINS=32 ORDER_MICRO=124 \
sbatch ed_benchmark/vmc_zeroT/slurm_measure_fullpf_vap_cpu.sh
```
默认仍是旧 local/joint estimator；前面的独立 pair shards 适合超大样本
分并行和续算。普通独立脚本可选 conditional PSD 时，用原来精确 LC/CO
standalone + 已验证条件 RDM 内核；绝不减少 LC/CO 的物理 projector 或
改变归一化。只关心 LC/CO/CDW 可设 PAIR_BASIS=off COMPETITION_ONLY=1
并保持 PAIR_ESTIMATOR=local（无 pairing 测量）。独立真实216-site Nf66、
Γ/none/36 images、16 samples/4chains 旧 joint 与条件2 removals使用相同
采样流的两次验证，所有密度、电流、赝自旋、CO structure、edge rho 等数组
最大差3.38e−16，n(k)求和=66；小样本只验证功能与原关联测量完全一致，
不作为216-site物理基态结论。

最终独立288 Nf104 1024 samples / 32个全新 heldout chains、上一个256
pool固定 mode q=(2/3,5/12)：old pair/rho CPU509.04→conditional1
220.76、conditional2 265.52（测量2.31/1.92倍）；共同采样101.56核秒。
固定 λ=.34146±.03910→.31025±.01007/.29618±.00703，配对差
−.03121±.03985/−.04528±.03893（均≤1.2σ）。两新 estimator 的配对
差−.01407，bootstrap [−.02588,−.00185]，有限抽样约2σ波动；
严格无偏性独立Fock检验仍通过，不宣称有限样本逐数相同。
等SE总CPU效率估计28.57/51.54倍（旧 estimator 该固定 mode 的噪声较大），
95% bootstrap [10.05,69.52]/[19.80,108.81]，并非整个 VMC/泛化的耗时倍率。
原始pair trace的涨落已由逐链旧随机origin占据键计数重构至8.53e−14。
另外从保存的链块重算，纯PSD与direct density diagonal下的**总 n(k) 与
far vertex**差<1e−16，但能带分辨占据及短距Wick不保证；有限样本
natural occupation 可大于1，不作人为clip。详见 recovery 目录的中文
总结、bootstrap、独立 trace 和 pure PSD 检查及重现命令。

同一个完整投影144/24-image的8192实际 Jacobian，固定λ=.05精确 solver
CPU：旧23.20 s，row32 18.97，row64 18.60，row128 13.94（1.25/1.67倍
对于64/128），CG209→135/121/110，全部原方程残差<1e−6，参数推进方向
相对差≤2.4e−5（原方程容差1e−6、病态metric导致方向误差放大，故仍检验
原方程残差而非要求逐位同方向）。这证实SR单独提速，但完整VAP的
投影采样/导数/候选能量占主导。可在固定参考 checkpoint 测试 row128，
暂不改默认rank=0。上述实际 CPU与误差可从
`reference_results/vmc_20261231_pm/sr_projected144_8192.json` 复核。

288-site补验证：仓库跟踪的Nf=104电子掺杂、12步短训练PF raw periodic
测试态（不是Nf=88 LC物理点），12288 samples/32chains/124 sweep/3CPU，
两次都使用相同 mapped SR scratch。旧→row64 完整CPU494.84→381.63s
（1.30倍），wall173.26→131.87s（1.31倍），SR85.65→55.36s，
CG671→441；旧请求.05而固定阻尼残差7.79e−5后自动加至.5，新保持
.05、残差9.72e−7。采样E与末构型hash完全相同。不同阻尼的更新
不要求相同。在当前共享约10GiB机器同时运行其他任务时，未经映射的
288/16384测试曾被系统杀死（内存高峰），不能用作耗时结论。
大系统可在超算上用已有 SR_SCRATCH_DIR（指定已存在的本地 scratch
目录）减少 SR Jacobian 的进程常驻内存，不改变数学求解。

### 本轮新任务的简洁推荐（144-site、Nf=44示例）

先用 PLAN_ONLY=1 核对 seed roster。以下两个入口都可实际列出
0–35号（8 preset+28 TR-distinct signed随机扇区）；针对新运行，不要
把旧 mixed roster 的 OUT_ROOT 混入。将 V、steps、samples 环境变量按
自己的原设定传给 sbatch。新路径只关注 LC/CO/CDW，配对后处理选低能
候选再做，并不移除 PF 波函数中的配对参量。
```bash
git pull
mkdir -p logs
# PF：gauge-aware 初值及筛查，raw 参数空间预条件器可选
L1=2 L2=1 NF=44 GAUGE_SECTORS=1 IRREP_START_TRIALS=16 \
RAW_SR_PARAMETER_ROW_RANK=64 SECTOR_SCREEN_METHOD=commuted-guarded \
SECTOR_BUDGET=2 BASIS=off INTERMEDIATE_BASIS=off ORDER_COMPETITION_ONLY=1 \
OUT_ROOT=results/pf_signed144_new AUTO_SCAN=0 \
sbatch --array=0-35 ed_benchmark/vmc_zeroT/slurm_periodic72_sector_aware_cpu.sh

# 原生 Slater：不含配对
L1=2 L2=1 NF=44 GAUGE_SECTORS=1 IRREP_START_TRIALS=16 \
RAW_SR_PARAMETER_ROW_RANK=64 SECTOR_SCREEN_METHOD=commuted-guarded \
SECTOR_BUDGET=2 COMPETITION_ONLY=1 OUT_ROOT=results/slater_signed144_new AUTO_SCAN=0 \
sbatch --array=0-35 ed_benchmark/vmc_zeroT/slurm_slater_symmetry_cpu.sh
```
新脚本无强制Γ假定，但 budget=2只是筛选后的两个候选，不证明穷举基态。
正式竞争点可对缺失/接近扇区额外复算或用 budget=0，再以独立大样本能量
和关联测量作判断。上述两个 PLAN_ONLY 已实测列出预期36个条目。

SR_PARAMETER_ROW_RANK 的可选传递也覆盖已冻结扇区的
slurm_fullpf_sector_search_cpu.sh、slurm_continue_vmc_sector_cpu.sh、
slurm_gauge_vmc_sector_cpu.sh、slurm_refine_vmc_competitor_cpu.sh 和
slurm_promote_slater_to_pf_cpu.sh。为0时旧任务 settings hash 保持不变。
真实216-site/66粒子已投影Γ的V=4→3.9一小步 smoke 验证，参数
row rank=64从外层 continuation options 原样进入内层 VAP config，
且物理投影保持36 images、步骤成功；这是16样本功能检验，不是
物理结果或 row64 性能检验。

再次在无大规模并发内存压力时完成同一个288-site/Nf104短训练raw的
16384 samples **mapped scratch** 匹配复算：3 CPUs/32 chains/124 sweep，
旧→row64 完整CPU664.13→572.84s（1.16倍）、wall229.36→204.63s
（1.12倍），SR127.76→80.27s（1.59倍）、CG601→355。旧指定.05
固定残差8.48e−6后加阻尼到.5；row64固定.05、残差9.20e−7。原采样E及末
构型hash完全相同，更新后不同阻尼的重权能量不要求相同。代码里
mapped scratch 是已有精确存储路线，比较两方法均采用同一设置。
这个更大样本测试现在已经真正跑通，之前共享云机RAM OOM并不是普遍
无法计算的结论；短训练测试态依旧不用于物理相判定。
