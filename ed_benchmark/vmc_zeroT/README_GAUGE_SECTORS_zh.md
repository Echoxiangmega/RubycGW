# t1=-t2 的规范补偿空间对称性（偶数 Nf）

原来的平移 + 普通点群扇区仍是合法的变分空间划分；但对于带符号的
Ruby 跃迁，部分交换 A/B 三角形的空间操作需要附加一个轨道规范变换才
与哈密顿量对易。对固定偶数 Nf，使用
`U_g |X> = sign(g,X) (-1)^(sum_{i in X} mask_g(i)) |gX>`，
其中 mask 为规范补偿的站点集合。对所有跃迁和相互作用边逐一验证，
再按真实动量小群构造投影；签名在 Fock 空间中包含费米重排符号。
全局负号在偶数 Nf 恒为 +1，因而可用普通单值小群表示；
奇数 Nf 需要双群，当前拒绝该模式而不错误投影。普通模式仍支持奇数 Nf。

t1/t=-0.5, t2/t=+0.5 的 72/144/288 几何：普通点群分别 D3/Cs/D3，
规范补偿的群分别 D6/D2/D6。下面是时间反演非等价的 (Q, 小群投影标签)
数，不是全部空间群的不可约表示维数之和。二维表示的两个分量不重复优化。

| Ns | Nf (n=11/36) | 普通 | 规范补偿 | 新默认种子总数（8 preset） |
|---:|---:|---:|---:|---:|
|72|22|18|27|35|
|144|44|21|28|36|
|288|88|45|57|65|

规范补偿的标签为 sg_A1, sg_A2, sg_B1, sg_B2, sg_E1, sg_E2 或 sg_m*
（依 Q 的小群而定）；没有新增规范操作的 Q 可保留 lg_* 标签。
普通与规范扇区同一 Q 的标签不可直接当成同一物理投影。
对于其他 t1,t2，脚本按实际群枚举，而不是强加 D6/D2。
使用 RANDOM_SEEDS=-1 和 PLAN_ONLY=1 查看实际任务数。

## 新的 Slater 扫描（不含配对）
```bash
mkdir -p logs
L1=2 L2=1 NF=44 GAUGE_SECTORS=1 IRREP_START_TRIALS=64 PLAN_ONLY=1 \
  bash ed_benchmark/vmc_zeroT/slurm_slater_symmetry_cpu.sh
L1=2 L2=1 NF=44 GAUGE_SECTORS=1 IRREP_START_TRIALS=64 \
  OUT_ROOT=results/slater_signed144 V_VALUES="3.9 3.6" \
  sbatch --array=0-35 ed_benchmark/vmc_zeroT/slurm_slater_symmetry_cpu.sh
```
可另设 RAW_CHART=bloch72 采用兼容的 72-site Bloch chart + full release；
默认 full-space。IRREP_START_TRIALS 搜索精确总动量的 determinant
初值的目标小群权重，达到阈值后停；这不是保证所有初始波函数都为纯 irrep，
权重小的候选也保留并显式优化。72/144/288 的随机 roster 各覆盖全部非等价
标签，而两个候选的优化预算仍不代表穷举。旧 raw 导入不赋予虚假的新种子标签。

## PF 新运行
```bash
L1=2 L2=1 NF=44 GAUGE_SECTORS=1 BASIS=off INTERMEDIATE_BASIS=off \
  ORDER_COMPETITION_ONLY=1 IRREP_START_TRIALS=64 PLAN_ONLY=1 \
  bash ed_benchmark/vmc_zeroT/slurm_periodic72_sector_aware_cpu.sh
L1=2 L2=1 NF=44 GAUGE_SECTORS=1 BASIS=off INTERMEDIATE_BASIS=off \
  ORDER_COMPETITION_ONLY=1 IRREP_START_TRIALS=64 \
  OUT_ROOT=results/pf_signed144 V_VALUES="3.9 3.6" \
  sbatch --array=0-35 ed_benchmark/vmc_zeroT/slurm_periodic72_sector_aware_cpu.sh
```
上述 BASIS=off ORDER_COMPETITION_ONLY=1 仅省略昂贵的 pair/bond 测量，
与 PF 的变分参数和投影无关。完整 signed 模式也支持精确跨三角形 hopping、
一体密度矩阵和两体配对关联，算符变换包含其起止站点的规范奇偶差。
若需 PF 配对分析，设 BASIS=ab（或 extended）；INTERMEDIATE_BASIS=off
 ORDER_COMPETITION_ONLY=1 仍可减少中间阶段的测量量。Slater 不论设置均无
配对参数及配对测量；GAUGE_SECTORS=1 时默认 COMPETITION_ONLY=1，
若希望额外的 bond/pseudospin maps 可显式 COMPETITION_ONLY=0。

## 已完成 raw / 单一竞争态的继续计算
可用 `run_fullpf_sector_search.py --raw-root ROOT --write-plan plan.json --gauge-sectors`
为已有 PF raw 重新构造 signed 筛选计划，结果写在独立 gauge_sector_search 目录；
如果通过 Slurm 运行，使用 GAUGE_SECTORS=1、BASIS=off、ORDER_COMPETITION_ONLY=1
及新的 plan，查看其 --help / slurm_fullpf_sector_search_cpu.sh。
已有任意 Slater 或 PF checkpoint 可继续一个具体 signed irrep（保留兼容 chart，
或 RELEASE_CHART=1 解除 chart），例如：

```bash
SOURCE_RUN=results/old_run/state OUT_ROOT=results/signed_B1 \
 MOMENTUM=0,1/2 POINT=sg_B1 STEPS=60 TR=0 \
 sbatch ed_benchmark/vmc_zeroT/slurm_gauge_vmc_sector_cpu.sh
```

独立能量确认沿用 remeasure_vmc_competitors.py；orders 子命令可用
--competition-only 精确测量非局域 LC/CO/CDW，也可不加此参数获取完整非配对 maps。
PF 完整 SC 测量沿用 measure_fullpf_vap.py --basis ab/extended。quantum_numbers 检查实际 Fock 签名而不是仅打印标签，
自共轭 TR 在选定实/虚投影优化，非自共轭保留复态。

## 验证与现有数据的意义
`test_fullpf_gauge_symmetry.py` 检验 18/24-site 两粒子全 Fock 空间的
哈密顿量对易、投影完备、正交与普通/规范投影兼容；
`test_gauge_vmc_kernels.py` 对照逐 Fock 配置的 Slater/PF 振幅、
局域能量、导数、含节点的关联、TR 和采样；普通投影回归测试同时通过。
`audit_vmc_gauge_sectors.py` 用同一 raw 样本池筛选两种群。
144-site/44 粒子 V=4 的 LC raw 普通 Q=(0,1/2), lg_A1 权重约 0.935，
进一步分为 signed sg_B1 约 0.482 与 sg_A1 约 0.453。
因此仅普通点群恢复可遗漏细分量子数；先前的普通扇区能量仍为有效
变分上界，但不能据此断言哪一个 signed 扇区为最低。
不同 trial、有限 MC 样本、有限优化步数仍需要独立精确能量复核。


### Signed 全关联验证

`test_gauge_vmc_full_orders.py` 从两粒子 Fock 空间独立构造投影后振幅和
一体/二体算符作用；特意选取 非零 AB→AA/BB（规范奇偶改变）配对矩阵元，
检验 signed complex/real TR 及含 528 个 intrinsic image nodes 的情况。
独立 pair / rho 估计与 joint 路径匹配；Slater native bond 全关联与 PF
determinant embedding 匹配。不能简单沿用普通投影下的 Hopping 比值，
必须同时乘以目标与根配置的规范符号比。

普通/规范分支的严格关系也可由 `audit_vmc_gauge_sectors.py` 自动求出：
对 72/144/288 的每个普通 (Q,irrep)，比较实际置换及规范掩码的群代数
系数，识别哪些 signed 投影的和等于该普通投影。当前几何下所有普通投影
均可表示为这些 signed 投影的和，群代数残差 <3.5e-17。
同一 raw 样本池逐配置验证权重及能量分子恒等式，输出
ordinary_signed_decomposition 和 signed 子分支之间的同池独立链
delete-one jackknife 能差（保留两者的统计协方差）。
144-site V=4 Slater raw LC 的新 1024 样本复核中，sg_A1、sg_B1 权重
0.4667 和 0.4762，母扇区恒等式权重残差 <4.6e-16、能量分子残差
<1.8e-16；PAV 能差 −0.000488±0.000837 t/site，不能区分。

### LC 对称性恢复后的双态矩阵元

有限系统的对称性本征态中 LC 的一阶期望可以为零。进一步计算
$\langle A|L_-|B\rangle$，其中
$L_\pm=(\sum_A J_A\pm\sum_B J_B)/(N_\triangle |t|/\sqrt3)$
且 $J$ 为每三角形三条键平均流，归一化与 q=0 competition_structure
完全一致。144-site signed C2 下 L_- 为奇，L_+ 为偶；普通 mirror m60
下 L_- 为偶，L_+ 为奇。这可由实际一体算符矩阵逐项检验，不依赖
假定的点群标签。sg_A1 和 sg_B1 的 LC opposite 非对角元允许、LC same
非对角元禁止。两个独立固定态通过双分布的 bridge normalization 在同一
混合样本中测量矩阵元，两种 Hermitian 形式平均、链 jackknife 给误差。
投影节点计算实际算符作用，不将零振幅乘以无穷局域值；相位任意，模不变。
同时输出 q=0 CO even/odd 两分量和 CDW 轨道密度矩阵元。
```bash
SOURCE_A=results/signed_A1/state SOURCE_B=results/signed_B1/state \
  OUT_ROOT=results/lc_doublet EVAL_SAMPLES=8192 \
  sbatch ed_benchmark/vmc_zeroT/slurm_remeasure_vmc_lc_transition_cpu.sh
```
小 Fock 空间直接检验 Slater/PF 不同扇区的矩阵元（包括 264/252 个投影
节点、非零 LC 0.102062i），最大差 <7e-17。

实际 144-site, 44 粒子, V=4 两个已独立优化 16 步的 signed Slater
complex LC 态，8192 独立能量样本分别为 −0.3526298±0.000201、
−0.3525730±0.000177 t/site，能差未分辨。独立双分布 4096 samples/态的
energy bridge 同样未分辨 Δ(B1−A1)=+0.0002405±0.0003080。
混合矩阵元独立 4096 samples/态测得
|<A1|L_-|B1>|=0.63125±0.00178，平方 0.39848±0.00225；
|<A1|L_+|B1>| 约 0.00009，与 0 一致。
两者总 q=0 LC opposite structure factors 分别 0.42626±0.01181 与
0.40247±0.00770；矩阵元平方约占这两者的 93.5% 和 99.0%（不能拿它与
已扣局域项的 intertriangle 数值作严格 sum rule）。这支持存在一对
LC opposite 对称恢复竞争态，但不是热力学极限长程序、全局基态或
SC 序的证明。分开 direct/reverse 的有限抽样值连同误差和相位都存档。

### TR 实分量的相位不能跨 signed 扇区固定

对 self-conjugate 的空间投影，若系数可取实，Re(e^{iφ}Pψ) 与
其正交实分量可以作为不同的初始态；它们不是两个独立的 TR 量子数。
在 144-site LC 成熟 PF checkpoint 同一底层参数上，直接投影
Q=(0,1/2) 的 A1/B1，再用独立 2048 samples/sector 的复态池计算
实/虚两分量的广义 Rayleigh 商：

| signed sector | φ=0 权重 / PAV E/site | φ=π/2 权重 / PAV E/site |
|---|---|---|
| sg_A1 | 0.02766 / −0.347656 | 0.97234 / −0.353853 |
| sg_B1 | 0.97119 / −0.354010 | 0.02881 / −0.345444 |

最优实分量相位分别约 1.720 和 0.153；这对 A1、B1 恰好互补。
Slater 独立 complex VAP 也有相同现象：A1 的 π/2 权重 98.79%，
B1 的 0 权重 98.74%。若对所有 signed 扇区直接强制 φ=0，有限步
VAP 将非常容易造成虚假的 A1/B1 能量排序。
可独立用 `audit_vmc_real_phase.py SOURCE --momentum 0,1/2 --point sg_A1 --output phase.json`
检查任意已存的波函数。对于非 self-conjugate Q/irrep，TR 将其变到
不同共轭 sector，不能强制取实。

PF 兼容受限 VAP 默认仍是两次 phase PAV 后训练较优的一个，
`TR_PHASE_BUDGET=2` 可让两个 real phases 从**同一个复态 checkpoint**
分别独立 VAP，之后对实际较低实态做 full-space release；两条
轨迹分别保存真实的源参数哈希。若 `OPTIMAL_TR_PHASE=1` 同时设置，
则训练最优相位及其正交实分量。Slater 默认本来训练两个实分量，
在使用最优相位选项时也可用 TR_PHASE_BUDGET=2 恢复双分量训练。
旧参数默认不变，改变分支数建议新的 OUT_ROOT，或从已有 raw 启动。
增加一条 TR VAP 不是精度免费的加速；适合关键竞争 sectors。

新增严格输出 `strict_full_symmetry_winners.csv` /
`strict_full_symmetry_per_seed.csv` / `strict_full_symmetry_vs_V.png`，
分别列出实际完成全适用空间/TR 恢复的最低测量值。self-conjugate
sector 必须有真实的 TR 投影 checkpoint；非 self-conjugate 取实际
复态及其等能的 TR 共轭伙伴。普通 lowest/final/best 文件仍保存全部
实际观察的变分上界，如复态有限步优化比 real 更低，不把它假称
为已恢复 TR，也不删除它。没有完成实分量时标为 unresolved_real_TR。
72-site signed PF 两 phase / release 实际 smoke 中，复态比 real
低，strict CSV 正确选择了最低 real；两条实际参数祖先轨迹校验无误。

### LC 双态诊断的独立重复

不同随机流 8192 samples/态重复：|<A1|L_-|B1>|²=0.39696±0.00135，
与前一次 0.39848±0.00225 一致，LC same 仍与 0 相符。
同一归一化下 CO even 矢量模²=(1.56±3.91)×10^-6；
CO odd=(7.35±3.10)×10^-6；CDW odd=(0.010±0.092)×10^-6。
LC opposite 转变在这一对有限签名态中占绝对优势，非对角元比只看
恢复对称性后的每态一阶电流更有意义。两个 Hermitian 方向的
实部差约 0.01157±0.01168，与统计误差相符。它并不排除其他 seed/
扇区拥有更低能量或不同序，也不替代尺寸标度。

上述相位差并非只是初始 PAV 的形式现象。在完全相同的 144-site
PF 底层参数、同一物理模型和 12步 ×2048 train、独立8192 eval 的
实际固定扇区优化中：

| signed sector / real phase | E/site (t) | 非局域 LC opposite | 非局域 CO full |
|---|---:|---:|---:|
| A1 / 0 | −0.350041 ± 0.000435 | 0.3569 | 0.0294 |
| A1 / π/2 | −0.353427 ± 0.000218 | 0.3874 | 0.0278 |
| B1 / 0 | −0.353736 ± 0.000210 | 0.4058 | 0.0224 |

A1 改正初始 real phase 后降低 0.003386±0.000486 t/site（近7倍合并
标准误）；B1 与正确 A1 的能差仅 −0.000309±0.000302 t/site，
无法统计分辨。因此不能用固定 φ=0 的 A1 能量判定另一 signed
sector 必然为基态。两者的时间反演和 signed C2 quantum residual
检查均保留于参考数据。这也不排除尚未充分优化的非 LC seeds。

同一诊断还对 **实际 fully TR-restored PF** 的正确 A1(π/2)/B1(0)
竞争态完成 2048 samples/态的独立混合测量。LC opposite 矩阵元纯虚
（实部仅约 10^-18，符合 TR-odd 算符在实态间的选择规则），
|<A1|L_-|B1>|=0.62262±0.00262，平方 0.38766±0.00326。
两态总 Gamma LC opposite 分别 0.40563±0.01145、0.42375±0.01595；
非对角元贡献约95.6%和91.5%。LC same 平方约2.2×10^-8，
CO even/odd 矢量模²约8.5×10^-5/1.3×10^-5（相对 LC 的贡献均很小），
CDW odd 约1.5×10^-7。这与 Slater 的有限尺寸双态结果相互支持。

对上述两个 **实** signed PF trial 态，因不同 central signed irrep，其
正交关系严格成立且 H 的非对角元恰为零。若相位约定使 LC matrix
element 为 iM，则归一化相对 ±i 的线性组合（并非单个新优化 PF）
具有相反的均匀 LC opposite 期望 ±M，仍保持同一 Q=(0,1/2)，
破坏 signed C2 与 spinless TR。中心数值 M≈0.623，两个组合的
能量相同，恰为两试探态能量平均 −0.353581 t/site；相对较低母态
的名义成本 0.000155±0.000151 t/site（按独立母态能量误差估算，
若协方差非零需相应修正）。这在有限系统直接说明了恢复对称性
如何隐藏一阶 LC 期望。不是已分辨的能隙、低能谱证明或确切基态，
也不等同于单一 PF trial family；脚本对不同实 central irrep 才输出
real_doublet_variational_span。


### 144-site native Slater, 两个实 TR 分量的实际优化

同 V/t=4、Nf=44、Q=(0,1/2) 的 sg_A1、sg_B1 复态，每个相位
独立 8 步、2048 train、8192 eval、2048 order。A1 phase0/pi2 能量
−0.352386(195)/−0.353199(237)，B1 phase0/pi2 为
−0.352807(168)/−0.352752(239)。A1 好相位优于坏相位约2.65 σ；
A1 与 B1 好相位差仅1.35 σ。LC opposite intertriangle 分别为
.37745/.39371/.38228/.38620；原始普通与 signed 结果不能混为
同一个量子数。实 TR、平移及 signed C2 overlap residual 都在数值
精度内。完整原始数值在 `reference_results/gauge_symmetry_20261231/slater_real_phase_vap144.json`。


两正确实相位 Slater 母态的混合矩阵元核验（4096 samples/state，
独立链）给出纯虚 LC opposite i 0.634991±0.002104，
模² 0.403214±0.002672。各态总结构因子 .412132±.013709 与
.400426±.010358，因此与该双态近饱和一致。LC same、CO、CDW
非对角元远小；两个相反手性相对 ±i 组合的能量均为 -0.353003，
相对低能母态成本 .000196±.000145（独立误差近似）。这是有限
尺寸二态变分结果，不是谱隙或热力学长程序证明。
数值见 slater_real_lc_transition144.json。


同一实 Slater 双态另做4096 samples/state bridge energy comparison：
独立 E_B−E_A=+0.000062±0.000489，bridge=−0.000155±0.000282，
概率 overlap .5002，SE 改善1.73倍，但仍不能分辨排序；见
`slater_real_lc_bridge144.json`。
