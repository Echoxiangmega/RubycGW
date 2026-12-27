# Ruby 全空间 Pfaffian VMC

[216 和 288 格点可继续训练的末态、整步速度和独立复测](reference_results/fullpf_speed/README.md) 含两种 11/36 初值、13/36 的 Γ 精修、费米壳和固定配对模式。投影阶段的选项与超算脚本见[对称性恢复说明](README_FULLPF_VAP_zh.md)。

入口为 `ed_benchmark/vmc_zeroT/run_fullpf_only_vscan.py`。以下命令从仓库根目录执行。模型为无自旋费米子，三角形内有密度相互作用，固定偶数粒子数，物理边界为 PBC。支持原胞坐标和倾斜环面，保留原有的四段学习率日程、续算与独立末态测量。

[性能数据和验证记录](reference_results/fullpf_unrestricted/README.md) 包含 216 和 288 格点的分项计时、288 格点 8192 样本的精修步、壳层审计及独立重测。见 [13/36 电子掺杂的三分支对照](reference_results/fullpf_unrestricted/README.md#电子掺杂的-96-步与-160-步对照)、[192 步能量及配对复测](reference_results/fullpf_unrestricted/README.md#216-格点继续到-192-步) 和 [能量及配对图](reference_results/fullpf_unrestricted/electron_matched.png)。

快速判断配对时，先在同一模式下比较不同尺寸的 `sc_m2_cv` 和 `sc_far_cv`，再核对 `sc_vertex_far_cv`、不同起点、优化历史与链间误差。若保留多个动量的相干项，使用对应的 `sc_mixed_*` 输出。单个尺寸输出 `finite_size_only`，不直接给超导与否的布尔判定。

## 提交和检查

```bash
python -m pip install numpy scipy matplotlib 'numba>=0.59' threadpoolctl
mkdir -p logs
D=ed_benchmark/vmc_zeroT
# 先检查 216 site, Nf=66 上实际可用的波矢、壳层和 32 个初态
OPENBLAS_NUM_THREADS=1 python "$D/run_fullpf_only_vscan.py" \
    --geometry primitive --L1 6 --L2 6 --filling 11/36 --audit-seeds results/audit216.json
# 只算 V=4。先做两个对照初态和一个有限 Q 配对初态
GEOMETRY=primitive L1=6 L2=6 FILLING=11/36 V_VALUES=4 \
    sbatch --array=3,6,25 "$D/slurm_fullpf_only_cpu.sh"
# 288 site, Nf=88，全 32 分支
GEOMETRY=fullpf72 L1=2 L2=2 FILLING=11/36 V_VALUES=4 \
    sbatch --array=0-31 "$D/slurm_fullpf_only_cpu.sh"
```

| 几何 | L1 × L2 | Ns | Nf，11/36 | Nf，13/36 |
|---|---|---:|---:|---:|
| fullpf72 | 1 × 1 | 72 | 22 | 26 |
| fullpf72 | 2 × 1 | 144 | 44 | 52 |
| primitive | 6 × 6 | 216 | 66 | 78 |
| fullpf72 | 2 × 2 | 288 | 88 | 104 |

`fullpf72`、`ring3`、`primitive` 每个几何单元分别有 72、18、6 个格点。前者 2 × 2 与 ring3 4 × 4 是同一物理环面。144 格点环面的长宽比不同，外推时另作形状对照。脚本沿用旧的默认填充 1/4、t=1、t1=-0.5、t2=+0.5。要用反号组合，显式给出 `T1=0.5 T2=-0.5`。连续扫描可以设 `V_VALUES="4 3.8 3.6"`，默认从大 V 往小 V。不同物理参数、种子方案、扫向和重测应使用可区分的输出目录。已有 settings.json 时脚本默认续算，修改关键参数会报错。

完整波函数保留独立的复反对称矩阵 F，训练坐标数为 Ns(Ns−1) 加上关联因子。默认 Jastrow 和 backflow 仍按几何通道共享，共 15 个实坐标。全波函数没有超胞平移、固定动量、固定每个 k 的占据数或单一配对波矢约束。几何通道共享不等于逐键自由 Jastrow/backflow。288 格点共 82671 个实参数。旧的 periodic72 与 Slater 预训练入口仍然独立。

## 费米面和初态

`RANDOM_KIND=stratified` 时，normal、两种 LC、两种 CO 以及配对参照都从同一套原胞 Bloch 占据数出发。先按能量占据，遇到费米能简并时优先在简并子空间寻找总动量为 Γ 的组合。找不到就保留实际动量。每个 Γ 场在各自 k 内重新选轨道，保持相同的占据数。有限波矢的密度和电流场可以混合 k。可成组更换开壳层填法，检查能量次序的敏感性。

默认 12 个具名种子序号 0–11 依次为 normal、SD、ISD、CO even、CO odd、LC same、LC opposite、三 M 赝自旋、s、d+、dxy、dx2−y2。SD/ISD 需要 K，三 M 需要三个 M 都存在。非兼容几何请用 `PRESET_SEEDS` 指定可用子集并核对数组长度。

| 默认任务编号 | 编号随机初态的内容 |
|---|---|
| 12–14 | K/K′ 相关的面内 CO、LC、总密度 CDW，随机相位、AB 相对号及强度 |
| 15–20 | 三个 M 分别给 CO 与 LC，面内轴不固定 |
| 21 | 靠近费米能的 2p2h，保持总动量并改变壳层分布 |
| 22–23 | 目标总动量 K、K′ 的低代价粒子空穴激发 |
| 24–27 | Γ、K、K′、M 的三方向复 2 × 2 轨道配对源 |
| 28–29 | 包含高能 s 轨道的 3 × 3 源、同子晶格次近邻混合源 |
| 30–31 | 全空间随机轨道、随机虚轨道配对 |

编号随机种子名从 `random_0000` 开始。超过 20 个后继续覆盖这些类型，同时抽取一般允许波矢。实密度场的 ±q 互为共轭。允许的动量满足 Mᵀq 为整数，M 是物理环面的整数矩阵。不允许的目标会在编号随机起点中改为允许波矢并记录替换。若要严格指定，使用具名 `fs_gamma fs_k fs_kprime fs_neutral`，不可实现时报错。相位约定为轨道分量 exp(+2πik·R)。起点分布不能保证遍历所有相或找到全局极小值。

每个独立初始化点保存 `seed_diagnostics.json`。重点看 `reference_n_k`、`n_k`、`bare_band_weights`、`matched_shell`、`determinant_total_k`、`transfer` 与 `virtual_pair_norm`。这些量描述加配对及 jitter 前的行列式分量或明确标注的配对扰动。非零 jitter、配对和后续优化可以混合总动量。V 延续点从前一 V 的末态继续。全扫描的 `filling_diagnostics.json` 给出裸谱壳层缺口和简并数。

配对扰动在全部六条裸能带中进行，每条腿乘上
\(w_n=[1+((\epsilon_n-\mu)/\Omega)^2]^{-1/2}\)，
\(\mu\) 取两个费米边界能量的中点。默认 `PAIR_WINDOW=0.15`，单位同 t，设成 0 可关闭。带间项保留，远离费米面的矩阵元也有非零权重。这个选择只作用于初始化，不能从中提取物理能隙。全空间噪声的尺度由 `RANDOM_AMPLITUDE` 控制。`RANDOM_KIND=mixed` 恢复历史初始化逻辑。

### 开壳层对照

`SHELL_SECTOR=auto` 和 `SHELL_INDEX=0` 默认优先选 Γ，非零索引沿用随机打乱简并能级的做法，可能重复或者改变总动量。要遍历不同的占据向量，请显式指定 `SHELL_SECTOR=gamma`、`k`、`kprime` 或 `any`。程序按各 k 的简并数和总动量递推计数，索引从 0 开始，超出范围直接报错。同一 k 内简并轨道的不同线性组合不单独计数。这里约束的是加入初始场之前的裸行列式，优化中没有这一约束。

在 t=1、t1=−0.5、t2=0.5 下，11/36 和 13/36 的计数相同。下表同时适用于 t1、t2 一起反号的情形。

| 格点 | 全部 n(k) 向量 | Γ | K | K′ |
|---|---:|---:|---:|---:|
| 72 | 3 | 1 | 1 | 1 |
| 216 | 120 | 9 | 3 | 3 |
| 288 | 90 | 6 | 0 | 0 |

计算能级前程序先将用于去重的十位小数动量恢复为分母为原胞数的分数。288 格点的裸费米壳在 11/36 下有 80 个更低的能级，壳内填 8/12。在 13/36 下有 100 个更低的能级，壳内填 4/12。旧版启动日志按十位小数直接求能量，较严格的简并阈值会把两种填充的壳内计数都误报成 4/8。上述壳层起点和末态占据分析已使用恢复后的动量。可在 `filling_diagnostics.json` 中核对 `levels_below_shell`、`occupied_in_shell`、`shell_degeneracy`，并与 `fermi_shells.csv` 对照。

288 格点允许单粒子 K 点，但裸简并壳层无法凑出总动量 K 或 K′。可以用 22、23 号任务或具名 `fs_k`、`fs_kprime` 改变占据，检查 `bare_excitation_energy`，和壳层内填法分开比较。两个粒子两个空穴的搜索每边取最靠近费米能的 32 个单粒子态，编号随机种子找不到可行的激发时会记录 `fallback`。不能用这些起点的能差直接判断基态。

```bash
# 216 格点，逐个核对同一个 Γ 占据向量上的 LC / CO
for s in {0..8}; do
    GEOMETRY=primitive L1=6 L2=6 FILLING=11/36 V_VALUES=4 \
        SHELL_SECTOR=gamma SHELL_INDEX="$s" sbatch --array=3-6 "$D/slurm_fullpf_only_cpu.sh"
done
# 只产生初态数据，不启动训练
OPENBLAS_NUM_THREADS=1 python "$D/run_fullpf_only_vscan.py" \
    --geometry primitive --L1 6 --L2 6 --filling 11/36 \
    --shell-sector gamma --shell-index 1 --random-seeds 0 \
    --seeds normal ps_co_even ps_co_odd lc_same lc_opposite --audit-seeds results/gamma1.json
```

每个审计记录给出 `determinant_kinetic` 和 `determinant_interaction_per_V`。用前者加上 V 乘以后者得到行列式的期望能。后者来自三角形内逐键的 Wick 公式 \(n_i n_j-|\langle c_i^\dagger c_j\rangle|^2\)。配对、jitter、Jastrow 和 backflow 尚未加入。用它核对裸占据与初始场造成的能差。实际能量比较请看独立末态的 `E_per_site`、`E_error/Ns`，并对训练时间、样本数和随机起点做收敛检查。


### 把相同开壳层分配给一组相互竞争的初态

CPU 脚本支持 `SHELL_GRID`。每抽到一个不同的裸占据向量，都会为它完整运行一遍所选的 LC、CO、配对等初态。各扇区独立、无放回抽样。默认 `SHELL_DRAWS=1`，设成 0 枚举该扇区全部占据向量。每个扇区最多取到实际可用的数目。只想从所有允许总动量中抽取时用 `SHELL_GRID=any`，不可与指定扇区混用。壳层抽样用 `GRID_SEED`，与优化和初态随机数分开。不要再同时指定 `SHELL_INDEX` 或 `SHELL_SECTOR`。

```bash
D=ed_benchmark/vmc_zeroT
mkdir -p logs
(
    export GEOMETRY=primitive L1=6 L2=6 FILLING=13/36 V_VALUES=4
    export PRESET_SEEDS="lc_opposite ps_co_even ps_co_odd pair_e_gamma pair_e_k pair_e_kprime"
    export PAIR_BACKGROUND=lc_opposite RANDOM_SEEDS=0
    export SHELL_GRID="gamma k kprime" SHELL_DRAWS=2 GRID_SEED=2026
    PLAN_ONLY=1 bash "$D/slurm_fullpf_only_cpu.sh" > logs/shell_plan.tsv || exit 1
    count=$(wc -l < logs/shell_plan.tsv)
    if (( count > 0 )); then
        sbatch --array="0-$((count-1))" "$D/slurm_fullpf_only_cpu.sh"
    fi
)
```

计划表按列给出数组编号、分支编号、分支名称、壳层扇区、扇区内编号、任务总数。只执行 `PLAN_ONLY=1` 不会训练或提交作业。上例 216 格点有 36 个任务。改用 288 格点时，这个裸费米壳只能实现 Γ，脚本提示跳过 K 和 K′，剩余 12 项，仍包含有限质心动量的配对源。如果一个目标扇区都无法实现，脚本报错。完整枚举前请检查任务数量。在自定义 `OUT_ROOT` 下会追加壳层子目录，防止不同占据相互覆盖。更换模型参数或配对背景时使用独立的输出根目录。已有命令省略 `SHELL_GRID` 时保持原数组映射。

### 分开初态与采样随机数

`RNG_SEED` 仍然控制初始轨道、配对张量和 jitter。添加 `MC_SEED=8801` 后，程序按模型、几何、填充、V、起点、壳层和配对背景生成不同的采样随机数，数组排序和线程数不影响分配。再用 `MC_SEED=8802` 即可重复同一组独立初始化的尝试，保持起始参数相同，改变采样历史。沿 V 续算时，第二点起继承各自的前一末态，起始参数自然可能不同。设置该选项会在根目录下新增 `mc_8801` 一类子目录。旧命令保留原随机序列，不指定该项时具名分支之间可以复用随机数。对能量差合并标准误前应确认评估链相互独立。

在 `summary.json` 中核对 `initial_parameter_sha256`、`training_rng_seed`、`evaluation_rng_seed`、`observables_rng_seed` 和 `E_per_site_chain_error`。后者是独立链均值估算的每格点能量标准误。不要将它当作不同初态间的优化误差。切换采样随机数需启动新作业，不可复用旧检查点。

### 共存与有限动量配对

`PAIR_BACKGROUND` 可选 `normal`、`lc_same`、`lc_opposite`、`ps_co_even`、`ps_co_odd`。可以在相同的壳层占据上先加入 Γ 处的 LC 或 CO 场，再加入同一配对扰动。此选项只影响 `pf_*`、`pair_e_*` 和编号随机的有结构配对源，不改变其他种子或训练自由度。使用默认输出路径时，不同背景的目录会自动分开。自设 `OUT_ROOT` 时请自行区分。

```bash
# 同一随机轨道张量，分别把质心波矢设在 Γ、K、K′、M1、M2、M3
for bg in normal lc_opposite ps_co_even; do
    PAIR_BACKGROUND="$bg" GEOMETRY=primitive L1=6 L2=6 V_VALUES=4 FILLING=11/36 \
        PRESET_SEEDS="pair_e_gamma pair_e_k pair_e_kprime pair_e_m1 pair_e_m2 pair_e_m3" \
        RANDOM_SEEDS=0 sbatch --array=0-5 "$D/slurm_fullpf_only_cpu.sh"
done
```

`RNG_SEED` 改变轨道张量。具名配对源要求目标波矢确实存在。带权重窗口按相同规则作用后再统一范数。这里的 Q 指配对扰动的质心波矢，和 `SHELL_SECTOR` 选择的多粒子总动量不同。初态包含行列式和配对扰动的叠加。结果中的 LC、CO 和配对需要分别测量，不从种子名称判断保留了哪种序。


## 怎样判断配对长程序

粒子数投影后每个有限系统上 \(\langle c_i c_j\rangle=0\)。掺杂后的赝自旋 SU(2) 不能用来删掉配对分量。对有向 AB 键，E 双重态中允许任意复 2 × 2 矩阵，交换完整的轨道与格点指标仍须满足 \(F_{ij}=-F_{ji}\)。在 A 取 W、B 取 Wσy 的对齐基下，反对称分量和三个对称分量都能参与。它们是轨道分解。具体能否混合还要看剩余晶格对称性和有序背景。真实自旋模型需再引入自旋指标。

用原胞 R 的有向物理键算符 \(P_{Ra}=c_i c_j\)。默认 `PAIR_BASIS=ab` 含三个 AB 方向，每个方向 3 × 3 个格点对，共 27 个通道。`extended` 再加入每个原胞 6 条三角形内键与 54 条同子晶格次近邻键，合计 87。程序拒绝小环面上重复的无向键。固定同一基底比较不同尺寸。

\[
C_{ab}(Q)=\frac{1}{N_c}\sum_{R,T} e^{2\pi i Q\cdot(R-T)}
\langle P_{Ra}^\dagger P_{Tb}\rangle,\qquad N_c=N_s/6.
\]

每个样本均匀随机选择 `SC_ORIGINS` 个 T，默认 1，保留每个相对位移和所有允许 Q。先对独立链的前一半求最大本征值，选出 \(Q_*,v_*\)。另一半链计算同一个模式的 \(v_*^\dagger C(Q_*)v_*\)。这样可以避免从噪声里挑最大值再用同一噪声评估。误差来自独立验证链之间，条件是已选定模式。检查不同随机数、训练收敛和模式稳定性，尤其在本征值接近时。对破缺平移的态，各 Q 块给出所选子空间的投影，不含不同 Q 之间的非对角元。

| summary.json 和 pair_order.json | 物理意义 |
|---|---|
| `sc_lambda_max` | 用所有样本搜索得到的最大本征值，有限样本向上偏 |
| `sc_lambda_cv`、`sc_lambda_cv_error` | 独立验证链的本征模式期望值与标准误 |
| `sc_m2_cv`、`sc_m2_cv_error` | 上项除以原胞数，主标度量 |
| `sc_far_cv`、`sc_far_cv_error` | 对同一模式去掉 Q 振荡后，距离 ≥ 0.75 倍最大距离、支撑不重叠的位移平均值和标准误 |
| `sc_q1, sc_q2` | 选出的对质心波矢，原胞倒格矢分数坐标 |
| `sc_mode_weights` | AB 的四个对齐赝自旋分量、高能轨道及 AB 之外的权重 |

`pair_spectrum.csv` 保留所有 Q 的本征值及独立验证结果。`pair_mode.csv` 给出所选复本征矢的格点和方向。`pair_distance.csv` 给出各相对位移的去振荡关联。`momentum_occupation.csv` 按原胞 k 输出末态的一体密度矩阵在裸带上的占据与误差。简并带内应看子空间总和。对角 onsite 项用全部原胞估计，故 ∑ₖ n(k)=Nf 是构造上的和规则。固定方向和轨道投影见 `pair_projections.csv`，其中 s、d±、dxy、dx2−y2 分别搭配四个对齐轨道分量。它们是预先定义的诊断方向，扫描表格后取最大值仍有选择偏差。每条链的矩阵存入 `pair_blocks.npz`。链间误差没有包含优化误差与波矢选择的不确定性。

固定密度、晶格形状、哈密顿量和配对基底，比较多个尺寸。配对长程序要求宏观本征值随原胞数增长，`sc_m2_cv` 趋于正值，且同一模式的远距关联保持非零。普通 Slater 行列式在正交无向键子空间的本征值至多为 1。局部增强、变分 F 非零、有限尺寸本征值超过 1 或某一个远距点显著，均不足以单独宣布超导。零结果只约束测量到的子空间。若要讨论超流刚度，还需独立计算边界扭转响应。判据参考 [Yang, Rev. Mod. Phys. 34, 694 (1962)](https://doi.org/10.1103/RevModPhys.34.694)。

```bash
# 每个参数是一个包含 config.json 和 summary.json 的具体分支目录
python "$D/analyze_fullpf_order.py" "$RUN72" "$RUN216" "$RUN288" --output results/scale.json
# 以下两条分别检验一个共同模式和预先指定的 Γ 配对
python "$D/analyze_fullpf_order.py" "$RUN72" "$RUN216" "$RUN288" --common-mode --output results/common.json
python "$D/analyze_fullpf_order.py" "$RUN72" "$RUN216" "$RUN288" --fixed-q 0 0 --output results/gamma.json
# 已保存的全空间 Pfaffian 可用独立随机数重测，无须重新优化
OPENBLAS_NUM_THREADS=1 python "$D/measure_fullpf_order.py" "$RUN216" \
  --output results/check216 --basis ab --samples 4096 --chains 32 --threads 3
```

单一尺寸始终输出 `finite_size_only`。标度工具在少于三个尺寸、几何不匹配、主波矢变化、与最大尺寸的模式重叠低于 0.7 或缺失远距误差时返回 `inconclusive`。其余情况分别用 1/√Nc 与 1/Nc 修正作加权拟合。两项指标在两种拟合中都超过零两个标准误才标记 `positive_pair_order_trend`，全部与零相容时标记 `compatible_with_zero`。0.7 和两个标准误是筛查选项，缺乏普适性。三个尺寸的外推很脆弱。预先按独立能量和收敛情况选分支，避免按最大配对信号挑样。

`PAIR_SAMPLES=0` 关闭两类配对和伴随的 n(k) 计算。`PAIR_BASIS=off` 只关闭新诊断。`LEGACY_PAIRS=0` 只关闭历史固定投影。旧投影可用于和过去的 s、d、f 图直接对照。新诊断至少需要 4 条链和一个完整采样帧。小尺寸没有互不重叠的远壳时，远距项写为 null。

默认标度比较每个尺寸独立找到的主模式。`--common-mode` 只在各尺寸共同允许的 Q 中搜索，先等权平均每个尺寸发现链的 \(C(Q)\)，再选一个固定的波矢和复本征向量，逐个尺寸在验证链上计算两项指标。`--fixed-q 1/3 1/3` 则把候选配对波矢限定为 K。两种情况下还会报告各自发现的 `discovery_q` 和 `discovery_overlap`，标度结论只针对共同投影。切勿根据验证链结果回头挑选模式或分支。

### 先按能量筛选分支

若有多个能量相近的末态，先单独增加能量测量的样本数。新抽取的等权样本不需重算用于重要性重加权的波函数对数。`--energy-only` 还会跳过关联矩阵、动量占据、Wick 背景及本征分解。下面的 `RUN` 指一个已完成的 `sr` 目录。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python ed_benchmark/vmc_zeroT/measure_fullpf_order.py "$RUN" --energy-only \
    --threads 3 --chains 32 --burn 128 --thin 2 --samples 32768 \
    --rng-seed 951001 --output results/check_energy_k
```

查看 `E_per_site`、`E_per_site_chain_error`、`variance_per_site`、`energy_split_rhat` 和 `energy_ess_estimate`。更换分支时使用不同的随机种子和输出目录。能量比较的误差只描述给定训练末态的抽样精度。此时 `sc_status=not_measured`，不能作为配对为零的证据。若要看配对，需要另行重测并保持物理键基底一致。

### 有限尺寸的正常传播背景

设 \(G_{ki}=\langle c_k^\dagger c_i\rangle\)。对 \(P_{ij}=c_i c_j\) 和 \(P_{kl}^\dagger=c_l^\dagger c_k^\dagger\)，程序同时计算
\[
C_{kl,ij}^{\rm vertex}=\langle P_{kl}^\dagger P_{ij}\rangle
 -(G_{ki}G_{lj}-G_{kj}G_{li}).
\]
这里保留每条验证链在整个物理环面上的 \(G\)。先按格点作直接项和交换项的乘积，再投影到已选模式，这样允许 CDW、LC 或空间不均匀性。不同链的 \(G\) 在同一模式下交叉相乘，去掉同一链的自乘项。误差通过每次删除整条链的 jackknife 得到，保留了两部分之间的协方差。只用两条验证链时可以估计中心值，误差为 null。

- `sc_wick_m2_cv` 和 `sc_wick_far_cv` 分别是正常传播对两个指标的贡献。
- `sc_vertex_m2_cv` 和 `sc_vertex_far_cv` 是扣除后的结果，误差字段带 `_error`。它们可以为负。Slater 行列式的精确结果为零。相互作用可以造成短程非零，仍须看远距及尺寸趋势。
- `pair_distance.csv` 中的 `wick_real` 和 `vertex_real` 给出逐位移的贡献。原始 `pair_blocks.npz` 中的 `spatial` 存放每条链的物理格点单粒子密度矩阵。小样本时这个估计的噪声可能很大。增加样本量或每个样本的原点数，并用独立重测复核。
- 标度脚本以完整两粒子密度矩阵的投影为主，同时报告扣除背景的结果。使用 `--common-mode` 或 `--fixed-q` 时会根据所选的共同模式重新投影背景。旧记录缺少 `spatial` 数据时跳过这部分，可从原参数重测。


### 区分起点遗留的配对信号

对优化前后和不同种子重新测量时，可以只用一个发现集选定模式，把完全相同的 Q 与复向量用于其他状态。以下命令中，`RUN_K` 指加 K 配对源的训练分支，`RUN_LC` 指壳层一致的 LC 对照分支。每个参数都是具体的 `sr` 目录。

```bash
export OPENBLAS_NUM_THREADS=1
for name in k0 k lc0 lc; do
    case "$name" in
        k0) run="$RUN_K"; opts=(--initial); seed=772112 ;;
        k) run="$RUN_K"; opts=(); seed=772111 ;;
        lc0) run="$RUN_LC"; opts=(--initial); seed=772114 ;;
        lc) run="$RUN_LC"; opts=(); seed=772113 ;;
    esac
    python "$D/measure_fullpf_order.py" "$run" "${opts[@]}" --samples 4096 --chains 32 \
        --burn 96 --thin 2 --origins 1 --rng-seed "$seed" --threads 3 --output "results/check_$name"
done
python "$D/project_fullpf_mode.py" "$RUN_K" results/check_{k0,k,lc0,lc} \
    --independent --output results/frozen_mode.json
```

`project_fullpf_mode.py` 使用参考目录内的发现链所选的模式。默认对目标取验证链，可投影回原始训练结果核对。只有对独立采样、使用不同随机数的重测目录才加 `--independent`，这时使用全部目标链。此脚本允许同尺寸多个分支，要求 t、t1、t2、V、填充与算符基匹配，且同一 Q 在目标环面可用。检查初态和优化态的 `m2`、`far`、`sc_vertex_m2_cv`、`sc_vertex_far_cv` 和各自误差。同时检查独立能量，不凭某一个强配对起点保留的信号推断基态。

## 速度和数值核对

288 格点、11/36、8192 样本的[同条件对照](reference_results/fullpf_unrestricted/README.md#288-格点同条件比较三种存储)中，默认紧凑存储平均 67.1 秒，训练峰值 5.30 GiB。若节点有充足内存，可保留默认设置。内存紧时用 `PACKED_SR=1 PACKED_LAYOUT=inverse PACKED_SR_MIN_SAMPLES=8192`，平均 98.7 秒，训练峰值 0.83 GiB。两种方案都是双精度。该开关只影响达到阈值的训练步。测量和其他阶段的内存需要另估。


默认 `PF_ENGINE=fused` 和 `COMPACT_SR=1`。需安装 Numba，用 `summary.json` 中实际的 `pf_engine` 和 `kernel_backend` 确认。NumPy 或直接计算全振幅会退回原采样路径。仅用历史路径可设 `PF_ENGINE=legacy COMPACT_SR=0 RANDOM_KIND=mixed`，历史配对输出仍由 `LEGACY_PAIRS` 控制。条件允许时使用一个进程，每个任务分配三个 CPU，`PF_THREADS=3 BLAS_THREADS=1`。短小的矩阵求逆不适合在多条链中嵌套多线程 BLAS。

- 预先生成各链的随机数，独立执行整条链。每次更新包括 backflow 改变的所有行。累计 32 次接受后重建矩阵，每 8 次接受核对逆矩阵残差，病态矩阵和危险的小比值切换到直接重算。相同初态和随机数下，线程数不改变采样序列。新旧算法的随机数消费顺序不同。
- 旧全构型替换概率是 5%，默认保留。其余提议为均匀选择一个占据轨道和一个空轨道进行交换。两种提议对称。`GLOBAL_PROBABILITY` 必须在 0 和 1 之间，减小它可能降低穿越节点分隔区域的能力。查看 `history.csv` 的 `sampler_*` 列以及 `summary.json` 的 `final_sampler`。比较 `energy_ess_estimate`、`energy_split_rhat` 和独立链误差。能量有效样本数是方差比估计，不能用来代替配对统计或线搜索重加权的 ESS。
- 利用 \(\partial_{\operatorname{Im} F}\log\Psi=i\partial_{\operatorname{Re} F}\log\Psi\) 存储复导数，复 backflow 同理，Jastrow 导数单独按实数存。保留原实数 SR 方程和正则化。设样本数为 M、实参数个数为 p，Python 入口默认当 \(2M<p\) 且 \(2M\le4096\) 时用样本空间 Cholesky。小系统 \(p\le\min(2M,8192)\) 用参数空间 Cholesky。其余情况用检查残差的 CG。可调 `SR_DUAL_MAX_ROWS`。检查 `cg_relative_residual`、`sr_regularization_retries`、`sr_shift_effective`，区分固定正则化与自适应加强。内存预算参数 `MAX_JACOBIAN_MIB` 只限制导数矩阵本身。
- `history.csv` 分开记录 `sampling_seconds`、`local_energy_seconds`、`gradient_seconds`、`direction_seconds` 和 `line_search_seconds`。末态独立采样、历史投影和新配对测量另计。要模拟高统计量重测，可先用 `PAIR_SAMPLES=512` 筛选，再对已选分支用 `measure_fullpf_order.py` 独立重测。新测量目录也能直接参与标度比较。

### 受限内存与本地临时盘

默认导数矩阵驻留内存。可将 `SR_SCRATCH_DIR` 指向计算节点上已存在、有足够空间的本地 SSD 目录，使用匿名临时文件映射，精度仍为 complex128。程序逐步释放映射，目录无需保存中间文件。只有全空间 Pfaffian 的紧凑 MC SR 使用这一选项。在 `history.csv` 查看 `jacobian_storage`。避免 tmpfs 和共享网络文件系统。内存不足时磁盘读写会显著拖慢多轮 CG，映射也无法解决其他工作区的内存不足。使用 `--resume` 切换计算节点时可重新指定临时目录。

| 格点或自旋轨道数 | 8192 样本展开的实导数矩阵 | 紧凑导数矩阵 |
|---:|---:|---:|
| 216 | 5.67 GiB | 2.84 GiB |
| 288 | 10.09 GiB | 5.05 GiB |
| 432 | 22.73 GiB | 11.36 GiB |
| 576 | 40.43 GiB | 20.21 GiB |

前两行包含默认 15 个额外实参数。后两行只估算 F 对应的导数，代表 216、288 格点各带两个自旋轨道时的规模。双轨道压力测试默认固定总粒子数，使用下文的 `--fixed-sz` 可另行固定每个物种的粒子数。尚未实现自旋哈密顿量或自旋配对测量。分配内存时还要加上求解器、测量和运行环境的开销。

### 按构型压缩导数

`PACKED_SR=1` 或 `--packed-sr` 启用适合大样本的可选存储方式。需 Numba、`COMPACT_SR=1`、MC SR 和 `SR_SOLVER=auto` 或 `cg`。启用后使用带残差检查的 CG，仍支持两种正则化。可与 `SR_SCRATCH_DIR` 一起使用。默认关闭，以保留小样本的直接分解求解器。设置 `PACKED_SR_MIN_SAMPLES=8192` 可以只在达到 8192 样本时切换。续算时可更换存储和求解设置。不同求解器内部的数值顺序不同，不能保证后续训练轨迹逐位相同。

```bash
# 288 格点，V=4，空穴掺杂，前三个阶段保留原紧凑存储，最后阶段按构型压缩
GEOMETRY=fullpf72 L1=2 L2=2 FILLING=11/36 V_VALUES=4 \
    PACKED_SR=1 PACKED_SR_MIN_SAMPLES=8192 \
    sbatch --array=0-31 "$D/slurm_fullpf_only_cpu.sh"
```

对于一个构型 X，令 \(A=R_X F R_X^T\)。对上三角复参数的对数导数为 \((R_X^T A^{-T}R_X)_{ij}\)。只要 \(R_X\) 的第 i 或 j 列恒为零，该构型的这一项就为零。程序保留占据格点及 backflow 能触及的全部格点，在这个集合上存完整的上三角导数。计算每一批时对照非零项数，不允许丢失任何非零元素。中心化后原来的零项可能变为非零，因此另存完整均值，在乘向量时精确扣除。不同构型的活跃格点可以不同，F 仍在整个物理环面上优化。

压缩程度取决于占据和 backflow 支撑，在 `history.csv` 里看 `active_F_fraction` 和 `jacobian_bytes`。没有 backflow 时只需保存每个构型上 Nf(Nf−1)/2 个复 F 导数及相关索引。有 backflow 时可明显高于这个值。此开关主要缓解内存压力，压缩索引和间接寻址也会耗时。内存充足时应和默认紧凑版作实际计时比较。

### 限定更新秩与复用根矩阵

对于一次从 i 到 k 的跳跃，除了被移动的粒子，其余粒子对应的 backflow 行只在 i、k 两列发生变化。因此可以将轨道矩阵的变化写成至多秩三的分解。Pfaffian 比值所需的反对称矩阵至多为 6 × 6，所有被影响的邻居都参与计算。未开启 backflow 时，拒绝的提议不必计算完整逆矩阵修正。整构型替换仅在计算接受概率时用 log|det|/2，接受后仍用带符号 Pfaffian 重建。

使用 `PF_ENGINE=fused COMPACT_SR=1` 和自动解析导数时，局域能核直接使用每个构型的逆矩阵和投影写入导数，支持紧凑及按构型压缩两种存储。即使初始 backflow 系数为零也保留它的导数。病态根单独回退到稠密导数。在 `history.csv` 中 `joint_derivatives` 为真时，`local_energy_seconds` 包含构造未中心化的导数，`gradient_seconds` 只含后续的中心化和收缩。请合计两列再与旧版比较。

### 保持三角形相互作用能的提议

`BALANCED_PROBABILITY` 默认为 0。该值和 `GLOBAL_PROBABILITY` 都是无条件提议概率，两者之和必须小于 1，剩余概率留给均匀单粒子跳跃。新选项要求 fused Numba 采样器。对占据 m 个粒子的三角形，先均匀选择一个粒子，再从本三角形空位和所有占据 m−1 个粒子的其他三角形空位中均匀选择终点。跨三角形跳跃后占据数交换，反向移动的可选空位数相等，故提议对称。无可选终点时原地停留。其他两类提议仍可改变相互作用能。

训练及末态数据会分开记录各类提议的接受数。取已有训练目录 `RUN` 进行固定参数比较。建议比较同一物理量的链间标准误、分链 R-hat、单位时间有效样本数和独立种子的一致性。这里的 pairs_per_triangle 表示三角形内的密度对数，不能用于判断超导。

```bash
D=ed_benchmark/vmc_zeroT
python "$D/benchmark_fullpf_mixing.py" "$RUN" --samples 2048 --burn 64 \
    --repeat 2 --threads 3 --output results/proposal_check.json
```

### 局域能和配对测量的稀疏更新

两粒子转移最多改变轨道矩阵两行、四列。以稀疏分解 \(R'=R+UV^T\) 保存它们，令 \(A=RFR^T\)、\(P=FR^T\)、\(G=PA^{-1}\)、\(H=F+GP^T\)。设分解有 r 列，转移的带符号比值为

\[
(-1)^{r(r+1)/2}\operatorname{Pf}
\begin{pmatrix}
U^T A^{-1} U&-(I+V^T G U)^T\\
I+V^T G U& V^T H V
\end{pmatrix}.
\]

程序逐行查找入边，允许非对称 backflow 支撑。保留共享格点和交换槽位的费米符号。Jastrow 用预计算场 \(J(n-\nu)\) 及占据变化的完整二次项。病态根或过小比值走完整重算。这个优化只改变测量代价，不改变配对通道。

### 固定自旋粒子数的采样测试

`fullpf_sectors.py` 以全部上自旋轨道在前、全部下自旋轨道在后的顺序，提供单独守恒两个粒子数的 `sector_draw`。允许种间 backflow、一般复反对称配对和不等的上下自旋粒子数，总粒子数须为偶数。局部跳跃与整构型替换都在指定扇区内。测试包含同一提议的完整重算、偏极化扇区和只有异自旋配对时的行列式符号。以下命令在两个等粒子数扇区做压力测试。

```bash
python ed_benchmark/vmc_zeroT/benchmark_fullpf_orbitals.py --fixed-sz \
    --threads 3 --chains 12 --samples 96 --output results/fixed_spin.json
```

同一文件中的 `sector_local_energy(s, occ, n_up, hopping, density, threads=1, chunk=32)` 可在已有的非零构型上计算守恒各自旋粒子数的局域能。全部索引按先上后下的自旋轨道排列。给定 `hopping=(i,j,t)`，每项只填一次，加入 \(t c_i^\dagger c_j + t^* c_j^\dagger c_i\)。不另加负号。两个自旋的跃迁需要分别提供。给定 `density=(a,b,V)`，每项加入 \(V n_a n_b\)，相同指标可表示单体势。没有默认的 U 或 V。

在上面的命令中另加 `--energy-u 4` 并更换输出路径，可用两份相同的 Ruby 跃迁加 \(U n_{i\uparrow}n_{i\downarrow}\) 做局域能压力测试。这里的 U 是测试设置。小系统用 36 个 Fock 态逐项构造完整矩阵，核对所有构型的局域能，包括复跃迁、跨自旋 backflow 和密度作用。无自旋训练入口仍使用原来的哈密顿量。尚未把自旋模型接入整套 SR 训练或配对诊断。

### 只保存构型逆矩阵的 SR

若 288 格点在精修阶段仍超出内存，可选择 `PACKED_LAYOUT=inverse`。和按活跃格点存储的 `active` 相比，这一方案在 CG 的每次矩阵向量乘法中增加运算，显著降低常驻内存。设每个构型的 backflow 轨道矩阵为 \(R\)，\(A=RFR^T\)，\(C=A^{-T}\)，则

\[
\partial_{F_{ij}}\log\operatorname{Pf}(A)=(R^T C R)_{ij},\qquad i<j .
\]

保存 \(C\) 的严格上三角和每行 \(R\) 的稀疏系数。每次乘向量时逐个构型恢复这一行导数，应用原来的均值、权重和尺度。安全性检查失败的构型保留双精度稠密导数。正常构型的主内存从每个样本 \(N_s(N_s-1)/2\) 个复数降至 \(N_f(N_f-1)/2+wN_f\) 个，w 为每行支撑宽度。没有浮点精度降级或按大小舍弃矩阵元。内存预算另需包括 Jastrow、索引、CG 工作区、按线程复用的导数缓冲区和测量数组。

```bash
GEOMETRY=fullpf72 L1=2 L2=2 FILLING=11/36 V_VALUES=4 \
    PACKED_SR=1 PACKED_LAYOUT=inverse PACKED_SR_MIN_SAMPLES=8192 \
    sbatch --array=0-31 ed_benchmark/vmc_zeroT/slurm_fullpf_only_cpu.sh

# 从已保存训练目录复测一个精修步
python ed_benchmark/vmc_zeroT/benchmark_fullpf_refine.py "$RUN288" \
    --samples 8192 --storage inverse --threads 3 --output results/inverse_step
```

`PACKED_LAYOUT` 可以在续算时切换。inverse 要求 fused Numba 和自动解析导数。小于 `PACKED_SR_MIN_SAMPLES` 的阶段仍走原紧凑求解器。通过 `history.csv` 中的 `jacobian_storage`、`jacobian_bytes`、`derivative_workspace_bytes` 和 `joint_derivative_fallbacks` 核对实际运行路径。`SR_BLAS_THREADS` 单独控制求解器里的 BLAS 线程，不改变各条链和小矩阵求逆的 BLAS 限制。设置为 0 时保留环境设置。

CPU 数组脚本在至少 200 个格点且启用紧凑导数的情况下，默认把求解器 BLAS 线程数设为 `PF_THREADS`，采样和小矩阵求逆仍为单线程 BLAS。默认 `SR_DUAL_MAX_ROWS=4095`，使得 2048 个复样本开始进入带残差检查的样本空间 CG，低于这一阈值的常规大格点任务仍用 Cholesky。需要 `threadpoolctl` 才能局部切换 BLAS 线程。设置 `SR_BLAS_THREADS=0 SR_DUAL_MAX_ROWS=4096` 可恢复原脚本的求解器配置。手动指定的求解器及 packed 存储各自的限制照常生效。

精修时进程若意外退出，先看 `run.log` 的退出状态或信号，再看作业调度器的内存和时间记录。保留原任务的设置与输出目录。若内存不足，可在原命令前加 `PACKED_SR=1 PACKED_LAYOUT=inverse PACKED_SR_MIN_SAMPLES=2048 RESUME=1`，从最近完整的 `checkpoint.npz` 继续，保留参数、链、随机数和更新历史。恢复不改变已有记录的峰值。若继续训练期间中断，旧 `summary.json` 和 `final_params.npz` 可能仍是上一次评估的结果。独立重测、单步基准及单模式投影会检查现有检查点的步数和参数摘要，避免把旧结果当作本次末态。要比较不同步数，续算前单独归档原目录。

### 不预设单一质心动量的配对诊断

单个 Q 的结构因子会丢失不同 Q 之间的相干项。独立重测可以保留键的绝对原胞位置，组装配对矩阵的非对角动量块。对 K 调制的 LC 或 CO 背景，可以先选择 Γ、K、K′。若要允许任意位置变化，选择 `all`，直接在所选键基底的整个实空间做本征分解。以下命令从仓库根目录执行。设置 `RUN72`、`RUN216`、`RUN288` 为同一密度、哈密顿量、相关因子和测量基底的已训练目录。

```bash
export OPENBLAS_NUM_THREADS=1
D=ed_benchmark/vmc_zeroT
python "$D/measure_fullpf_order.py" "$RUN216" --threads 3 --samples 4096 \
    --mixed-q gamma k kprime --rng-seed 671216 --output results/q216
for n in 72 288; do
    run="RUN$n"
    python "$D/measure_fullpf_order.py" "${!run}" --threads 3 --samples 4096 \
        --mixed-mode results/q216/mixed_pair_mode.npz --rng-seed "$((671000+n))" \
        --output "results/q$n"
done
python "$D/analyze_fullpf_order.py" results/q72 results/q216 results/q288 \
    --mixed-mode --output results/q_scaling.json
python "$D/measure_fullpf_order.py" "$RUN216" --mixed-q all --basis ab \
    --threads 3 --samples 4096 --rng-seed 691216 --output results/real216
```

写 \(P_{Ra}\) 为原胞 R 的第 a 个有向配对湮灭算符。保留两个原胞指标，在发现链上求

\[
 C_{pa,qb}=\frac1{N_c}\sum_{R,T}e^{2\pi i(p\cdot R-q\cdot T)}
 \langle P_{Ra}^\dagger P_{Tb}\rangle,\qquad
 u_{Ra}=\sum_p e^{-2\pi i p\cdot R}v_{pa}.
\]

这里 v 为归一化本征向量，\(\sum_{Ra}|u_{Ra}|^2=N_c\)。验证链测量相同的 u。一个位移 d 的估计为 \(\sum_{Tab}u^*_{T+d,a}\langle P^\dagger_{T+d,a}P_{Tb}\rangle u_{Tb}/N_c\)。Wick 扣除也保留两个不同位置的轨道形状。对于有节点的驻波，远距均值还受调制包络影响。一起检查逐位移的曲线、占优动量和跨尺寸归一化本征值。

- `sc_mixed_m2_cv`、`sc_mixed_far_cv`、`sc_mixed_vertex_far_cv` 及其 `_error` 是独立验证结果。`mixed_pair_spectrum.csv` 输出各动量权重，`mixed_pair_distance.csv` 输出逐位移关联。
- `mixed_pair_mode.npz` 内含复系数、实空间模式和验证链曲线。跨尺寸只允许在全部所需动量同时存在时迁移。不支持的动量不会被舍弃。分析程序核对全部复系数、物理参数、键标签和摘要。
- 可指定 `gamma k kprime m1 m2 m3` 的子集及允许的分数坐标，例如 `1/6,1/6`。单尺寸 `all` 得到的全部动量通常无法直接迁移到其他尺寸。模式维度大时应检查更换发现链后的稳定性。参数 `--mixed-max-mib` 默认 2048，只约束额外的配对矩阵，不含本征分解工作区及原有观测。
- 即使实空间本征向量非均匀，也不能仅由一组有限样本判定平移对称性破缺。比较能量、独立优化、独立测量和多个尺寸。

冻结外部模式后，默认仍用后半链验证。若目标构型来自一次全新独立的重测，可加 `--independent-mixed` 使用全部目标链。程序要求指定 `--mixed-mode` 并核对原始发现链种子与本次种子不同。发现模式必须先选定，不应再通过比较目标能量或信号调整。旧模式文件若缺少发现种子，保留默认分链。每次重测还会核对已有训练摘要中的初态或末态哈希，不再依赖训练时的临时盘。

### 费米能附近的简并和动量混合

若测了配对，同时保存三张表。已有目录只要在 `pair_blocks.npz` 中保留了按链分开的 `spatial` 矩阵，也可以单独重算。

```bash
python ed_benchmark/vmc_zeroT/fullpf_fermi.py "$RUN" --output results/fermi_recheck
```

- `momentum_subspaces.csv` 对每个原胞动量内简并的裸能带求占据之和。先按链求和再计算误差，结果不随简并子空间内部的幺正变换改变。
- `fermi_shells.csv` 对整个环面上相同裸能量的所有态求和。`nk_boundary_bare_particles` 与 `nk_boundary_capacity` 给出裸费米边界壳的填入数和容量。`nk_boundary_occupation` 是相互作用波函数在这个子空间的期望粒子数。
- `nk_contrast` 取裸谱最后一个全满壳与第一个空壳的每轨道平均占据之差，跳过部分填充壳。两壳的能量间隔记为 `nk_contrast_delta_e`。若缺少一边则写 null。这个差跨越有限能量区间，不能当作热力学极限中的准粒子权重。
- `momentum_coherence.csv` 给出 \(W_Q=\sum_{k,a,b}|\langle c^\dagger_{ka}c_{k+Q,b}\rangle|^2/N_f\)，a、b 是六个原胞轨道。用不同链的内积消除自乘偏差，用整链 jackknife 估计误差。所有波矢之和为 \(\mathrm{Tr}(G^2)/N_f\)。非零 Q 的信号可提示一体密度矩阵是否混合了不同动量。它与配对质心动量、行列式总动量是三个不同概念。总和及其误差输出为 `nk_one_body_purity` 和 `nk_one_body_purity_error`，只对非零 Q 求和则看 `nk_nonzero_q_coherence` 和 `nk_nonzero_q_coherence_error`。先对每次删链结果求和，再算误差，保留不同 Q 间的协方差。有限样本可能给出负的相干权重或略大于 1 的归一化纯度，程序原样输出，需结合误差和独立复测判断。平移对称的有限尺寸态即便存在强密度关联也可能完全没有这类一体信号。

所有表都对应实际环面允许的离散 k，没有连续费米面插值。应结合开壳层对照以及多尺寸结果判断。复测脚本只读旧目录，输出新的表和 `fermi_summary.json`。

### 绘制有限尺寸对照

把 `analyze_fullpf_order.py` 的 JSON 输出交给绘图程序，可以从三个面板查看同一投影的占据、每原胞权重和远距关联。保存过 Wick 背景时还会画出扣除背景的结果。支持 PNG、PDF 和 SVG。下面使用仓库中的短训练记录复现一个示例。

```bash
D=ed_benchmark/vmc_zeroT
python "$D/plot_fullpf_order.py" "$D/reference_results/fullpf_unrestricted/hole_mixed_q.json" \
    --output results/hole_order.pdf
```

作图使用各个实际尺寸的点和标准误，不用拟合曲线代替原始结果。图中 Full 指该模式的完整配对关联，Vertex 指扣除正常传播的贡献后剩余的关联。

### 防止强短程信号掩盖远距模式

同一 Q 上，整张配对矩阵的最大本征向量可能主要来自局域占据。可以在模型与填充相同的各尺寸上，用发现链的远距关联选择方向。以下示例在 K 点分析。省略 `--select-by far` 时按完整配对矩阵选择。把 `--fixed-q 1/3 1/3` 改为 `--common-mode` 可遍历各尺寸共有的 Q。

```bash
D=ed_benchmark/vmc_zeroT
python "$D/analyze_fullpf_order.py" "$R72" "$R216" "$R288" \
    --fixed-q 1/3 1/3 --select-by far --output results/K_far.json
python "$D/project_fullpf_mode.py" results/K_far.json "$NEW72" "$NEW216" "$NEW288" \
    --independent --output results/K_frozen.json

# 在单个分支上预先指定 Γ，只用该参考的发现链求 Γ 块内的向量
python "$D/project_fullpf_mode.py" "$GAMMA_REFERENCE" "$NEW216" \
    --fixed-q 0 0 --independent --output results/gamma_frozen.json
```

远距选择时，先对每个尺寸的发现链取去振荡后的远壳平均，再将各尺寸等权平均并厄米化，取最大本征值对应的向量。远壳矩阵不必半正定，其本征值仅用于选择。报告中的 `eigenvalue`、`m2` 仍投影完整矩阵，`far` 只投影远壳。没有互不重叠远壳时拒绝这种选择。模式文件保留复系数、物理参数、键标签、随机种子和系数摘要。重复分析时可以冻结它们，无须保存所有原始样本。

`--independent` 只用于新采的、随机数流彼此独立的重测数据。若用原目录自检则应省略，程序只使用各自验证链。在看到结果后更换筛选方法属于探索性分析，后续应在新的独立数据上验证，不能从多个投影里挑信号最大的那一个来报告显著性。

## 对称性恢复

无约束末态可直接进行多体动量和点群权重筛选、投影后测量及投影态 SR 再优化。见 [README_FULLPF_VAP_zh.md](README_FULLPF_VAP_zh.md)。

fused 采样可用 `--global-filter` 对全局随机提议先检查 Jastrow 因子，Slurm 中设置 `GLOBAL_FILTER=1`。这会改变提议的接受率并保持目标分布，默认关闭。详见上面的投影说明。
