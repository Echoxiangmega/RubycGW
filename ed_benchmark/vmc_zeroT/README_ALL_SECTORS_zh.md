# 无先验量子数的基态搜索：全对称性扇区

2026-12-29 修正。**旧流程默认 Γ、C3 m=0、TR 实部，得到的是固定扇区的变分能量，不是无先验的基态搜索。** LC 关联峰在 q=Γ 不等于多体波函数总动量 Γ。在投影选择之前不能把任一扇区当成基态。

方法依据：[Tahara & Imada, JPSJ 77, 114701 (2008)](https://doi.org/10.1143/JPSJ.77.114701)，[mVMC, Comput. Phys. Commun. 235, 447 (2019)](https://doi.org/10.1016/j.cpc.2018.08.014)，[Roth et al., PRB 108, 054410 (2023)](https://doi.org/10.1103/PhysRevB.108.054410)。用 Hermitian quantum-number projector 做 PAV，再在每个不可约表示独立作 VAP。对于多体动量 q，只能用其 little group（保持 q 的点群操作），不是对所有 q 一律加 C3。

- 枚举实际有限 torus 的所有物理 q，满足 Mᵀq∈Z²；每个 q 自动列出真正的普通小群的完整中心不可约表示。对用户的 288-site、t1=-t2 情形是 48 个 q、81 个 (q,irrep) 组合。lg_A1/A2/B1/B2 是当前小群的一维表示，lg_E1/E2 是二维中心投影，lg_m0 等是循环群的角动量表示，none 表示小群只有恒等元。并非全体 q 都有 C3；普通镜面对称也没有被硬编码忽略。
- 所有表示的和是恒等算符（不是把波函数投影在默认平凡表示），正交且 [P,H]=0。这里采用普通空间群；t1=-t2 的额外 gauge-dressed 对称性不是纯 site permutation，暂不加入这个投影器，其本征空间未被排除，因为普通扇区仍完备。
- 从原 raw 采样一次，估计 w=⟨ψ|P|ψ⟩/⟨ψ|ψ⟩，n=⟨ψ|PHψ⟩/⟨ψ|ψ⟩，PAV E=n/w。使用共享的每个群变换后的 Hψ/ψ(x)，包括原始波函数在群变换构型上为零但 Hψ 非零的贡献；旧的 E_loc*×Pψ/ψ 捷径在严格节点可漏项，现已替换。此前 v1 缓存自动归档为 raw_sector_screen_legacy_v1.json 并重新计算，已独立投影采样的 VAP/PAV 不受影响。逐样本检查 ΣP=I，报告独立链误差；权重低于5σ标记未分辨，不能当成高能态。严格72周期 raw 对部分 q 的投影为零，这是参数限制，不是全空间中不存在这个扇区。
- **默认两个 TR 非等价扇区**：第一条取最大 TR 对合计 raw 权重（代表优先选有统计意义的更低PAV，接近时选权重较大的），第二条在剩余的已分辨 PAV 能量中选择最有竞争力者；2个合并统计误差内选权重更大的候选。若 PAV 比值均未分辨，按剩余权重选探索性第二条。低权重或未选不代表已排除；预算0仍保留全部扇区。K/K′等 TR 共轭不重复优化，优化代表后保存精确共轭 checkpoint 及相同能量标签，无虚构独立采样。
- 兼容72周期 raw 的 sector 默认直接用**完整组合的精确群约简**独立 VAP，不提前解开超胞。实扇区用两个低成本独立 PAV 选择较低能实分量再训练；最后 release 补全自由度，保留能量较低的 tied 或 released 状态。若目标动量与超胞严格不兼容，或兼容但没有非零投影起点，自动走不限制72周期的独立 VAP 路线。SR 默认能量线搜索、完整群求和。中间关联测量默认2048样本，最优状态沿用完整 ORDER_SAMPLES。
- TR 是反幺正操作：实扇区分别比较 Re(Pψ) 与 Re(iPψ)，在默认约简路线仅精修较低PAV的分量，保留复数参考（两实部分都优化的旧直投影路线可用 --no-defer-release）。非自共轭扇区不能取实部，TR 将其映射到另一已枚举扇区。所有分支按能量及误差比较。有限样本、有限步骤 VAP 不等于严格基态证明；正 sector budget 是初筛，并不认证所有扇区。
- 如需诊断旧流程，raw_sector_screen.json 可直接复查原 raw 在 Γ 与非 Γ 的 PAV 权重和能量，未改变 raw 文件。每个优化分支的 before.json 是解除周期限制/扰动之后的独立 PAV，须与原 raw 的 screen 区分。

## 扇区计算的提速与复核

仍用原提交脚本和参数。新版按实际晶格复用空间群置换，在完整投影下合并振幅与局域能量计算，逐像累加 SR 导数，并共享 LC、CO、CDW 和配对测量需要的逆矩阵。原始态可沿用。只有验证过 72-site 平移约束的波函数才会使用群约简，解除约束后按完整投影计算。

新写的筛选缓存记录模型与采样设置，数组计划也会校验模型。更改模型或采样预算时请单独指定输出目录。旧版 v2 缓存可以续用，旧文件中没有记录的设置无法追溯核验。正的扇区预算决定进一步优化的候选数。特别是第二候选的权重接近统计误差时，应检查增大筛选样本数是否改变排序。

可直接读取已有的 raw 与各扇区训练记录，按样本数和投影设置打印各环节耗时及百分比。以下命令取每个 checkpoint 最近 10 个已保存的训练步，省略 `--last` 则统计全部步。只读取计时记录，既可用于已结束的结果，也可用于原子写入的运行中 checkpoint。采样、能量和梯度、SR 求解、线搜索四项按墙钟时间求和，吞吐率是每秒保存的样本数，筛选、验证和序参量测量不在其中。

```bash
python ed_benchmark/vmc_zeroT/report_fullpf_timing.py "$OUT_ROOT" --last 10
```

`slurm_periodic72_hybrid_cpu.sh` 和 `slurm_fullpf_sector_search_cpu.sh` 都可设置 `CORRECTION_SPAN`，默认 1。原先复制到根目录的 hybrid 脚本可以继续使用。单独使用 sector 数组脚本且要调整该值时，请用新版。设为 2 会改变采样轨迹和校正频率，适合先做新目录小试。每个保存帧都必须做一次校正，`THIN=1` 时不会节省正式采样的校正次数。筛选与后续数组任务使用相同设置，比较验证集的能量链误差与 split R-hat 后再决定是否采用。

[144、216、288 站点的对照数据、测试范围与复跑命令](reference_results/fullpf_sector_speed/README.md)

## 建议先用现有结果做 V=4 的两 seed 快速筛查

若原超算任务仍在跑，不要在正在执行的旧 checkout 原地 git pull。另 clone main 到新目录，并指向原结果的绝对路径。无需重算 raw。

```bash
# 新 checkout 根目录，bash 环境为 rubycgw
mkdir -p logs
OLD_ROOT=/lustre/home/2101110103/RubycGW/results/periodic72_hybrid_n=11p36_2x2
python ed_benchmark/vmc_zeroT/run_fullpf_sector_search.py \
    --raw-root "$OLD_ROOT" --V 4 --seeds lc_opposite ps_co_even \
    --write-plan sector_plan_V4_two_seeds.json
# 程序输出 raw 数量和 VAP 数量；该 plan 固定，避免数组映射变化
SECTOR_PLAN="$PWD/sector_plan_V4_two_seeds.json" SCREEN_ONLY=1 \
  sbatch --array=0-1 ed_benchmark/vmc_zeroT/slurm_fullpf_sector_search_cpu.sh
```

screen-only 的数组编号是 raw entry，不是 sector job。只做快速诊断，不执行 VAP。

`python ed_benchmark/vmc_zeroT/run_fullpf_sector_search.py --plan sector_plan_V4_two_seeds.json --list-plan` 可打印稳定的 Slurm 数组编号、q、irrep、权重/PAV 能量与误差；可以用实际编号优先提交若干 sector，例如 `--array=0,5,12`，但未算 sector 仍是 pending。
**正式计算默认不再提交全部81个sector。** screen-only完毕后，生成不可变的两扇区 shortlist plan：
```bash
python ed_benchmark/vmc_zeroT/run_fullpf_sector_search.py \
    --plan sector_plan_V4_two_seeds.json --write-shortlist-plan sector_plan_V4_top2.json
# 两个 raw x 两条候选 = 4 个 job
SECTOR_PLAN="$PWD/sector_plan_V4_top2.json" SECTOR_STEPS=60 RELEASE_STEPS=12 \
  sbatch --array=0-3 ed_benchmark/vmc_zeroT/slurm_fullpf_sector_search_cpu.sh
```
如果52个raw均筛查完成，对应104个优化任务，按实际计划打印的范围提交。要扩大范围，生成新plan，不能覆盖旧冻结plan。每个sector的配置及参数独立保存。SECTOR_STEPS包含最后的RELEASE_STEPS，TR_STEPS另计。默认 DEFER_RELEASE=1；显式0走旧提前解约束路线。

输出在每个原 raw 同级 `sector_search/raw_sector_screen.json`。如使用较多 seed，
按命令输出的 screen-only array 范围调整。若明确要求穷尽所有sector，则仍可用原始全量plan输出的第二个范围（不是默认推荐）：

```bash
# 288-site 两 raw x 81 个 sector = 162 个数组 job；限制并行数可按资源调节
SECTOR_PLAN="$PWD/sector_plan_V4_two_seeds.json" SECTOR_STEPS=60 \
  sbatch --array=0-161%16 ed_benchmark/vmc_zeroT/slurm_fullpf_sector_search_cpu.sh
```

每个 job 一个 raw × 一个 sector，独立完整 VAP，实扇区再做两个 TR 分量。
未跑的 sector 不会被当成输掉。想较早得到结果可把 SECTOR_STEPS 改小，但请另建新的输出目录/plan
用于不同预算，不要覆写已经完成 checkpoint。SCREEN_ONLY 和后续 VAP 必须使用相同 screen 参数，
例如 SECTOR_SCREEN_SAMPLES、CHAINS、SWEEP_SIZE、EVAL_BURN、EVAL_THIN。

不加 --seeds 可创建全部 raw 的 plan，任务数量会大幅增加。
不建议盲目同时跑 52×81 个昂贵 VAP；先做所有 raw 的 PAV 层检查，再分批比较有竞争力的候选，
最后扩大覆盖。如果只优化 shortlist，不得声称已经穷尽全 sector。

## 新计算 / 旧显式扇区

- `slurm_periodic72_hybrid_cpu.sh` 默认 `SECTOR_MODE=all SECTOR_BUDGET=2`；all指全扇区筛查，两条非TR等价候选依次VAP。预算0才穷尽优化。原raw步骤及V续算不变，不默默使用 MOMENTUM=gamma/POINT=c3 限制选取。
- HPC 更推荐先 `SECTOR_MODE=raw-only` 生成 raw（原有四阶段、V 续算完全保留），再用上述冻结 plan 把跨扇区 VAP 分散到 Slurm 独立任务；已有 raw 不重算。
- 真正想固定某个扇区，显式 `SECTOR_MODE=fixed MOMENTUM=... POINT=...` 才走旧版 translation→point→TR→release。有意固定扇区不等于基态搜索。
- `run_fullpf_symmetry_stages.py` 同样默认全筛查后两候选，若明确研究某一固定 sector，使用 `--sector-mode fixed`。
- `run_fullpf_vap.py` 是单一给定 projector 的底层优化工具。不要把单一运行视为 all-sector。

## 汇总

```bash
python ed_benchmark/vmc_zeroT/collect_fullpf_vap_scan.py "$OLD_ROOT"
python ed_benchmark/vmc_zeroT/collect_fullpf_symmetry_stages.py "$OLD_ROOT"
```

sector_search_coverage.csv 列出每个 raw 的所有期望 sector、PAV 权重、误差、完成/未完成
状态及最低能量。未选扇区明确标为 not_selected；精确共轭伙伴标为 TR_equivalent_not_independently_optimized，参数位于所选扇区的 TR_partner/。correlation_scan.csv 保留参与竞争的各 sector，lowest_energy_scan.csv
按各 V 的目前已测最低能量（跨 q 和 irrep）选择。直接组合投影的轨迹是 raw→sector VAP→可选 TR，
没有虚构的单独 translation/point 过程。旧 fixed 轨迹保留。

小簇回归：`python ed_benchmark/vmc_zeroT/test_fullpf_sector_search.py`。
18-site N=2 完整 Fock 算符验证，对 t1=±t2 检查完整 ED 谱、Hermitian、幂等、正交、对易；
共享 PAV 做真实 MC，逐样本复核权重和能量完备性。

## 精确约简实测（288-site / 88 fermions）
在K/A2、同一32个构型、3 CPU且编译预热后，群像288→72、参数82671→20463，振幅、能量、轨道梯度及Jastrow梯度相对误差均<1e-15；根振幅及局域能/梯度合计4.06倍加速。该数值不是整条8192-sample生产任务的计时。

完整SR单步补测（288/88、256 samples、sweep=55、3 CPU、能量线搜索、独立MC轨迹）：
约简17.59s、展开42.62s，2.42倍加速；其中采样2.71/7.82s、局域能梯度4.42/15.89s、
线搜索10.43/18.84s。这是小样本的实际完整一步，不是8192样本生产步时。
72-site Nf=22 的真实LC/CO raw各两条 shortlist 已通过完整约简→可选TR筛相→release→关联及
量子数输出，冻结plan 2个raw→4个数组job通过实际一job和汇总，K/K'优化态精确共轭参数另存。

## 按物理总动量分层的 random seed（不增加配对源）

旧 random_kind=mixed/normal/pair 保留，仍可复现旧任务。新计算推荐：

```bash
RANDOM_KIND=sector L1=2 L2=1 RANDOM_SEEDS=20 PLAN_ONLY=1 \
  bash ed_benchmark/vmc_zeroT/slurm_periodic72_hybrid_cpu.sh
```

新模式 random_XXXX 不再只给普通费米面轨道加噪声。以实际
torus 的所有允许物理总动量 Q（合并精确 TR 共轭对）为计划，轮换
LC opposite / LC same / CO even / CO odd / normal 背景，随机化手性、
CO 方向、原胞内小势及近费米能占据。对动量及粒子数用整数动态
规划选择低代价 Slater 占据，构造 rank-N_f 的反对称 F；不加入任何
超导配对源。显式检查实际平移字符与目标 Q 一致。144-site 的前14
个定向 random 覆盖全部14个 TR 非等价总动量，20个中11个带 LC
opposite 背景；288-site 需至少26个 random 才覆盖全部26个 Q 类。
注意这里的 Q 是波函数总动量，不是 LC/CDW 结构因子峰的位置。

兼容72-site周期性且可由不变 F 表示的初始态走原来的精确约简，
不兼容的自动走完整 PF 参数空间的 raw，**不是**先用72周期态把
该 Q 权重强制为零再凭噪声探索。raw 仍有四阶段与 raw-to-raw
延续；它并不强制最终优化停留在初始 Q。后续 PAV 筛查覆盖所有
普通空间群扇区，并在两扇区预算中保留目标 Q 的一个最有支持的
小群表示（如目标不是当前最重扇区，另一个保留最重扇区；否则
按原 PAV 竞争规则选第二个）。完整点群表示仍需筛查；目标 Q
不等于已经遍历该 Q 的所有不可约表示，有限变分优化也不认证
基态。对不可约表示的探索仍可使用 budget=0。

`PLAN_ONLY=1` 会打印 seed、目标 Q、背景和周期/完整初始化路径。
144-site 20个定向 random 中7个须使用完整参数起点，耗时可能明显
高于旧 random。已生成结果不要覆盖；为 RANDOM_KIND=sector 指定
新的 OUT_ROOT。旧 sh 的 `--random-kind "${RANDOM_KIND:-mixed}"`
无需改动，设置 RANDOM_KIND=sector 即可。如明确暂不考虑配对
初始态，可另外设置 PRESET_SEEDS='normal sd isd ps_co_even ps_co_odd lc_same lc_opposite sdw'
并相应将默认数组改为0–27（8个preset+20个random；原32数组继续用旧preset即可）。

## 规范补偿点群

对于 t1=-t2 的偶数 Nf，新可选 GAUGE_SECTORS=1 将普通小群进一步细分，
见 [README_GAUGE_SECTORS_zh.md](README_GAUGE_SECTORS_zh.md)。

## Slurm 分析与统一 LC/CO 数据图
大型 array 训练可设 AUTO_SCAN=0，之后任意时间提交：
```bash
OUT_ROOT=results/pf_signed144 sbatch ed_benchmark/vmc_zeroT/slurm_analyze_fullpf_symmetry_cpu.sh
```
该新入口同时收集真实祖先的阶段轨迹和最低能态曲线、严格 TR 恢复赢家，
默认是共同 intertriangle LC opposite 与 CO full 归一化，并画
energy_vs_order_all_V.png；无需手动改旧 sh。普通和 signed little-group
的阶段签名明确分组，不把 signed D2/D6 错标为 C3v。完整说明见
README_SLATER_SYMMETRY_zh.md / README_GAUGE_SECTORS_zh.md。
