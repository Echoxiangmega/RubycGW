# 无先验量子数的基态搜索：全对称性扇区

2026-12-29 修正。**旧流程默认 Γ、C3 m=0、TR 实部，得到的是固定扇区的变分能量，不是无先验的基态搜索。** LC 关联峰在 q=Γ 不等于多体波函数总动量 Γ。在投影选择之前不能把任一扇区当成基态。

方法依据：[Tahara & Imada, JPSJ 77, 114701 (2008)](https://doi.org/10.1143/JPSJ.77.114701)，[mVMC, Comput. Phys. Commun. 235, 447 (2019)](https://doi.org/10.1016/j.cpc.2018.08.014)，[Roth et al., PRB 108, 054410 (2023)](https://doi.org/10.1103/PhysRevB.108.054410)。用 Hermitian quantum-number projector 做 PAV，再在每个不可约表示独立作 VAP。对于多体动量 q，只能用其 little group（保持 q 的点群操作），不是对所有 q 一律加 C3。

- 枚举实际有限 torus 的所有物理 q，满足 Mᵀq∈Z²；每个 q 自动列出真正的普通小群的完整中心不可约表示。对用户的 288-site、t1=-t2 情形是 48 个 q、81 个 (q,irrep) 组合。lg_A1/A2/B1/B2 是当前小群的一维表示，lg_E1/E2 是二维中心投影，lg_m0 等是循环群的角动量表示，none 表示小群只有恒等元。并非全体 q 都有 C3；普通镜面对称也没有被硬编码忽略。
- 所有表示的和是恒等算符（不是把波函数投影在默认平凡表示），正交且 [P,H]=0。这里采用普通空间群；t1=-t2 的额外 gauge-dressed 对称性不是纯 site permutation，暂不加入这个投影器，其本征空间未被排除，因为普通扇区仍完备。
- 从原 raw 采样一次，估计 w=⟨ψ|P|ψ⟩/⟨ψ|ψ⟩，n=⟨ψ|PHψ⟩/⟨ψ|ψ⟩，PAV E=n/w。使用共享的每个群变换后的 Hψ/ψ(x)，包括原始波函数在群变换构型上为零但 Hψ 非零的贡献；旧的 E_loc*×Pψ/ψ 捷径在严格节点可漏项，现已替换。此前 v1 缓存自动归档为 raw_sector_screen_legacy_v1.json 并重新计算，已独立投影采样的 VAP/PAV 不受影响。逐样本检查 ΣP=I，报告独立链误差；权重低于5σ标记未分辨，不能当成高能态。严格72周期 raw 对部分 q 的投影为零，这是参数限制，不是全空间中不存在这个扇区。
- 每个 sector 直接用其**完整组合投影**独立 VAP。初始时解除72周期参数约束，再用确切群求和及能量线搜索进行 SR。无法产生非零投影时用额外可重现扰动独立重启；失败保留 unresolved 状态，不能证明该扇区能量高。
- TR 是反幺正操作：实扇区分别比较 Re(Pψ) 与 Re(iPψ) 并精修，保留复数参考。非自共轭扇区不能取实部，TR 将其映射到另一已枚举扇区。所有分支按能量及误差比较。有限样本、有限步骤 VAP 不等于严格基态证明；正 sector budget 是初筛，并不认证所有扇区。
- 如需诊断旧流程，raw_sector_screen.json 可直接复查原 raw 在 Γ 与非 Γ 的 PAV 权重和能量，未改变 raw 文件。每个优化分支的 before.json 是解除周期限制/扰动之后的独立 PAV，须与原 raw 的 screen 区分。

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
输出在每个原 raw 同级 `sector_search/raw_sector_screen.json`。如使用较多 seed，
按命令输出的 screen-only array 范围调整。正式 VAP 数组用 plan 输出的第二个范围：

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

- `slurm_periodic72_hybrid_cpu.sh` 默认 `SECTOR_MODE=all`；它产生 raw 后依次运行所有 sector，每个 V 的所有 sector 可能非常耗时。不默默使用 MOMENTUM=gamma/POINT=c3 限制选取。
- HPC 更推荐先 `SECTOR_MODE=raw-only` 生成 raw（原有四阶段、V 续算完全保留），再用上述冻结 plan 把跨扇区 VAP 分散到 Slurm 独立任务；已有 raw 不重算。
- 真正想固定某个扇区，显式 `SECTOR_MODE=fixed MOMENTUM=... POINT=...` 才走旧版 translation→point→TR→release。有意固定扇区不等于基态搜索。
- `run_fullpf_symmetry_stages.py` 同样默认 all，若明确研究某一固定 sector，使用 `--sector-mode fixed`。
- `run_fullpf_vap.py` 是单一给定 projector 的底层优化工具。不要把单一运行视为 all-sector。

## 汇总

```bash
python ed_benchmark/vmc_zeroT/collect_fullpf_vap_scan.py "$OLD_ROOT"
python ed_benchmark/vmc_zeroT/collect_fullpf_symmetry_stages.py "$OLD_ROOT"
```

sector_search_coverage.csv 列出每个 raw 的所有期望 sector、PAV 权重、误差、完成/未完成
状态及最低能量。correlation_scan.csv 保留参与竞争的各 sector，lowest_energy_scan.csv
按各 V 的目前已测最低能量（跨 q 和 irrep）选择。直接组合投影的轨迹是 raw→sector VAP→可选 TR，
没有虚构的单独 translation/point 过程。旧 fixed 轨迹保留。

小簇回归：`python ed_benchmark/vmc_zeroT/test_fullpf_sector_search.py`。
18-site N=2 完整 Fock 算符验证，对 t1=±t2 检查完整 ED 谱、Hermitian、幂等、正交、对易；
共享 PAV 做真实 MC，逐样本复核权重和能量完备性。
