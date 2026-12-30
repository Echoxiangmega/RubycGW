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
