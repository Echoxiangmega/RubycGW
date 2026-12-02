# periodic72：独立的四阶段学习率衰减扫描

入口 `run_periodic72_decay_vscan.py`，提交脚本 `slurm_periodic72_decay_cpu.sh`。
原来的 `run_periodic72_vscan.py` 和 `slurm_periodic72_cpu.sh` 的默认方案保持不变。
本方案只改变学习率日程，复用原来的 Pfaffian、超胞平移编码、SR、Woodbury/CG、
采样和最终关联量计算。它不改变 SR 的梯度、精度、line-search 或 damping 规则。

## 设计

第一阶段使用固定学习率；第二、三阶段**各自**分成五段；第四阶段固定小学习率。
中间每阶段的学习率依次为该阶段初始值乘以：

| 段 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| 倍率 | 1 | 0.8409 | 0.70711281 | 0.59461116 | 0.50000853 |

五段之间有四次衰减，因此最后一段约为初始的一半。第二、三阶段分别从自己的
初始学习率开始。若阶段长度为 T，阶段内从零开始的步号为 s，则
`decay_index = floor(5*s/T)`，学习率为 `initial_lr * factor**decay_index`。
T 不能整除五时，内部边界位于 `ceil(j*T/5)`，j=1..4；各段长度最多差一步。
第二、三阶段长度均须至少等于段数，四个大阶段均须非空。

这适合优化已进入平台、仍在大步更新的情况。但学习率降低不能消除 Monte Carlo
能量估计的统计波动，也不保证给定步数内得到更低能量。先在相同 seed、V、初态上
比较窗口平均能量和独立最终评估，不应只比较训练中最低的单步能量。
第一阶段已经进入平台时，也应缩短第一阶段，而不只延长后续阶段。

## 默认值

| 阶段 | anchor 步数 | 后续 V 步数 | samples | anchor 学习率 | 后续 V 学习率 | shift |
|---|---:|---:|---:|---|---|---:|
| early | 120 | 50 | 1024 | 0.03 固定 | 0.015 固定 | 0.10 |
| late | 140 | 70 | 2048 | 0.02 → 约 0.01 | 0.0075 → 约 0.00375 | 0.05 |
| transition | 60 | 60 | 4096 | 0.01 → 约 0.005 | 0.00375 → 约 0.001875 | 0.05 |
| refine | 40 | 40 | 8192 | 0.005 固定 | 0.001875 固定 | 0.05 |

anchor 总计 360 步，累计切换点 120/260/320；后续 V 总计 220 步，累计切换点
50/120/180。independent 模式每个 V 都使用 anchor 日程。
这些是新方案的起始设置，不是已经验证最优的收敛参数。
后面三个阶段默认保持相同 shift，便于单独评估学习率衰减的影响；仍可分别修改。

## 提交和修改

从仓库根目录执行：

```bash
git pull
mkdir -p logs
sbatch ed_benchmark/vmc_zeroT/slurm_periodic72_decay_cpu.sh
```

默认 2×2 个 72-site 超胞、Pfaffian/SR、12 个预设加 20 个额外 random seed，
array=0..31；down 扫描 V=3.5 到 1.5，步长 0.2，最终独立评估 16384 samples。
默认 sweep-size 为 auto，即 Nf，与原脚本一致；可用 `SWEEP_SIZE=90` 等单独设置。
只有一个 seed 时应同时调整 array，例如：

```bash
sbatch --array=0 --export=ALL,PRESET_SEEDS=random_0001,RANDOM_SEEDS=0 \
  ed_benchmark/vmc_zeroT/slurm_periodic72_decay_cpu.sh
```

可直接编辑新 sh 的以下变量，也可通过环境变量提交：

```bash
LR_DECAY_PARTS="${LR_DECAY_PARTS:-5}"
LR_DECAY_FACTOR="${LR_DECAY_FACTOR:-0.8409}"
# 四阶段初始学习率；MID/TRANSITION 会在各自阶段内部再衰减。
ANCHOR_LR="${ANCHOR_LR:-0.03}"
ANCHOR_LR_MID="${ANCHOR_LR_MID:-0.02}"
ANCHOR_LR_TRANSITION="${ANCHOR_LR_TRANSITION:-0.01}"
ANCHOR_LR_REFINE="${ANCHOR_LR_REFINE:-0.005}"
```

后续 V 对应 `CONT_LR*`；各阶段 shift 对应 `ANCHOR_SHIFT*` / `CONT_SHIFT*`。
全局 `SR_SHIFT` 会覆盖所有未单独指定的阶段 shift。
步数通过 `ANCHOR_ITER`、`ANCHOR_SWITCH1/2/3` 和 `CONT_ITER`、`CONT_SWITCH1/2/3`
设置，切换点始终是**累计步数**。V 参数仍用 `V_MIN/V_MAX/V_STEP` 或 `V_VALUES`，
不能混用。新 sh 固定使用 `four-stage-decay`，不读取旧的 `SCHEDULE` 环境选择。

Python 可直接用 `--lr-decay-parts 5 --lr-decay-factor 0.8409`；不必显式指定 schedule。
如需最后一段数学上恰好减半，可设置 `--lr-decay-factor 0.8408964152537145`。
自定义时建议下一阶段初始学习率不高于上一阶段最后一段，以免出现向上跳变。

## 输出与续算

新默认目录为 `results/periodic72_decay_L1xL2/continuation/down/seed_NAME`，
汇总文件为 `decay_branch_scan.csv`，不会使用旧脚本的默认结果目录。
日志每步输出能量、误差、当前 lr 和所在衰减段；history.csv 记录实际 lr、
阶段初始 lr、衰减指数和倍率。summary.json 的 phase_learning_rates 是各阶段
**初始值**，另存衰减段数和因子。

续算时由 checkpoint 的绝对步号恢复衰减位置，不会重新从第一段启动。
仅学习率段切换不会触发额外 BFGS 重置；原来大阶段边界的规则保持不变。
同一目录不允许把旧 schedule 改成本方案，或改变已保存的衰减因子、段数、
阶段切换点和初始学习率；这些实验请使用新 OUT_ROOT。
仓库代码应在任务启动前更新，避免运行中更新共享 Python 源文件。

## 验证范围

新日程及原 schedule、resume、periodic72 回归共 43 项测试通过，覆盖非整除步数、
五段边界、阶段重置、衰减段内及边界的断点恢复，以及 72-site 小样本真实双 V 扫描
和最终关联量计算。衰减因子设为 1 时，新旧四阶段得到完全相同的最终参数、
Markov 链状态和随机数状态。尚未进行 144/288-site 长程收敛效果对照。
