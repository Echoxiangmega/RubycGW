# 72-site Slater anchor → 无空间约束 Pf → Pf 延续扫描

独立入口：`run_slater72_fullpf_vscan.py`。提交脚本：`slurm_slater72_fullpf_cpu.sh`。
原来的 periodic72、periodic72_decay 和 unrestricted 入口及其默认日程保持不变。

每个 seed 在扫描起点 V 各自完成一次 72-site 周期 Slater 优化，再转成覆盖整个有限
系统的 Pf，加入**一份**随机配对后优化该 V 的 Pf。其余 V 一直延续这个 seed 的 Pf，
不再运行 Slater，也不再随机加配对。没有 s、d+id 等多种配对分叉。

`L1/L2` 均表示 72-site 单元的重复数，两种 ansatz 的实际几何完全相同。
`L1=L2=2` 为 Ns=288，对应旧 ring3 的 4×4；不是 Pf 阶段改变系统大小。
默认 filling=1/4，即 Nf=72。

## 提交

在仓库根目录执行：

```bash
git pull
mkdir -p logs
sbatch ed_benchmark/vmc_zeroT/slurm_slater72_fullpf_cpu.sh
```

默认 12 个旧标签加 20 个额外 random seed，array=0..31；V 从 3.5 扫到 1.5，间隔
0.2。预设列表、额外 random 数量、扫描方向和 V 范围均可直接修改 sh，或用环境变量：

```bash
sbatch --array=0 --export=ALL,PRESET_SEEDS=lc_same,RANDOM_SEEDS=0,V_MIN=1.5,V_MAX=3.5,V_STEP=0.2,DIRECTION=down \
  ed_benchmark/vmc_zeroT/slurm_slater72_fullpf_cpu.sh
```

额外 N 个 random seed 时，保留全部 12 个预设的 array 上限是 `11+N`。
`V_VALUES="3.5 3.1 2.7"` 可以代替范围，不能与 `V_MIN/V_MAX/V_STEP` 混用。
`SWEEP_SIZE=auto` 默认每个 sweep 做 Nf 次 proposal；可单独设成 90 等数值。

为了兼容旧 array 编号，保留了 `pf_s/pf_dplus/random_pair` 等标签。
在这个新流程中，`pf_s/pf_dplus` 的 Slater 起点按 normal 构造，再使用各自独立的
随机数；它们不表示这里额外施加了 s 或 d+id 配对。所有分支的 Pf 启动都只加随机配对。

## 三套独立的四阶段参数

以下为 sh 默认值，是可调整的起始设置，尚未通过长程优化比较确定为最优。
切换点都是从各自优化开始计算的**累计步数**。

| 优化段 | 总步数 | SWITCH1/2/3 | 四阶段各自步数 | samples |
|---|---:|---|---|---|
| Slater anchor | 160 | 60 / 110 / 140 | 60 / 50 / 30 / 20 | 1024 / 1024 / 2048 / 2048 |
| anchor-Pf | 240 | 60 / 140 / 200 | 60 / 80 / 60 / 40 | 1024 / 2048 / 4096 / 8192 |
| 后续每个 V 的 Pf | 220 | 50 / 120 / 180 | 50 / 70 / 60 / 40 | 1024 / 2048 / 4096 / 8192 |

| 优化段 | EARLY 初始 lr | MID 初始 lr | TRANSITION 初始 lr | REFINE 初始 lr | 四阶段 shift |
|---|---:|---:|---:|---:|---|
| Slater | 0.03 | 0.02 | 0.01 | 0.005 | 0.10 / 0.05 / 0.05 / 0.05 |
| anchor-Pf | 0.02 | 0.015 | 0.0075 | 0.00375 | 0.10 / 0.05 / 0.05 / 0.05 |
| 后续 Pf | 0.015 | 0.0075 | 0.00375 | 0.001875 | 0.10 / 0.05 / 0.05 / 0.05 |

sh 中分别改这些变量：

```bash
# Slater 的预算，独立于 Pf。
SLATER_ITER=160
SLATER_SWITCH1=60
SLATER_SWITCH2=110
SLATER_SWITCH3=140

# Slater 结束后，扫描第一个 V 的 Pf 预算。
ANCHOR_PF_ITER=240
ANCHOR_PF_SWITCH1=60
ANCHOR_PF_SWITCH2=140
ANCHOR_PF_SWITCH3=200

# 后续每个 V 的 Pf 预算。
CONT_ITER=220
CONT_SWITCH1=50
CONT_SWITCH2=120
CONT_SWITCH3=180
```

对应的四阶段 lr 变量分别为 `SLATER_LR/MID/TRANSITION/REFINE`，
`ANCHOR_PF_LR/MID/TRANSITION/REFINE` 和 `CONT_LR/MID/TRANSITION/REFINE`，
实际变量名的阶段后缀前需加下划线，例如 `ANCHOR_PF_LR_MID`。
shift 用同样命名，将 `LR` 换成 `SHIFT`。全局 `SR_SHIFT` 只覆盖未单独指定的
anchor-Pf 和后续 Pf 阶段 shift；Slater 使用自己的 `SLATER_SHIFT*`。

样本数：`SLATER_SAMPLES_EARLY/LATE/TRANSITION/REFINE` 控制 Slater；
`TRAIN_SAMPLES_EARLY/LATE/TRANSITION/REFINE` 控制两个 Pf 优化段。
各值须为 `CHAINS` 的整数倍。Python 参数为小写并将下划线改成连字符，
例如 `--anchor-pf-iter 240 --anchor-pf-shift-refine 0.05`。

### 阶段内 lr 衰减

三套优化段都使用同一条规则：第一阶段固定 lr；第二、三阶段各自五段；
第四阶段 refine 三段。

```bash
LR_DECAY_PARTS=5
LR_DECAY_FACTOR=0.8409
REFINE_DECAY_PARTS=3
REFINE_DECAY_FACTOR=0.8409
```

| 阶段 | 初始 lr 的倍率 |
|---|---|
| 第一阶段 | 1 |
| 第二、三阶段，各自重新计算 | 1，0.8409，0.70711281，0.59461116，0.50000853 |
| refine | 1，0.8409，0.70711281 |

三段意味着两次衰减，故 refine 最后一段约为初始值的 0.7071。
若希望 refine 最后一段也减半，可单独设 `REFINE_DECAY_FACTOR=0.7071067811865476`。
默认 refine factor 跟随 `LR_DECAY_FACTOR`，也可独立覆盖。

阶段长度 T 不能整除段数时，阶段内第 s 步（从零起）的衰减指数为
`floor(parts*s/T)`；各段长度最多差一步。第二、三阶段至少各有五步，refine 至少三步，
四个大阶段均须非空。阶段内只改 lr，不改变 shift 或 samples。
恢复 checkpoint 时按已完成步数恢复衰减位置。

## 读取已有 anchor，直接做 Pf

新实验用**新的输出目录**。可以指定旧工作流根目录，按 seed、V 和 ansatz 查找；
也可指定到某个 seed 的 worker 目录，或目录中的 `final_params.npz`。
源目录只读，不会改写。

读取先前的 Slater anchor：

```bash
sbatch --array=0 --export=ALL,PRESET_SEEDS=lc_same,RANDOM_SEEDS=0,WORKFLOW=pf-only,ANCHOR_SOURCE=/absolute/path/to/old_run,ANCHOR_SOURCE_KIND=slater,OUT_ROOT=results/new_pf_run \
  ed_benchmark/vmc_zeroT/slurm_slater72_fullpf_cpu.sh
```

这里 `old_run` 可为旧工作流根目录，实际源 worker 通常位于
`anchor_slater/V_3p5/slater/lc_same/sr/`。V、几何、填充及 hopping 应与新任务匹配。
只设 `ANCHOR_SOURCE` 时，sh 也会默认选择 `pf-only`。
sh 总会显式传递自己的几何和 Hamiltonian 设置，因此读取其他尺寸的源时，也要改 sh
中的 `L1/L2/FILLING` 或 `NF/T/T1/T2`。

Python 单独使用时，省略的几何、填充、hopping 和 Jastrow shells 可从源配置继承；
单个 worker 源也会自动选取其 seed。例：

```bash
python ed_benchmark/vmc_zeroT/run_slater72_fullpf_vscan.py \
  --anchor-source /absolute/path/to/anchor_slater/V_3p5/slater/lc_same/sr \
  --V-min 1.5 --V-max 3.5 --V-step 0.2 --direction down \
  --output results/new_pf_from_lc_same
```

传入 `--anchor-source` 会默认切换到 `pf-only`。如果从包含多个 seed 的工作流根目录
读取，仍需用 `--seeds` / `--random-seeds` 选择要启动的分支。

- Slater 源：精确转成 Pf，继承 Jastrow；若原 Slater 带 backflow 也一起继承，
  随后仅加一次随机配对。
- Pf 源：直接继承已优化的 F、Jastrow 和 backflow，**不再加入随机配对**；
  可设 `ANCHOR_SOURCE_KIND=pfaffian` 指定读取 Pf。
- `auto` 同时找到相同 seed、V 的 Slater 和 Pf 时优先 Pf；要指定 Slater 应选 `slater`。
- 源 V 与新扫描起点不同默认报错；确需跨 V 读取时用 `ALLOW_SOURCE_V_MISMATCH=1`，
  Python 为 `--allow-source-V-mismatch`。

支持当前 runner 的平坦 `theta` + `config.json` 格式，包括本流程的 Slater、
当前 unrestricted Slater/Pf，以及 periodic72 Pf。旧版 NetKet 等其他参数归档格式
不能直接读取。继承带 backflow 的源时，目标须保留相同 backflow 通道；Jastrow 通道也须匹配。

只先准备每个 seed 的 Slater anchor：

```bash
sbatch --export=ALL,WORKFLOW=slater-only,OUT_ROOT=results/slater_anchors \
  ed_benchmark/vmc_zeroT/slurm_slater72_fullpf_cpu.sh
```

`slater-only` 只计算扫描的第一个 V，不执行整个 V 网格；也会计算该 Slater 的最终序参量。

## 随机配对、K 和参数量

Slater 使用每个 k 的 72×n_occ(k) 复轨道块，因此允许非零总 K。
额外 random seed 默认 `RANDOM_K_MODE=balanced`，按编号轮流分配可用 K 扇区，
以单粒子能量尽量低的占据实现该 K。近简并能级的排序也有随机扰动，并记录占据和
相对无约束最低单粒子占据的能量差；各扇区能量并不一定一样。
`RANDOM_K_MODE=natural` 则直接按单粒子能级填充。
每个 Slater 优化期间 n_occ(k) 固定，这个限制仅存在于预训练阶段。

转换时将 Slater 占据空间正交化为 Q，并取 `F0=Q J Q.T`，其中 J 是标准满秩
反对称矩阵。固定偶数粒子数的 Pf(F0) 与源 determinant 表示同一个归一化态。
程序用源采样构型检查振幅比和局域能量，然后加入整个系统虚空间中的随机反对称
配对扰动。`PAIRING_JITTER=0.05` 表示扰动 Frobenius 范数是 F0 范数的 5%，
不是每个矩阵元都加 0.05。它扩展 Slater 以外的配对方向，不保持 72-site 周期。
设为 0 可做精确 Slater 热启动对照。

后续 Pf 优化全部独立的复反对称 F 元素，不限制总 K 或 n_occ(k)，也不绑超胞平移。
默认 288-site、Nf=72 时，Slater（无 backflow）实参数 10375，Pf（bond backflow）
实参数 82671。因此 Pf 每步仍是无空间约束计算的开销；本流程节省的是从零寻找
有序态的预训练成本，不保证 Pf 本身达到 periodic72 Pf 的单步速度。
Pf 的全局 F 缩放等规范冗余仍沿用现有实现，未在此脚本新增另一种参数化。

默认 Slater 用 SR、无 backflow；Pf 用 SR、bond backflow。可分别改
`SLATER_OPTIMIZER/SLATER_BACKFLOW` 和 `OPTIMIZER/BACKFLOW`。
继承现有精确缓存、Woodbury 更新、Numba、稀疏 Pf 导数和 SR 求解器优化。
`SR_REGULARIZATION=absolute` 保持既有约定，也可显式选择 `diagonal` 做单独对照。

## 输出、续算与验证

默认每个 array 任务输出到
`results/slater72_fullpf_L1xL2/continuation/down/seed_NAME/`：

- `anchor_slater/V_.../slater/NAME/sr/`：Slater 历史、终态和初始占据诊断。
- `V_.../pfaffian/NAME/sr/`：各 V 的 Pf 历史、终态、序参量和关联量。
- `slater_anchors.csv`、`hybrid_scan.csv`：两类优化分别汇总。
- `conversion_audit.json`：源终态哈希、精确转换误差、配对随机数及扰动强度。

日志每步保留能量、误差、百分比进度条、当前 lr、衰减段和步时。
Slater 最终评估默认 2048 samples；Pf 每个 V 默认 16384 samples，并保留密度、键、
电流、charge/current/pseudospin 关联及分离配对关联等现有测量。
作为中间预训练的 Slater 默认跳过序参量测量；`SLATER_MEASURE_ORDERS=1` 可以打开。

同目录重新提交时 sh 自动加 `--resume`，Slater 完成后不重跑；已生成的随机配对
初始化也不会重加。Slater 或 Pf 未完成时会先恢复该段，不会提前进入下一个 V。
Python 续算最简单是 `--output 原目录 --resume`。同目录不允许改预算、衰减、seed
或 pairing-jitter；若想用新设置继续某个结果，用新目录和 `--anchor-source`。
不要在运行中的任务仍读取共享 Python 文件时更新仓库。

新流程与既有 VMC/SR/periodic72 回归合计 145 项测试通过，新流程最终修改后又单独
重跑 9 项测试通过。覆盖 Slater 解析梯度、非零 K、random 的 K 分布、Slater/Pf 精确转换，
72-site 双 V 的真实优化与关联量、Slater/Pf 中途恢复、已有两类 anchor 的读取、
三套独立预算以及五段/三段衰减。另检查 288-site、Nf=72 的转换和参数量。
这些是实现正确性检查，尚未完成 288-site 长程收敛速度或最低能量的统计对照。
