# 无超胞参数约束的 Pfaffian VMC 提速与 Γ 续算

从 `ed_benchmark/vmc_zeroT` 运行下列示例。两套参数保留全空间复反对称配对矩阵、4 壳层 Jastrow 和 bond backflow。投影作用在波函数上，取全部原胞平移的 Γ 扇区。这里没有额外施加点群或时间反演投影。288 格点的 `geometry=fullpf72` 只指定有限环面的几何，`restricted_periodic72=false`。

## 读取参数

两次续算的参数均为 $t=1$、$t_1=-0.5$、$t_2=0.5$、$V=4$。这里的填充指 spinless 粒子数除以格点数。

| 体系 | 原参数 | 新目录 | 本次 SR 步数 | 起点 E/N | 末态 E/N ± 链间标准误 | split R̂ |
|---|---|---|---:|---:|---:|---:|
| 216 格点，66 粒子，11/36 | [hole_refined](../fullpf_speed/hole_refined) | [hole48](hole48) | 48 | −0.295804 ± 0.000705 | −0.338654 ± 0.000458 | 1.010 |
| 288 格点，104 粒子，13/36 | [electron_gamma](../fullpf_speed/electron_gamma) | [electron32](electron32) | 32 | −0.266676 ± 0.000801 | −0.276352 ± 0.000417 | 1.006 |

起点来自原有独立验收，依次为 4096 和 2048 个样本。新末态都另开 16 条链，取 4096 个样本，全求和计算能量。训练每步只有 256 个样本，`trace.csv` 中的能量在每一步更新前测得。优化步数增加带来了能量下降。误差只描述给定参数下的蒙特卡洛统计波动，未包含优化、尺寸和初态的系统误差。

[orbit216.csv](orbit216.csv) 和 [orbit288.csv](orbit288.csv) 另用每个末态的未投影分布、32 条链、8192 个样本筛查所有平移动量。Γ 的比值估计依次为 −0.339257 ± 0.000340 和 −0.276268 ± 0.000488。表中 `screen_only` 的量只作交叉检查，分母较小时尤其敏感。没有与直接验收做加权平均。两个尺寸填充不同，不能据此做同一填充下的配对有限尺寸外推。固定粒子数的配对序仍需检查长距离关联、配对密度矩阵本征值随尺寸的标度以及独立样本上固定模式的信号。变分配对参数非零本身不能判定超导。

每个目录包括可读取的 `final_params.npz`、`config.json`、`summary.json` 和训练轨迹。参数数组按原精度压缩，配置中的输入、输出改为相对路径。原始运行选项见 `config.json` 下的 `vap`，原始源码摘要见 `summary.json`。归档省略运行时检查点。以目录为新输入即可继续优化，`--resume` 仅适用于含本机检查点的原输出目录。

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
D=reference_results/fullpf_sweep
F=reference_results/fullpf_speed
PYTHONPATH=. python "$D/check_results.py"
# 以 288 格点末态再精修，写入新目录。216 格点改用 "$D/hole48"。
python run_fullpf_vap.py "$D/electron32" --output more288 \
  --momentum gamma --chains 16 --threads 1 --steps 8 --samples 256 \
  --eval-samples 4096 --raw-burn 64 --burn 6 --thin 3 --eval-burn 192 --eval-thin 4 \
  --probes 0 --correction-span 2 --balanced-probability .4 --global-filter --local-filter \
  --shift .05 --lr .015 --seed 893912 --skip-before
```

## 末态上的独立测量

每个末态都用新随机数跑了两组测量。每组 16 条链、共 512 个样本，取 ab 基底。先在 6 探针测量的选模链上确定动量和键模式，再到另一个随机种子的全求和测量上，用全部 16 条链评估同一模式。下表是第二组链的均值和条件标准误。远距离关联取固定模式在远距离位移上的解调平均，顶角部分扣除了由一体密度矩阵构造的 Wick 项。

| 固定模式复测 | 选定的 $(q_1,q_2)$ | 远距离配对关联 | 远距离顶角部分 |
|---|---|---:|---:|
| [216 格点](order216/fixed.json) | (5/6, 1/6) | −0.00103 ± 0.00203 | −0.00145 ± 0.00276 |
| [288 格点](order288/fixed.json) | (1/6, 2/3) | −0.00113 ± 0.00106 | −0.00124 ± 0.00077 |

在这些样本和模式上没有看到明确的正长程信号。两个模式是在各自尺寸和填充下选择的，不能据此排除其他通道或断言超导。选模方向的不确定性没有计入误差。要判断热力学极限，需要在相同填充、兼容动量和固定键模式下补多尺寸数据，并增加独立链长度。

- [216 格点](order216) 和 [288 格点](order288) 的 `discovery.json` 为 6 探针结果，`full.json` 为完整求和结果。两份报告各自的 `sc_*_cv` 由该次测量内部分链得到，选出的模式可能不同。上表使用跨两次测量的 `fixed.json`。
- 全求和检验得到 $\sum_k n(k)=66,104$。两个非相互作用参考态均开壳。216 格点的边界简并空间为 30 维，裸占据 28，测得 20.81 ± 0.84。288 格点为 12 维，裸占据 4，测得 6.14 ± 0.53。这里对整个简并子空间取迹。有限格点的壳层占据不能直接确定费米面的形状。
- `competition_structure.csv`、`fermi_shells.csv`、`momentum_occupation.csv`、`momentum_subspaces.csv` 和 `pair_spectrum.csv` 均来自全求和的独立测量。比较 LC、CO 和 CDW 时在同一张竞争结构因子表内读取，避免混合不同归一化。Γ 平移本征值在两组测量中都通过了逐样本残差检查。

重新测量时可换用新的种子。下面命令复现选模与固定模式复核，并生成未随归档上传的逐链矩阵。

```bash
measure_pf () {
  python measure_fullpf_vap.py "$D/$1" --output "$2" --seed "$3" \
    --chains 16 --threads 1 --origins 1 --basis ab --samples 512 --eval-burn 96 \
    --thin 4 --correction-span 2 --probes "$4" --correlation-probes "$4"
}
measure_pf hole48 measure_216_discovery 914273 6
measure_pf hole48 measure_216_full 904273 0
measure_pf electron32 measure_288_discovery 914272 6
measure_pf electron32 measure_288_full 904272 0
for n in 216 288; do
  python project_fullpf_mode.py "measure_${n}_discovery" "measure_${n}_full" \
    --independent --output "fixed$n.json"
done
```

## 如何读计时

同一台共享 CPU 机器，NumPy 2.3.5、SciPy 1.17、Numba 0.68.1，BLAS 为单线程，除标明 3 个 CPU 的测试外，计算内核也为单线程。除两次长程续算外，计时先用独立数据预热。短程重放用线程 CPU 秒，交替试验另给出实际耗时。加速比为旧版累计时间除以新版累计时间。每一行只比较相同采样和算法设置。机器调度、缓存、内存带宽、样本数和投影像数都会影响结果。

| 测量范围 | 216 格点 CPU 秒，旧 → 新 | 288 格点 CPU 秒，旧 → 新 | 数据 |
|---|---:|---:|---|
| 1024 样本，只有采样 | 44.40 → 34.13 | 182.70 → 164.34 | [walk.csv](walk.csv) |
| 同一轨迹，加上全部像的局域能 | 86.84 → 70.59 | 346.91 → 298.23 | [walk.csv](walk.csv) |
| 全求和，9 步 SR 合计 | 104.35 → 100.01 | 358.84 → 285.33 | [sr_v5.csv](sr_v5.csv) |
| 每项 6 探针，9 步 SR 合计 | 45.55 → 44.86 | 187.70 → 148.77 | [sr_v5.csv](sr_v5.csv) |
| 配对、一体密度矩阵及空间关联，两次合计 | 22.50 → 19.57 | 73.63 → 62.55 | [observables.csv](observables.csv) |
| 合成双组分轨迹和能量，三次合计 | 19.05 → 12.33 | 43.56 → 35.36 | [spin.csv](spin.csv) |

### 交替整步复测

[paired_steps.py](paired_steps.py) 为两个版本分别建立独立进程，按步轮流先运行旧版和新版。两者不同时计算。预热和进程传输均在计时区间外。每步结束检查链末态、随机数状态、接受决定、回退次数、能量和参数。此处的起点、采样预算与上表的 9 步重放不同。每次测 6 步，每步 256 个样本、16 条链，首次预热 32 轮，后续 6 轮，thin=3，合并两轮校正，开启局域和全局筛选。

| 试验 | CPU 秒，旧 → 新 | 实际秒，旧 → 新 |
|---|---:|---:|
| [216 格点，未绑核](wall216.csv) | 139.48 → 99.28 | 547.01 → 281.51 |
| [216 格点，同一 CPU](wall216pin.csv) | 118.42 → 98.75 | 330.11 → 245.92 |
| [288 格点，同一 CPU](wall288.csv) | 408.20 → 339.89 | 984.44 → 856.11 |

同核全求和时，216 格点采样的实际时间为 62.54 → 63.12 秒，能量和导数为 247.74 → 167.16 秒。288 格点则分别为 320.96 → 202.18 秒和 593.87 → 597.94 秒。优化收益会随尺寸和负载变化。两组新版全求和的主要耗时均在能量与梯度。

[control216.json](control216.json) 记录另一组分时运行的 48 步完整训练。对照 [旧版轨迹](old216_trace.csv) 和 [新版轨迹](hole48/trace.csv)，两次最终链构型和随机数状态一致，每步 E/N 最大绝对差 1.12×10⁻¹⁶ 以内，末态参数最大差 4.45×10⁻¹⁶ 以内。长程训练累计的实际时间分别为 1950.92 和 2387.33 秒，新版这次更慢。该计时包含首次调用成本，机器负载在两次运行间变化，无法将差异唯一归因于内核。不能把任何一行的加速比用作超算作业的固定折扣。

### 6 探针的单线程复测

另测了 [288 格点每项 6 探针](wall288six.csv)。同一 CPU、每步 256 个样本、交替 6 步，旧新版 CPU 时间为 188.12 → 146.00 秒，实际耗时为 452.25 → 320.26 秒。新版采样占 208.87 秒，能量与梯度占 69.95 秒。采用探针后，采样占比明显上升。探针只近似训练中的像求和，不能将它与全求和的速度差解释为同精度的内核优化。

### 3 个 CPU，每步 1024 样本

下面每项分别交替 2 步，16 条链。上下两个版本使用相同 CPU 集合，内核并行 3 线程，BLAS 仍为单线程。CPU 秒取进程累计时间，包括工作线程。实际耗时是整个 SR 步的计时，不含预热。右两列仅列出新版的实际耗时分项。

| 体系与像求和 | CPU 秒，旧 → 新 | 实际秒，旧 → 新 | 采样秒 | 能量和导数秒 |
|---|---:|---:|---:|---:|
| [216，全求和](wall216fulltri.csv) | 172.63 → 141.49 | 242.00 → 211.84 | 38.14 | 144.64 |
| [216，6 探针](wall216tri.csv) | 70.17 → 61.49 | 94.79 → 81.99 | 26.43 | 29.07 |
| [288，全求和](wall288fulltri.csv) | 551.44 → 438.06 | 747.52 → 580.77 | 177.94 | 363.13 |
| [288，6 探针](wall288tri.csv) | 227.38 → 202.73 | 330.41 → 318.43 | 170.12 | 87.76 |

在这个 288 格点对照里，新版全求和用时的 62.5% 在能量和导数上，30.6% 在采样上。使用 6 探针时，采样占 53.4%。单线程的加速比不能直接套用到多线程。两步计时只用于检查相同工作量下的开销。6 探针和全求和使用不同随机流，收敛速度和最终能量需要单独判断。若使用探针做早期搜索，可在后期用 `--full-from` 切回全求和，并保留 `--eval-probes 0` 做末态验收。

### 代码和校验范围

合并扇区选择与续算脚本后，按模块分组执行了 370 个测试，覆盖 Pfaffian 消元、普通 VMC、投影、时间反演投影的实数设计矩阵、扇区筛选和周期预训练。另以两个归档目录各启动一轮短训练，检查了 `--resume --reuse-complete` 不会改写已通过校验的末态参数和报告。另用两个目录各测试一次 1 线程和 3 线程的切换日程，8 条链，每步 64 个样本，种子 615822，第 1 步用 6 探针，第 2 步全求和。两个线程配置的末态参数、末态链构型、随机数状态和复测能量一致。

- 签名 Pfaffian 和反对称逆矩阵共用 2×2 主元消元。对 48 至 192 粒子的适用情形，复用 $A=RP$ 和 $G=P A^{-1}$，逐元素检查 $RG-I$。条件数上界、舍入估计或残差不合格时返回直接检查路径。保持 complex128，乘积中的转置不取共轭。
- 仅计算单跳所需的局部收缩。测量完整配对矩阵时按块求上三角并按反对称性补齐。零 backflow 的稀疏跳跃只收缩所需的逆矩阵行，保留起始 $\eta=0$ 处的导数。[roots.csv](roots.csv) 用每个尺寸固定的 16 个样本，四次计时取中位数。零 $\eta$ 下局域能和导数阶段分别提速 1.75 和 2.19 倍，这个数字仅针对该阶段。
- [dense_hops.txt](dense_hops.txt) 独立重建每个物理跃迁的 Fock 符号与全部平移像，共四个构型，逐构型复局域总能量的最大绝对差约 3.05×10⁻¹²。独立运行 `test_fullpf_projected_correlations.py` 的 6 个用例，包含波函数节点，最大绝对差低于 1.73×10⁻¹⁵。1024 样本重放的构型和投影对数哈希相同。短程 SR 逐步比较的所有链末态与更新决定相同，每格能量最大差 3.34×10⁻¹⁶ 以内。
- [replay_observables.py](replay_observables.py) 使用轨迹前 32 个样本、ab 通道、每样本一个原点，种子 456319 和 456320，逐元素比较配对、一体密度和关联矩阵。此处检验实现和速度，不作序参量的生产估计。
- [replay_spin.py](replay_spin.py) 使用合成复配对矩阵，固定 66+66 或 88+88 个粒子，432 或 576 个自旋轨道，在位 $U=8$，只做空间 Γ 投影。每个种子 4 条链、16 个样本。这一测试覆盖采样和能量，未进行 spinful 变分训练或自旋 SU(2) 投影。
- 基准旧版为 `1cfa83d995ded3e297d1e0977f304fc3eb56784a`。[sr_v3.csv](sr_v3.csv) 和 288 格点长程训练使用第一阶段的消元、收缩和导数内核。轨迹、观测、双组分和 216 格点长程训练使用加入配对分块的版本。两个阶段分别对应 `cde1e8e5` 和 `451c2d77` 的核心实现，期间合入的其他脚本改动不参与这些计时。[sr_v5.csv](sr_v5.csv)、[roots.csv](roots.csv) 和交替试验使用含零 backflow 路径的 `bb93be4b` 核心。v3 与 v5 的短程重放共用旧版对照，不能当作两个独立样本。

两个长程任务使用独立的源码快照。要对照归档的源文件哈希，两个快照都采用旧版的 `fullpf_symmetry.py`，以及仅增加 6 个源码哈希条目的旧版 `run_fullpf_vap.py`。当前主分支同时包含并行开发的扇区选择功能。使用当前版本续算时，应传入归档目录并新建输出。

## 重现实验

下列命令在同一终端中运行，沿用上面的 D、F 和单线程环境。完整续算中 288 格点任务在第 23 步保存后中断，按同一命令加 `--resume` 恢复。已检查恢复后前 23 步记录和配置键与中断前一致。新建任务请直接运行以下命令。

```bash
continue_pf () {
  python run_fullpf_vap.py "$F/$1" --output "$2" --steps "$3" --seed "$4" \
    --momentum gamma --threads 1 --chains 16 --samples 256 --eval-samples 4096 \
    --raw-burn 64 --burn 6 --thin 3 --eval-burn 192 --eval-thin 4 \
    --lr .015 --shift .05 --probes 0 --correction-span 2 \
    --balanced-probability .4 --global-filter --local-filter --skip-before
}
continue_pf hole_refined out216 48 192939
continue_pf electron_gamma out288 32 893185
for n in 216 288; do
  seed=193787
  if [ "$n" = 288 ]; then seed=893832; fi
  python screen_fullpf_sectors.py "out$n" --output "screen$n.csv" \
    --chains 32 --samples 8192 --threads 1 --seed "$seed" --burn 192 --thin 4 --energy
done
```

若在本地比较两个可信版本，将 `OLD` 指向旧版的 `ed_benchmark/vmc_zeroT` 绝对路径，当前目录为新版。在 Linux 上可在交替运行命令前加 `taskset -c 4`，把 4 替换为分配到的 CPU 编号。输出文件须为新文件。

```bash
NEW="$PWD"
python "$D/paired_steps.py" "$OLD" "$NEW" "$F/hole_refined" --seed 192939 --output paired216.csv
python "$D/paired_steps.py" "$OLD" "$NEW" "$F/electron_gamma" --seed 893185 --new-first --output paired288.csv
# Linux 绑核复测。CPU 编号按本机分配替换。
taskset -c 4 python "$D/paired_steps.py" "$OLD" "$NEW" "$F/hole_refined" --seed 192939 --output pin216.csv
taskset -c 4 python "$D/paired_steps.py" "$OLD" "$NEW" "$F/electron_gamma" --seed 893185 --new-first --output pin288.csv
taskset -c 4 python "$D/paired_steps.py" "$OLD" "$NEW" "$F/electron_gamma" --seed 893185 --new-first --probes 6 --output six288.csv
taskset -c 0,3,6 python "$D/paired_steps.py" "$OLD" "$NEW" "$F/hole_refined" \
  --threads 3 --steps 2 --samples 1024 --probes 0 --seed 192939 --output replay_wall216fulltri.csv
taskset -c 0,3,6 python "$D/paired_steps.py" "$OLD" "$NEW" "$F/hole_refined" \
  --threads 3 --steps 2 --samples 1024 --probes 6 --seed 192939 --output replay_wall216tri.csv
taskset -c 2,5,7 python "$D/paired_steps.py" "$OLD" "$NEW" "$F/electron_gamma" \
  --threads 3 --steps 2 --samples 1024 --probes 0 --seed 893185 --new-first --output replay_wall288fulltri.csv
taskset -c 2,5,7 python "$D/paired_steps.py" "$OLD" "$NEW" "$F/electron_gamma" \
  --threads 3 --steps 2 --samples 1024 --probes 6 --seed 893185 --new-first --output replay_wall288tri.csv
PYTHONPATH="$NEW" python "$F/check_dense.py"
for run in hole_gamma electron_gamma; do
  PYTHONPATH="$OLD" python "$F/replay.py" "$F/$run" --output "base_$run.npz"
  PYTHONPATH="$NEW" python "$F/replay.py" "$F/$run" --compare "base_$run.npz" --output "new_$run.npz"
  for seed in 858216 858217 858218; do
    for p in 0 6; do
      id="${run}_${seed}_$p"
      PYTHONPATH="$OLD" python "$F/replay_sr.py" "$F/$run" --seed "$seed" --probes "$p" --output "old_$id.npz"
      PYTHONPATH="$NEW" python "$F/replay_sr.py" "$F/$run" --seed "$seed" --probes "$p" --output "new_$id.npz" --compare "old_$id.npz"
    done
  done
  for seed in 456319 456320; do
    id="${run}_$seed"
    PYTHONPATH="$OLD" python "$D/replay_observables.py" "$F/$run" "base_$run.npz" --seed "$seed" --output "obs_$id.npz"
    PYTHONPATH="$NEW" python "$D/replay_observables.py" "$F/$run" "base_$run.npz" --seed "$seed" --compare "obs_$id.npz" --output "obs_new_$id.npz"
  done
  PYTHONPATH="$OLD" python "$D/replay_roots.py" "$F/$run" "base_$run.npz" --output "roots_$run.npz"
  PYTHONPATH="$NEW" python "$D/replay_roots.py" "$F/$run" "base_$run.npz" --compare "roots_$run.npz" --output "roots_new_$run.npz"
done
for seed in 435533 435534 435535; do
  PYTHONPATH="$OLD" python "$D/replay_spin.py" --seed "$seed" --output "spin_$seed.npz"
  PYTHONPATH="$NEW" python "$D/replay_spin.py" --seed "$seed" --compare "spin_$seed.npz" --output "spin_new_$seed.npz"
done
```
