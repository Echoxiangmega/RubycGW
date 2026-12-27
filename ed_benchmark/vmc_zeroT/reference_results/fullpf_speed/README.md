# Ruby 全空间 Pfaffian 的采样提速、对称性恢复和独立复测

这里保存可直接继续计算的参数、完整训练轨迹、分项基准和复测记录。物理算例采用 spinless Ruby，t = 1、t₁ = −0.5、t₂ = +0.5、V = 4，三角形内密度相互作用。F 的所有反对称矩阵元均可独立优化，使用四层 Jastrow 和 bond backflow。有限环面的形状决定允许的动量，不绑定任何超胞参数。Γ 是多体总动量，配对质心动量另行测量。

![相同轨迹的 CPU 用时和 216 格点的训练对照](comparison.png)

左图按每 1024 个样本换算，计入预热，右图用首次独立验收。新链复核列在下文。

## 直接使用保存态

在 `ed_benchmark/vmc_zeroT` 运行。依赖、扇区、续算选项和采样公式见[对称性恢复说明](../../README_FULLPF_VAP_zh.md)。先用短命令确认工作流。训练和高精度验收应分别提高样本数。

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
d=reference_results/fullpf_speed

# 从未投影的 216 格点末态出发，先量 Γ，再在 Γ 中优化
python run_fullpf_vap.py "$d/hole_raw" --output example_gamma --momentum gamma \
  --threads 1 --chains 16 --steps 20 --samples 256 --eval-samples 2048 \
  --raw-burn 64 --eval-burn 192 --eval-thin 4 --thin 3 --burn 6 \
  --lr .02 --shift .05 --seed 812314 --balanced-probability .4 --correction-span 2 \
  --global-filter --local-filter --probes 6 --full-from 15

# 改输入目录即可在投影结果上继续优化，下面仅做一次独立全求和测量
python run_fullpf_vap.py "$d/electron_gamma" --output check_gamma --momentum gamma \
  --steps 0 --threads 1 --chains 32 --eval-samples 4096 --raw-burn 64 \
  --eval-burn 192 --eval-thin 4 --correction-span 2 --balanced-probability .4 \
  --global-filter --seed 793110
```

| 输入目录 | 格点与粒子 | 保存的状态 |
| --- | --- | --- |
| [hole_raw](hole_raw) | 216，66 | 11/36，`lc_opposite` 起步的 48 步普通 SR |
| [hole_control](hole_control) | 216，66 | 从 hole_raw 再做 20 步普通 SR |
| [hole_long](hole_long) | 216，66 | 同一普通轨迹延长至追加 128 步 |
| [hole_gamma](hole_gamma) | 216，66 | 从 hole_raw 追加 20 步 Γ VAP |
| [hole_refined](hole_refined) | 216，66 | 在 hole_gamma 上再做 20 步完整 Γ SR |
| [pair_raw](pair_raw) | 216，66 | 11/36，`pair_e_k` 起步的 48 步普通 SR |
| [pair_long](pair_long) | 216，66 | 从 pair_raw 追加 128 步普通 SR |
| [pair_gamma](pair_gamma) | 216，66 | 从 pair_raw 追加 20 步 Γ VAP |
| [electron_gamma](electron_gamma) | 288，104 | 13/36，上一轮 Γ 40 步末态再追加 12 步 Γ VAP |

每个目录的 `final_params.npz` 仅存基底参数 θ，参数字节的 SHA-256 与 `summary.json` 一致。投影信息保存在 `config.json`。用 `run_fullpf_vap.py` 切换训练阶段时完整指定新投影，测量用 `measure_fullpf_vap.py` 自动读取该态的投影。普通测量程序直接读取 θ 会测到基底态。这里提供跨任务热启动，原地 `--resume` 还需要本地训练产生的链和随机数检查点。

- `bash "$d/reproduce_hole.sh" new_fit` 从头执行 216 格点普通训练、扇区扫描、Γ 优化和普通对照。普通路线的 20、100、128 步各自留档，续算沿用同一条轨迹。
- `bash "$d/recheck_saved.sh" new_energy energy` 从归档参数重新起链、核对两个掺杂下的末态和扇区能量。`bash "$d/recheck_saved.sh" new_pair order` 做两次独立配对测量，再把第一次选出的模式固定到第二批链。目录名需未使用。全求和计算较慢。
- `PYTHONPATH=. python "$d/check_raw.py" check.csv` 检查普通局域能量与恒等投影，并比较六组种子下局域预筛开与关的统计。`--seeds 0` 仅做第一项。
- [上一轮固定初态对照](../fullpf_vap/README.md)含另三个尺寸的电子掺杂训练。下文旧版基准使用那一轮的参数，哈希在每份表里。复测本目录的新保存态时数值会不同。

## 216 格点空穴掺杂

6 × 6 原胞，填充 11/36。初始种子仅设定初值，不约束优化后的环流、配对或平移。普通波函数的 [36 个动量扇区](hole_sectors.csv) 中，Γ 权重为 0.60295 ± 0.00272，普通分布的投影比值估计给出 −0.23651 ± 0.00063。选 Γ 是因为这个起点与它的重叠较大，尚未对所有扇区做 VAP。

两路均用单线程、16 条链，每步 256 个样本，步长 0.02，shift 0.05。逐次投影校正最多跨两轮原始跳跃。Γ 前 14 步分别用 6 点抽样估计能量与导数，最后 6 步完整求和。普通对照用同一程序的 `--momentum off`。两路训练和前后验证共用相同的种子设置，验证与训练用不同的流。

| 方法 | 追加步数 | 训练墙钟秒 | 独立验收 E/N | 能量 split R-hat |
| --- | ---: | ---: | ---: | ---: |
| Γ PAV | 0 | 0 | −0.234971 ± 0.001297 | 1.007 |
| 普通 SR | 20 | 84.8 | −0.230097 ± 0.001310 | 1.004 |
| 普通 SR | 100 | 303.6 | −0.242003 ± 0.000781 | 1.001 |
| 普通 SR | 128 | 392.1 | −0.244618 ± 0.000953 | 1.003 |
| Γ VAP | 20 | 352.4 | −0.260522 ± 0.000960 | 1.005 |

[逐项计时](training.csv)为训练各步合计，包含首步，不计独立能量验收、写盘及中断。时间来自共享 CPU，100 和 128 步对照的实际耗时位于 Γ 20 步的两侧。三条普通数据取自同一条优化轨迹。表中误差为 2048 个样本的链间标准误，不包含初态、优化随机流、未充分热化等系统误差。直接比较同一步数会高估投影的单位时间收益。

[普通态独立验收](raw216.csv)中，48 步末态的第一次短测为 −0.229778 ± 0.000838，明显低于多种子结果。原样重放短测时，普通局域能量与恒等投影逐样本最大绝对差为 2.84 × 10⁻¹⁴。重用相同链和随机数状态[追加八批样本](continuation216.csv)，累计 18,432 样本得到 −0.226371 ± 0.000455。可在 `check_raw.py` 命令上加 `--extend continuation.csv` 重放。

另用 6 组新种子，各 32 条链、8192 样本。关闭局域预筛为 −0.225671 ± 0.000362，开启为 −0.225444 ± 0.000262。开减关的配对差为 +0.000227 ± 0.000493。这里的误差按六个种子间的标准误计算。没有观测到显著的预筛偏移，单次短测的误差也未覆盖不同随机流的全部波动。

### 换一个起点

运行 `bash "$d/reproduce_hole.sh" pair_fit pair_e_k`。使用相同模型和步数表，改用 `pair_e_k` 和新的随机种子。这里的 K 仅指定初始配对结构，[普通态的 Γ 权重](pair_sectors.csv)仍达 0.4743 ± 0.0040。未经投影的 48 步末态为 −0.206227，直接投影得到 −0.215189 ± 0.000880。

| 同一基底再优化 | 训练墙钟秒 | 2048 样本验收 E/N | split R-hat |
| --- | ---: | ---: | ---: |
| 普通 SR，128 步 | 340.2 | −0.224521 ± 0.000964 | 1.003 |
| Γ VAP，20 步 | 234.3 | −0.237194 ± 0.001269 | 1.013 |

两路采用不同训练和验收流，Γ 减普通为 **−0.012673 ± 0.001593**。两个起点上 Γ VAP 都比各自的普通长程对照能量低，但换起点引起的末态能量差更大。`lc_opposite` 初值的 Γ 末态更低，不能凭初值标签判定最终相。这里只测试了两个初值，不能宣称已找到全局最优变分态。

### 在 Γ 末态上完整精修

另从 `hole_gamma` 起步，用完整能量和导数再做 20 步 Γ SR。第二段改用步长 0.015，新随机流，保留每步 256 样本。末态单独起链用 4096 样本验收。下方原 20 步对照及其配对表保持不变，另列精修末态的独立测量。

```bash
python run_fullpf_vap.py "$d/hole_gamma" --output refine_gamma --momentum gamma \
  --threads 1 --chains 16 --steps 20 --samples 256 --eval-samples 4096 \
  --raw-burn 64 --eval-burn 192 --eval-thin 4 --thin 3 --burn 6 --lr .015 --shift .05 \
  --seed 192338 --probes 0 --correction-span 2 --balanced-probability .4 \
  --global-filter --local-filter --skip-before
```

20 次更新均接受，训练实耗 310 秒，其中采样 81 秒，能量与导数 213 秒，SR 求解 3 秒，步长控制 14 秒。E/N 为 **−0.295804 ± 0.000705**，split R-hat 1.008，能量 ESS 约 1472，方差每格点 0.166。相对精修前 4096 样本的新链验收，变化为 −0.036173 ± 0.001115。两个阶段的步长、训练预算和参数都不同，不能把全部收益归因于切换完整求和。最后阶段仍在降能量，未证实收敛。

同一末态关闭局域预筛、更换种子，用 32 条链、2048 个样本[直接复测](recheck_refined.json)得到 −0.297252 ± 0.001006，split R-hat 为 1.024，比首次验收高，建议进一步延长链。另用 [8192 样本普通链重投影](after_refined.csv)估得 −0.297519 ± 0.000514，Γ 权重 0.5833 ± 0.0037。两次直接法相差约 1.18 个合并标准误，未对三次结果择低或合并。

精修后另做[配对与壳层测量](order_refined)。用第一阶段保留的旧模式 Q = (1/3, 5/6)，扣 Wick 后远距关联为 −0.00328 ± 0.00217。另在精修态的新发现链上选出 Q = (1/6, 2/3)，其初筛留出远距顶角为 +0.00509 ± 0.00272。冻结该模式后换用完整求和的 16 条新链，远距顶角变为 +0.00102 ± 0.00183。初筛中的正相关没有在独立复测中得到确认。两者的复系数和独立结果分别见 [previous_mode.json](order_refined/previous_mode.json) 和 [refined_mode.json](order_refined/refined_mode.json)。[完整测量](order_refined/complete.json)的动量占据数之和为 66，裸边界壳期望粒子数 24.92 ± 0.38，满壳与空壳占据差 0.861 ± 0.038。

复测时先用 `recheck_saved.sh new_pair order` 得到原模式，再执行下面的命令。两个固定模式共用同一批新链，不能当作两次独立重复。

```bash
python run_fullpf_vap.py "$d/hole_refined" --output refine_check --momentum gamma \
  --steps 0 --threads 2 --chains 32 --eval-samples 2048 --raw-burn 64 --eval-burn 192 \
  --eval-thin 4 --correction-span 2 --balanced-probability .4 --global-filter --seed 194513
python screen_fullpf_sectors.py "$d/hole_refined" --output after_refined.csv \
  --chains 32 --samples 8192 --threads 2 --seed 839019 --burn 192 --thin 4 --energy
common=(--chains 16 --origins 1 --basis ab --samples 1024 --thin 4 --eval-burn 192 --correction-span 2)
python measure_fullpf_vap.py "$d/hole_refined" --output refine_discovery \
  --threads 1 --probes 6 --seed 924778 "${common[@]}"
python measure_fullpf_vap.py "$d/hole_refined" --output refine_complete \
  --threads 2 --probes 0 --seed 970888 "${common[@]}"
python project_fullpf_mode.py new_pair/order216 refine_complete --independent --output previous_mode.json
python project_fullpf_mode.py refine_discovery refine_complete --independent --output refined_mode.json
```

## 288 格点电子掺杂

`fullpf72` 的 2 × 2 倾斜环面，共 48 个原胞，104 个粒子。从上一轮 `pair_e_k` 的 Γ 末态（θ 哈希前缀 `bc7558c0`）再训练 12 步，前 8 步用 8 点抽样，最后 4 步精确求和，均接受更新。步长 0.015，shift 0.05，每步 256 样本，16 条链。训练实耗 819 秒，其中采样 337 秒、能量和导数 405 秒、SR 求解 5.7 秒、步长控制 71 秒。投影后的能量与导数也值得优化。

本轮前后各用 2048 个样本完整验收，E/N 从 −0.261367 ± 0.000912 到 −0.266676 ± 0.000801。上一轮用 4096 个样本对**同一个起点**量得 −0.262522 ± 0.000592。末态换用普通分布做轨道投影得到 −0.264266 ± 0.000539，与首次末测相差约 2.5 个合并标准误。下面保留独立复测，避免挑选最低的能量。

## 固定末态后用新链复核

直接投影链用 [32 条新链](validation.json)，关闭局域预筛，普通预热 64、投影热化 192、间隔 4、校正跨度 2，完整计算所有像。两路使用不同随机流。另一种估计从优化后基底的普通分布出发，8192 样本，逐个轨道计算投影分子与分母。该比值估计有有限样本偏差，只作交叉检查，不和直接验收求平均。

| 固定参数 | 直接法样本 | 直接法 E/N | split R-hat | 能量 ESS 估计 | 普通分布重新投影 E/N |
| --- | ---: | ---: | ---: | ---: | ---: |
| 216，普通 +128 步 | 8192 | −0.246182 ± 0.000505 | 1.001 | 5828 | 无投影 |
| 216，Γ +20 步 | 4096 | −0.259631 ± 0.000864 | 1.008 | 1639 | [−0.260767 ± 0.000627](after216.csv) |
| 288，Γ +12 步 | 4096 | −0.265077 ± 0.000545 | 1.011 | 1488 | [−0.264266 ± 0.000539](after288.csv) |

216 格点 Γ 减普通 128 步为 **−0.013450 ± 0.001000**，两者能量方差每格点分别为 0.270 和 0.336。288 格点新投影链的结果比首次末测高 1.65 个合并标准误，比普通链重投影低 1.06 个合并标准误。投影权重约 0.166，复测时建议保留独立链和不同估计方式。

## 费米壳层和配对

[216 格点](order216)采用 `hole_gamma`，[288 格点](order288)采用 `electron_gamma`。每个状态独立跑两次，每次 1024 样本、16 链，原始预热 64，投影热化 192，间隔 4，每样本随机取一个原胞为原点，覆盖全部相对位移。采用 `ab` 的 27 种有向键。保持费米反对称性，不施加赝自旋 SU(2)。

1. `discovery.json` 每次用 6 点抽样估计观测量分子，采样权重及分母完整求和。用前 8 条链选择质心动量和模式，后 8 条链做留出检验。
2. `fixed.json` 保存上一步选定的动量、全部复系数，及新种子生成的 16 条链在这个固定模式下的完整投影结果。对应 `project_fullpf_mode.py --independent`。下表使用这份文件。远距取最短周期距离至少为最大距离的 75%，排除重叠支撑后，两例各剩 17 个位移。
3. `complete.json` 和相邻的配对 CSV 在第二批样本上重新分为发现、留出两半，自行选峰。两批选出的峰并不一致。所以 CSV 中的 `pair_distance` 与 `fixed.json` 测量的模式可能不同。矩阵中间文件 `pair_blocks.npz` 由复测脚本生成，不放入仓库。

| 填充和格点 | 固定配对 Q | 模式权重 / 原胞 | 扣 Wick 后 | 远距关联 | 扣 Wick 后远距关联 |
| --- | --- | ---: | ---: | ---: | ---: |
| 11/36，216 | (1/3, 5/6) | 0.01461 ± 0.00068 | 0.00126 ± 0.00078 | 0.00103 ± 0.00139 | 0.00105 ± 0.00152 |
| 13/36，288 | (3/4, 1/4) | 0.01103 ± 0.00091 | 0.00200 ± 0.00079 | −0.00086 ± 0.00094 | −0.00054 ± 0.00106 |

权重包含零距离和短距离关联。288 格点的扣背景总权重有信号，但远距部分和零相容。当前没有在这两个模式下分辨出长程配对序，不能排除其他通道或更弱的长程序。两例的填充不同，不能相互做尺寸标度。要判断超导，需要同一填充、相容动量和同一组模式下，检查配对矩阵最大本征值是否随原胞数增长，以及远距关联在增加尺寸后是否保持非零。

| 格点 | Σ n(k) | 裸边界壳占数 / 容量 | 该壳相互作用态占数 | 满壳与空壳占据差 | Tr(G²) / Nf |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 216 | 66 | 28 / 30 | 25.36 ± 0.38 | 0.929 ± 0.030 | 0.972 ± 0.037 |
| 288 | 104 | 4 / 12 | 5.26 ± 0.20 | 0.680 ± 0.049 | 0.899 ± 0.032 |

一体统计用完整求和的第二批样本。每个组态固定粒子数，程序用所有原点的对角元落实粒子数求和。简并壳层取迹。满壳与空壳间隔分别为 0.343 和 0.193，有限间隔上的占据差不能直接解释为费米面跃变。非零 Q 的一体相干权重总和分别为 0.005 ± 0.031、0.020 ± 0.030，与 Γ 态的平移对称性相容。216 格点第一批短测的归一化纯度为 1.009 ± 0.064，保留原值及误差，不截断到 1。

## 同一轨迹下的提速

在旧版 [803505d5](https://github.com/Echoxiangmega/RubycGW/commit/803505d5cce8a308ad1ac6e4eff0f60405587eca) 和新版 [79cd2510](https://github.com/Echoxiangmega/RubycGW/commit/79cd251041320894b3f3550b3c96540b0cce53db) 分别载入相同的历史 Γ 参数。使用单线程、16 条链、相同随机数，开全局预筛、关局域预筛，校正间隔 1，能量完整求和。下表为预热编译后的单线程 CPU 秒，包括抽样、重复组态合并和局域能量，未计导数、SR 和写盘。

| 格点 | 长测样本 | 旧版采样 + 能量 | 新版采样 + 能量 | 合计加速 | 另三种子交替计时，旧 → 新 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 72 | 4096 | 6.00 + 4.94 | 4.28 + 4.51 | 1.24× | 3.56 → 3.38 |
| 216 | 1024 | 39.91 + 38.12 | 35.25 + 37.58 | 1.07× | 19.14 → 15.71 |
| 288 | 1024 | 126.70 + 102.66 | 84.28 + 81.40 | 1.38× | 60.48 → 48.08 |

[12 组逐项记录与数组哈希](replay.csv)共覆盖 12,288 个样本，逐个比较了占据、全部像的复对数振幅和复局域能量，三项的最大绝对差均为 0。该结果限于这些轨迹和本机数值库。它不表示新旧优化轨迹在所有硬件或开启新选项后逐位相同。短测交替运行新旧版，种子 950012–950014，burn 32，72 格点每链 96 帧，其余 16 帧。长测种子 945282，burn 128，thin 4。用 [replay.py](replay.py) 在两个独立 Python 进程复验，同一个 `RUN` 可用本目录的 `electron_gamma` 做新测试。

```bash
# OLD 和 NEW 均指向对应版本的 ed_benchmark/vmc_zeroT 绝对目录
script="$NEW/reference_results/fullpf_speed/replay.py"
RUN="$NEW/reference_results/fullpf_speed/electron_gamma"
PYTHONPATH="$OLD" python "$script" "$RUN" --output old.npz
PYTHONPATH="$NEW" python "$script" "$RUN" --output new.npz --compare old.npz
```

### 包含 SR 的整步对照

[逐步时间与校验值](sr_replay.csv)用本目录的 `hole_gamma` 和 `electron_gamma` 重放。与上面的长测不同，这里计入了能量导数、求解和步长控制。单线程，16 条链，每步 128 个样本，每组连续更新 3 步。第一步 burn 32，之后 burn 4，thin 2，跨度 1，无局域预筛。先完整预热一次，随后更换随机流重新起链。时钟为调用线程 CPU 时间，表中是三步合计。样本及步数用于计时，不作物理验收。

| 格点 | 训练求和 | 旧版 CPU 秒 | 新版 CPU 秒 | 合计加速 | 新版采样 | 新版能量和导数 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 216 | 完整 | 21.04 | 20.42 | 1.03× | 5.26 | 14.00 |
| 288 | 完整 | 74.47 | 65.75 | 1.13× | 24.31 | 37.55 |
| 216 | 6 点 | 11.37 | 8.07 | 1.41× | 4.83 | 2.33 |
| 288 | 6 点 | 34.51 | 29.92 | 1.15× | 21.19 | 5.30 |

在同一预算内比较两个版本，更新接受标记和每步末的链组态全部一致。两种尺寸的全求和训练 θ 和训练能量逐步相同。6 点训练的最大参数差 1.11 × 10⁻¹⁶，最大能量差 1.67 × 10⁻¹⁶。表中的两级预算使用不同的 SR 度量，不能从单步时间推算达到同等精度需要多久。216 格点完整求和的改进很小，不宜据此作普遍的提速承诺。

```bash
# 与上段相同，OLD、NEW 指向两个版本的 vmc_zeroT 目录
script="$NEW/reference_results/fullpf_speed/replay_sr.py"
RUN="$NEW/reference_results/fullpf_speed/electron_gamma"
PYTHONPATH="$OLD" python "$script" "$RUN" --output sr_old.npz --probes 0
PYTHONPATH="$NEW" python "$script" "$RUN" --output sr_new.npz --probes 0 --compare sr_old.npz
```

### 采样控制的取舍

[局域预筛](local_filter.csv)在 [eb5cd34b](https://github.com/Echoxiangmega/RubycGW/commit/eb5cd34b29f0b4ada29c4b7b95f7a101c42cf14c) 上用上一轮 13/36 未投影末态，三组种子，16 条链，每组 1024 个样本，burn 96，thin 3。比较 `--local-filter` 开关。先用 Jastrow 部分筛去一部分局域提议，再计算 Pfaffian 比值。两步满足详细平衡，接受率与自相关会变。下表秒数仅计采样，效率用三次的估计 ESS 总和除以 CPU 总秒数。

| 格点 | 采样秒，关 → 开 | 能量 ESS/秒 | 三角形内粒子对数 ESS/秒 | CO 投影 ESS/秒 |
| ---: | ---: | ---: | ---: | ---: |
| 72 | 0.560 → 0.415 | 1510 → 2152 | 1045 → 1114 | 905 → 1351 |
| 216 | 7.532 → 5.001 | 118.6 → 127.2 | 100.5 → 92.0 | 42.0 → 49.6 |
| 288 | 16.274 → 12.857 | 31.3 → 44.2 | 28.7 → 38.9 | 22.2 → 33.7 |

288 格点上预筛掉了 31.4% 的局域提议，整体接受率从 0.288 降到 0.257。216 格点上三角形内粒子对数的 ESS/秒变小。这一项是密度统计，与超导配对关联无关。以目标观测量的精度选参数，默认保留关闭。

[校正间隔实验](scan288.csv)使用 [d2c046ef](https://github.com/Echoxiangmega/RubycGW/commit/d2c046ef847502b09ea64ad5a533b37a5e8a4ddf) 的 288 格点历史 Γ 参数。三次均值，每次单线程，16 条链，burn 64，thin 4，512 样本。每个校正间隔内的完整能量和抽样能量使用同一批组态，表中两列均含相应采样时间。

| `--correction-span` | 完整能量 CPU 秒 | 两次独立 4 点抽样 CPU 秒 | 完整 E/N | 完整能量最大 split R-hat |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 102.80 | 63.42 | −0.261179 ± 0.000870 | 1.084 |
| 2 | 70.57 | 41.41 | −0.263907 ± 0.000982 | 1.063 |
| 4 | 46.84 | 29.59 | −0.262182 ± 0.000928 | 1.134 |

延长校正间隔可减少投影评估，接受判据仍用全部像。短链的混合有差异，不能把这些计时当成相同误差的加速倍数。保留默认值 1。4 点能量抽样只做初筛，正式验收用 `--eval-probes 0`。另见 [72 格点](scan72.csv)、[216 格点](scan216.csv) 和 [216 格点长热化复测](warmlong216.csv)。216 格点间隔 4 的短测为 −0.289637 ± 0.000472，增加到 burn 256、每次 2048 样本后，两次均值为 −0.290420 ± 0.000350。

```bash
# RAW 和 G 指向同一尺寸的普通、Γ 末态，下例对应大尺寸
python benchmark_fullpf_mixing.py "$RAW" --output mixing.json --mixtures .01,.4 \
  --compare-local-filter --global-filter --samples 1024 --chains 16 --threads 1 \
  --repeat 3 --rng-seed 932310 --burn 96 --thin 3
python benchmark_fullpf_vap.py "$G" --threads 1 --chains 16 --samples 512 \
  --burn 64 --thin 4 --spans 1 2 4 --budgets 0 4 --balanced-probability .4 \
  --global-filter --repeats 3 --seed 823113 --output compare.csv
```

### 固定自旋粒子数的空间投影

[独立内核基准](spin_replay.json)使用合成的复 Pfaffian，两个自旋跃迁相同，只有在位 U = 8。固定 N↑、N↓ 后做空间 Γ 投影，4 条链、16 个样本，单线程三次重放。合并采样与能量评估可复用各像振幅并合并重复组态。216 格点（432 轨道，66 + 66）由 4.01 降至 2.98 CPU 秒。288 格点（576 轨道，88 + 88）由 11.08 降至 7.68 CPU 秒。逐个复局域能量的最大差为 0。这里只验证采样、能量和投影内核，未做 spinful SR、总自旋投影或 spinful 相图计算。

```bash
python benchmark_fullpf_orbitals.py --fixed-sz --energy-u 8 --threads 1 \
  --chains 4 --samples 16 --global-filter --local-filter --correction-span 2 \
  --projection-timing 3 --output spin.json
```

### 一体密度矩阵分析

[费米壳层和相干性测时](fermi_speed.csv)采用上述两份独立测量的 16 条链矩阵。用全部链的一体矩阵之和和单条链的傅里叶变换计算跨链内积，不保存所有链的动量矩阵。依次删除一条完整链，先对目标 Q 求和再估算误差。校验了与实空间内积的一致性。

| 格点 | 旧 → 新临时峰值 MiB | 旧 → 新 CPU 毫秒 | 既有动量表最大差 |
| ---: | ---: | ---: | ---: |
| 216 | 13.90 → 4.66 | 52.1 → 44.7 | 2.22 × 10⁻¹⁶ |
| 288 | 24.72 → 8.14 | 86.1 → 77.2 | 4.44 × 10⁻¹⁶ |

仅计 `fullpf_fermi.characterize`。时间取预热后交替测量七次的中位数，额外峰值由 tracemalloc 单独测得，排除输入和进程原有内存。抽样、配对测量与 SR 用时远大于该后处理。

## 回归测试

在 `ed_benchmark/vmc_zeroT` 下运行 `PYTHONPATH=. python reference_results/fullpf_speed/check_dense.py`，可独立核对保存态的局域能量。对两个尺寸各取两个组态，逐个枚举哈密顿量允许的跃迁，按两个格点之间的占据数显式加上 Fock 符号。对每个排序后的新组态重新求所有平移像的完整复 Pfaffian，再与快速相干局域能量比对。216 格点两个组态分别检查 206、226 条跃迁，最大绝对差 6.13 × 10⁻¹³ 以内。288 格点分别检查 336、322 条跃迁，最大绝对差 3.12 × 10⁻¹² 以内。这里只抽查实现的一致性，不能取代独立能量验收。

在仓库根目录执行以下命令。本轮 343 个相关测试全部通过，环境中有一条来自 AnyIO 的 pytest 弃用警告。测试覆盖带费米符号的小系统 Fock 空间投影、节点与能量导数、跨版本断点、抽样校正、费米壳层、固定自旋粒子数的空间投影等。用 Bash 本地运行了两阶段 Slurm 脚本，确认重复相同步数时可复用两份验收，增加目标步数时仅对目标阶段追加优化。未向超算提交作业。另用上一轮 72 格点未投影检查点在新版恢复到原有第 32 步，4096 样本验收的能量、虚部、方差、链间误差和参数哈希与旧结果一致。

```bash
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q \
  tests/test_fullpf_production.py tests/test_unrestricted*py \
  tests/test_slater72_fullpf_workflow.py tests/test_periodic72*py tests/test_fullpf_vap.py
```
