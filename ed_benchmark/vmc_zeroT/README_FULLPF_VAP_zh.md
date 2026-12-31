# 从无约束 Pfaffian 末态做对称性恢复和再优化

[全空间 PF 的投影计时、节点检查和跨版本续算](reference_results/fullpf_rows_20270101/README.md)
包含 288 格点、88 粒子时 LC 和 CO 两个初态在 Γ 和 (0, 1/2) 的整步核对。

[逐格点自由参数的整步计时和续算复核](reference_results/fullpf_vector_20261231/README.md)
比较相同扇区和样本数下的采样、局域能与梯度、SR 和步长控制，另列受限参数化的结果。

[216 和 288 格点继续优化后的参数、速度对照及复核命令](reference_results/fullpf_sweep/README.md) 包含无超胞约束的 Γ 末态、相同随机流的整步计时、独立扇区筛查，以及固定双组分的内核测试。

[可直接使用的参数和测试结果](reference_results/fullpf_speed/README.md) 包含 216 格点从普通末态启动 Γ VAP 的完整脚本、288 格点精修结果，以及固定配对模式后的独立复测。

在本目录运行。沿用 spinless Ruby t–V 模型、真实有限环面和原来的全空间 F、Jastrow 与 bond backflow。参数不做超胞绑定。输入为包含 `config.json` 和 `final_params.npz` 的单次训练目录，通常以 `/sr` 结尾。保留原目录，输出到新目录。依赖和原有 fused 路径一致，需 Numba、NumPy、SciPy，建议安装 threadpoolctl。

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
# RAW=/path/to/.../sr
python screen_fullpf_sectors.py "$RAW" --point --threads 3 --output weights.csv
python run_fullpf_vap.py "$RAW" --output pav_G --momentum gamma --steps 0 --threads 3
python run_fullpf_vap.py "$RAW" --output vap_GE --momentum gamma --point E \
  --steps 24 --samples 512 --eval-samples 4096 --threads 3 --chains 16
```

- 先看 `weights.csv`。每个 `point=none` 行给出该多体总动量的总权重，全体动量之和为 1。加 `--point` 后，兼容的 q 下再分解为 A1、A2、E，三者之和等于同一 q 总权重。对每个原始样本在其完整轨道上作条件平均，独立链间估计误差。权重只说明从该起点能投出多少，不能替代能量比较。种子的配对动量和多体总动量是不同量。
- `--steps 0` 仅投影后测量（PAV）。正步数用投影波函数的模平方、局域能量、对数导数和 SR 度量重新优化（VAP）。默认用独立链测前后能量。可用 `--skip-before` 跳过前测，`--initial` 改读原始初值。
- `--momentum gamma|K|Kp|M|q1,q2|off` 使用原胞倒格矢分数坐标，K 为 (1/3,1/3)，Kp 为 (2/3,2/3)。off 跳过平移投影。平移本征值为 exp(−2πi q·R)。`--point none|c3|c3+|c3-|A1|A2|E` 中 C3 本征值依次为 1、exp(+2πi/3)、exp(−2πi/3)。A1、A2 为 C3v 的镜面偶、奇一维表示，E 是整个二维表示的中心投影。E 不指定双重态内部方向。仅支持经模型和边界验证的普通置换。
- `--tr --phase 0.3` 在实表示和自反动量下取 Re[exp(i phase) Φ]，相位以弧度计。在零磁场、实跃迁的 spinless 占据基底上实现。单独的 K、Kp 或复 C3 表示不能同时施加此约束。A1/A2 的 `tr_phase` 使初始实部权重最大。掺杂后未强加赝自旋 SU(2)。
- 可以把上一步 PAV/VAP 输出目录作为下一步输入。读取其中的全空间基底参数，按**新命令完整指定**目标。例子中从 Γ 续到 Γ–E 时应同时给出 `--momentum gamma --point E`。投影在每次求值时施加，保存的 θ 需要配合 `config.json` 中的 projection 使用。
- 重复同一 VAP 命令并加 `--resume`、增大 `--steps` 即可续算到指定总步数。每步原子性保存 θ、链、随机数状态和轨迹。改变目标或学习率时用新目录热启动。
- `before.json` 和 `summary.json` 提供独立能量、每格点链间误差、能量 ESS 估计和 split R-hat。`trace.csv` 中的训练能量和重加权 ESS 仅用于监测更新。应检查热化、多个随机种子、验证能量和统计误差。原始波函数的序参量不沿用到投影结果。

## 避免重复验收

在超算上恢复两阶段任务时，可设 `REUSE_COMPLETE=1`，等价于在有检查点的 VAP 阶段加 `--resume --reuse-complete`。已经完成且配置一致的阶段直接读取原验收结果，不再跑一遍末测链。默认仍重新验收。该选项不会把旧报告算成新样本，也不跳过未完成的目标阶段。序参量测量的输出仍需使用新目录。

程序先校验原始参数、模型、投影、训练选项和随机数检查点。每次正常结束训练后，最后写出 `validation_record.json`，核对配置、检查点、前测（若有）、末态参数和验收报告的文件哈希。只有请求步数已完成、代码哈希一致且所需前测齐全时才复用。增加步数会继续优化，缺少记录的旧任务会正常验收并生成记录。改变种子或投影请用新目录热启动。

## 200 格点以上的两段训练示例

[72、216、288 格点对照和分项计时](reference_results/fullpf_vap/README.md)使用相同尺寸下的同一个起点。216 格点从 Γ 末态继续同样的 12 步时，6 点抽样训练较快，末态能量高于全求和训练。建议先在多个扇区初筛，保留低能且统计可靠的候选，末段用全求和并独立验收。以下命令给出 216 格点实例的两阶段参数。第一段用于较快探索，第二段使用完整能量和导数，保持相同的总动量。若需比较点群表示，应另开输出目录，从同一个第一段末态启动，保留相同步数的 Γ 对照。

```bash
# RAW 指向未投影训练末态的目录
python run_fullpf_vap.py "$RAW" --output gamma_rough --momentum gamma \
  --threads 3 --chains 32 --steps 48 --samples 512 --eval-samples 4096 \
  --burn 6 --thin 2 --eval-burn 128 --eval-thin 4 --balanced-probability .4 \
  --lr .02 --shift .05 --seed 923578 --probes 6
python run_fullpf_vap.py gamma_rough --output gamma_full --momentum gamma \
  --threads 3 --chains 32 --steps 12 --samples 256 --eval-samples 1536 \
  --raw-burn 64 --burn 6 --thin 3 --eval-burn 64 --eval-thin 4 \
  --balanced-probability .4 --global-filter --lr .015 --shift .05 --seed 384710 --probes 0
```

复核最后一组参数有两种互补方式。用 `run_fullpf_vap.py gamma_full --momentum gamma --steps 0` 加新的输出目录和随机种子，直接对投影态起链。也可用 `screen_fullpf_sectors.py gamma_full --energy --output check.csv` 在基底的普通链上重新估计投影能量。两者都要看链间不确定性，低权重扇区尤其需要更长的独立投影链。产出论文数据前还应增加样本和独立起点，核对能量方差、R-hat 与有效样本数。

## 采样和优化

对每个占据组态 x，令 a_g = c_g ψ(g⁻¹x)，Φ = Σ a_g，M = Σ |a_g|²。反向置换后保留粒子槽位次序，Pfaffian 自动带入费米符号。TR 取带相位的和的实部。

按 |a_g|²/M 抽取一个像，在该像用原始可逆 Metropolis 核做固定次数的跳跃（`--micro`，默认 Nf）。映回后以 min(1, [|Φ(y)|²/M(y)]/[|Φ(x)|²/M(x)]) 接受。因为 M(x)Q(x,y) 是各像详细平衡通量之和，该校正保证投影分布。默认每轮完整校正一次。`--burn`、`--thin` 和验证的相应参数均按原始轮数计。用 `benchmark_fullpf_vap.py "$RAW" --output compare.csv` 对照每次单跳重算完整投影的实现。

采样时缓存完整复振幅，默认对重复组态只求一次能量和导数，保留原时间序列统计。训练下一步复用上一步已接受参数对应的末帧振幅。参数或占据发生变化时重新计算。此缓存不写入检查点，恢复时由保存的参数和链组态重建。对每个像累加 c_g Hψ 和 c_g ∂ψ，最后除以 Φ。遇到单像节点，直接算未归一化跃迁振幅和 Pfaffian 余子式。分块累加后只保留一份投影导数矩阵。TR 在求导后取实部。默认 `--control overlap` 限制 SR 波函数距离、参数步长和重加权 ESS。`--control energy` 额外要求相关采样能量下降。两者都不能保证独立验证能量单调下降。

## 大尺寸可选加速

`--probes 0` 是默认值，逐像算完整能量和 SR。若投影阶数大，建议先测 `--probes 6` 或 `8` 与完整求和的差异，再决定训练预算。只允许配合 `--control overlap`。每次采样外层接受率、分母 Φ、更新后的重加权 ESS 始终用完整群。独立前测和末测默认使用完整群。

- 取 |a| 最大的像作锚点 h。对局域能量或单个导数 Y，把分子写成 Y_h Σa_g + Σ_{g≠h} a_g (Y_g−Y_h)。为后一项按 |a_g| 成比例的系统抽样分配 b−1 个点，再按期望命中次数校正。遇到节点则全算。
- 能量和导数使用独立随机偏移，锚点可以共享。每个组态至多访问 2b−1 个不同的能量根，节点回退除外。给定组态，两个分子和梯度乘积的条件均值都与全求和一致。抽样导数的协方差含额外噪声，SR 的度量和更新方向会变，不能声称每一步等同于完整 VAP。应通过独立全投影评估比较末态。
- 可在外层投影热化前用 `--raw-burn 64` 先跑普通 VMC。训练和验收用独立随机流，预热组态不计入统计。大尺寸检查 `energy_split_rhat` 和链间误差，不能只看外层接受率。线程数对应整条链和组态分块，限制嵌套 BLAS 线程。
- 控制内存用 `--max-mib` 限制导数存储，减小 `--samples` 或 `--batch`。该上限不含 Python、Numba、采样和线性方程求解的所有开销。

### 如何选校正间隔和抽样精度

每轮在同一个像内尝试 `--micro` 次原始跳跃。`--correction-span s` 把最多 s 轮合为同一个像内的一次提议，随后精确计算全部对称像并做 Metropolis 校正。默认 s=1。对每个固定块长，原始可逆转移核的幂仍对该像的概率可逆。块长只依赖预先设定的步数，不能按接受率或当前组态临时增减。预热结束以及每次保存样本时一定结束当前块。比如 burn=7、thin=5、s=3 时，预热分为 3+3+1，之后每个样本分为 3+2。固定总跳跃次数时，接受检验会变少，相邻样本也可能变得更相关。

- `raw_hops` 统计尝试的原始跳跃数，`outer_steps` 统计校正次数，`projected_endpoints` 统计需重算全群振幅的端点数。只比较相同粒子数、模型、投影、热化与保存间隔下的效率。建议先试 1、2、4，检查链间误差、split R̂ 和能量 ESS/s。配对等慢变量要另查误差和混合。
- `--probes 8 --full-from 17 --steps 24` 让前 16 步用抽样分子，最后 8 步完整求和。切换从 1 开始计数，按绝对步号执行。`--full-from 0` 禁用切换。接着增加总步数时保持原来的切换步号。要改变学习率、扇区或采样参数，读取前段输出作为新起点。
- 默认 `--eval-probes 0`。只做快速筛选时可指定 `--eval-probes 4`，每个实际保存样本用两组独立偏移分别估计能量并取平均，每组预算 4 个像。两组内重复访问的像只计算一次。即便链上重复出现同一组态，每次也重新抽偏移。投影分母与采样概率始终全算，单像节点回退到完整分子。
- 记两组独立结果为 A、B，令 δ=(A−B)/2。固定样本时，平均值的额外方差等于 δ 的条件二阶矩。每格点平均能量中这部分标准误差估计为 `probe_error_per_site`，即 ‖Re δ‖₂/(样本数 × 格点数)。它已计入 `chain_error_per_site`。抽样模式写入 `energy_method=paired_probes`，方差、R̂ 和 ESS 带 `noisy_` 前缀。它们含抽样噪声，不能用于判断波函数是否为本征态，也不要用它们来夸大混合效率。正式能量应另用新种子和 `--eval-probes 0` 验收。

以下命令固定参数，比较相同数量的原始跳跃。每个间隔内完整求和与快速估计使用同一条已保存轨迹，不同间隔之间轨迹会不同。计时排除首次编译。输出同时包含挂钟和进程 CPU 秒，`precision_per_cpu_s` 等于每格点链间误差平方与 CPU 秒之积的倒数。

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmark_fullpf_vap.py "$VAP" --output span.csv --threads 1 \
  --chains 16 --samples 512 --burn 64 --thin 4 --spans 1 2 4 --budgets 0 4 \
  --balanced-probability .4 --global-filter --repeats 3 --seed 823113
```

`$VAP` 指向含有 `config.json` 和 `final_params.npz` 的基底参数目录。此例使用 Γ 平移投影，其他空间扇区需另传 `--momentum` 和 `--point`。独立复测时从目标末态重新做零步 PAV，显式指定相同的投影参数。

## 投影后的配对和动量分布

```bash
python measure_fullpf_vap.py vap_GE --output order_GE --threads 3 --chains 16 \
  --samples 4096 --eval-burn 128 --thin 4 --basis ab --origins 2
```

单独开新链，读入保存的投影配置，对每个像反向变换物理算符，复权重相干相加。输出沿用全空间 Pfaffian 的 `pair_blocks.npz`、`pair_order.json` 和各项 CSV。这里的 `--probes` 只控制算符估计，默认为 0，抽样时仍使用完整投影概率。核对 Σ_k n(k)=Nf。配对矩阵在指定键基底中计算，建议用独立链选模和验证，结合多尺寸下主本征值除以格点数、远距离关联及误差判断。单个有限系统不能确定热力学极限的超导序。

对不同尺寸比较同一配对模式，可固定参考尺寸上由选模链得到的波矢和键系数，下列命令在各尺寸的保留链上复测该模式。目标格点必须支持所选动量，填充、模型与键基底相同。不要在看过保留链结果后重新选模。

```bash
python project_fullpf_mode.py order72_G order72_G order216_G order288_G \
  --output fixed_mode.json
```

投影测量目录保存 `config.json`、投影、测量种子和基底参数哈希。若运行多次独立测量，应换用全新的采样种子。比较不同动量和点群扇区时，可从每一行的 `projection` 字段查看所测波函数的对称性。

## 超算与核对

在仓库根目录，按需调整分区、时限、资源和环境。对一批目录，`RUN_LIST` 的每行是一个训练目录，配套提交 `--array=0-31` 等对应范围。默认脚本不自动从能量筛掉扇区。

```bash
mkdir -p logs
RAW="$RAW" OUT_ROOT=results/vap_GE POINT=E TRANSLATION_STEPS=16 \
  STEPS=24 PROBES=8 SCREEN=1 sbatch ed_benchmark/vmc_zeroT/slurm_fullpf_vap_cpu.sh
```

两段可以采用不同精度。例如先设 `TRANSLATION_PROBES=6` 训练 Γ，然后用 `PROBES=0` 对 Γ–E 做全求和。默认两段共用 `PROBES`。用 `SCREEN=1 SCREEN_ENERGY=1` 同时初筛各扇区能量。若已经做过独立前测，`SKIP_BEFORE=1` 可省去两个阶段的前测，末测始终保留。可用 `MICRO` 调整每轮普通链提议次数，默认等于粒子数。脚本支持 `CORRECTION_SPAN`、`TRANSLATION_FULL_FROM`、`FULL_FROM`、`EVAL_PROBES`，分别控制合并轮数、平移阶段和目标阶段切回全求和的步号、验收抽样预算。序参量测量沿用训练间隔，可用 `ORDER_CORRECTION_SPAN` 或测量命令的 `--correction-span` 单独覆盖。

若只需要对已有 θ 直接做 Γ–E，省略 TRANSLATION_STEPS。使用不同 OUT_ROOT 比较不同参数或扇区。已有 VAP 检查点会按原配置恢复。重复同样的步数会重新独立评估，使用相同种子会重现相同随机序列。可单独运行测量脚本选择新的验收种子。

```bash
python -m pytest -q tests/test_fullpf_vap.py
python ed_benchmark/vmc_zeroT/validate_fullpf_vap_ed.py --nf 4 --warm 16 \
  --steps 24 --output ed4.csv
```

第二条命令通过显式 Fock 置换和完整向量导数优化 18 格点系统，独立检查生产内核的振幅、Hψ 和方向导数。基态权重按数值简并子空间求和。

参考方法包括 [Tahara 和 Imada 的量子数投影与多参数 VMC](https://arxiv.org/abs/0805.4457) 以及 [Enhancing Neural Network Backflow](https://arxiv.org/abs/2510.26906) 中对称性投影的讨论。这里的波函数、辅助采样校正和导数估计针对本仓库的自旋无关 Ruby 晶格实现。

## 与普通 VMC 共用的 CPU 内核

单粒子跃迁只需要 H=F+G Pᵀ 在两个端点与对应 backflow 行支撑之间的矩阵元。对至少 144 个轨道、支撑宽度不超过 8 的稀疏 backflow，直接计算这些元。双粒子关联保留完整 H。采样链复用秩三更新的工作数组，跳跃行先与 F 作一次收缩。计算 log Pf 时只更新上三角并保留主元交换的负号。

原始 `run_fullpf_only_vscan.py` 和投影训练都可加 `--global-filter`、`--local-filter`，两个 Slurm 脚本分别对应 `GLOBAL_FILTER=1`、`LOCAL_FILTER=1`，均默认关闭。两个开关只用于 fused 内核。设全局均匀提议的 Jastrow 指数差为 dJ、log|Pf| 差为 dF，依次使用 min(1,exp(2dJ)) 和 min(1,exp(2dF)) 两个检验。联合接受率的正反比为 exp(2dJ+2dF)，保留目标分布。第一关失败就不算新 Pf。两因子反向补偿时联合接受率可能降低，强关联与弱关联的收益不同，建议比较 ESS/s。

`--local-filter` 把同一分解用于单粒子跳跃，包括保持三角形相互作用能的提议。先使用原占据列表在 O(Nf) 时间计算 dJ。若第一关拒绝，跳过新 backflow 行、Pfaffian 比值和逆矩阵更新，仍按原计划记录停留样本。输出 `local_screened` 为提前拒绝次数。该算法满足详细平衡，但轨迹会变化。为检查速度与慢变量，固定普通 VMC 末态可以运行

```bash
python benchmark_fullpf_mixing.py "$RAW" --output mixing.json \
  --threads 1 --chains 16 --samples 1024 --burn 96 --thin 3 --repeat 3 \
  --rng-seed 932310 --mixtures .01,.4 --global-filter --compare-local-filter
```

每个种子成对比较开关两侧，轮换执行顺序，同时记录能量、三角形粒子对密度、CO 分量及允许时的 K 点密度。各项误差都用链均值估计。同一个种子的两条轨迹有共同随机数，不宜当作两个独立样本合并。

## 固定双组分的接口

`fullpf_spin_projection.py` 在 `fullpf_sectors.py` 的已准备轨道数组上提供 `projected_spin_draw` 和 `projected_spin_energy`。传入物理格点生成的 `projectors(g, 'K')` 等空间扇区，两个自旋用同一格点置换。轨道按所有上自旋再所有下自旋排列。需要显式给出同自旋跃迁和密度耦合，包括需要的自旋副本、Hubbard U 等。能量计算会检查每个操作是否保持这些耦合。固定 N↑ 与 N↓，允许跨组分的配对块和 backflow。`projected_spin_draw` 支持与单组分相同的 `correction_span` 参数。普通及投影的双组分采样均支持 `global_filter` 和 `local_filter`。此接口只做 PAV，不做自旋转动、spinful 时间反演或 spinful SR。

对于需要规范补偿的空间操作，用物理格点数构造 `g`，用两个自旋的总粒子数选扇区。
以下示例假定当前有限格点支持 Γ 点的 `sg_A1`，并且已有 `s`、非零初态和哈密顿量数组。

```python
from fullpf_gauge_symmetry import gauge_projectors
from fullpf_spin_projection import projected_spin_draw_energy

sec = gauge_projectors(g, "gamma", "sg_A1", n_up + n_down)
occ, final, stats, local = projected_spin_draw_energy(
    s, starts, n_up, sec, rng, frames, hopping, density, threads=3, chunk=32)
```

两个自旋共用 B 三角形的规范变换，补偿因子为
\((-1)^{N_{B\uparrow}+N_{B\downarrow}}\)。固定偶数总粒子数时，同时交换两种三角形
不改变这个因子。采样、投影能量和单个图像为节点时的 \(H\psi\) 都使用该约定。
耦合检查会合并重复项，再检查置换前后非零元的并集。规范符号作用于跃迁的两个端点，
密度项不带符号。旧版固定自旋路径未处理带符号操作，使用过该组合的结果应重新计算。

固定双组分可直接用 `occ, final, stats, local = projected_spin_draw_energy(s, starts, n_up, sector, rng, frames, hopping, density, ...)`。联合接口在同一次调用内使用各链采样时得到的全群复振幅，按不同占据组态只求一次相干局域能量，然后恢复完整时间序列。相同样本的重复次数不能删掉。若单独输入组态，仍可用 `projected_spin_energy` 独立重算。两个接口都会检查跃迁和密度耦合在指定空间群下是否不变。

以下压力测试用合成双组分 Pfaffian 和同自旋跃迁，`--energy-u` 只加入显式在位 Hubbard 耦合。它核对轨道数扩大后的单跳、双跳和 Γ 投影能量计算，不用于判断模型基态。每个随机种子重放两次，要求逐个占据组态、终态和每个局域能量都匹配。

```bash
python benchmark_fullpf_orbitals.py --fixed-sz --energy-u 8 --threads 1 \
  --chains 4 --samples 16 --global-filter --local-filter --correction-span 2 \
  --projection-timing 3 --output orbitals.json
```

## 一次评估不同扇区的初始能量

```bash
python screen_fullpf_sectors.py "$RAW" --point --energy --samples 4096 \
  --chains 32 --threads 3 --output sectors.csv
```

这是原始链上的 PAV 初筛。按完整群轨道的均方根归一化各像，动量变换后取每个表示的模平方作为投影权重。对能量分子利用投影与哈密顿量对易，估计 ⟨Pψ|Hψ⟩。同一原始局域能量可用于所有扇区，单像节点缺失的 Hψ 显式补回。原始能量用作控制变量，误差通过逐条独立链删除的 jackknife 估计。会检查每个样本对所有动量的分子求和是否还原原始局域能量。

`PAV_E_per_site` 是有限样本比值估计，`PAV_chain_error` 是其误差。`PAV_overlap_check` 用未经轨道平均的重叠复核 `weight`。权重小于五倍重叠或权重误差时标为 `weak_weight`，接近零时留空。该标记用于识别高噪声，不表示物理相。表中能量需用目标扇区的独立投影链复核，不能将很多嘈杂估计中的最小值当作基态能量。若输入已经是 VAP 结果，初筛分析的是保存的基底 θ 在各扇区中的分量。

## 内存与复测

`--sr-scratch-dir /path/to/local_scratch` 或 `SR_SCRATCH_DIR` 可以把投影导数存储放到已有的本地临时目录。复数紧凑格式和 TR 实数格式都可用。程序使用匿名临时文件，进程结束后释放。映射文件需要足够磁盘空间，页缓存仍占用部分内存。`--max-mib` 不再计入映射部分，仍检查工作块。断点恢复时可以改变暂存目录。不要把目录放在慢速共享存储上。

`benchmark_fullpf_kernels.py "$RAW" --global-filter --output cpu.csv` 用单线程 CPU 时间分别计量 32 个基态矩阵的对数振幅、局域能量和五条各 16 个 sweep 的链，JIT 编译在计时前完成。比较旧版本请把同一个基准脚本放到旧版本目录，省略旧版本尚无的 `--global-filter`。尽量使用含有相同 sampler_occ 的原始 checkpoint，否则会用固定随机初值。核对输出数值应采用浮点容差，不能只比较哈希。

投影阶段的基准可另加 `--projection-probes 8`。对 12 个固定组态和固定抽样偏移，分别测量抽样能量与导数、全求和能量及全求和能量与导数。每个线程复用跳跃支撑和临时数组。给定不同的能量与导数抽样点，只在两者都需要的像上同时计算两项。只需导数的像跳过跳跃与 H 收缩，只需能量的像跳过导数写入。

### 投影后的 LC、CO、CDW 和量子数（新增）

原有 PAV/VAP 优化仍只优化能量；训练时不计算昂贵的关联量。对任意已经
保存的 PAV/VAP 目录直接进行独立测量，不需要重新优化：

```bash
python ed_benchmark/vmc_zeroT/measure_fullpf_vap.py PATH/target \
  --output PATH/orders_new --threads 3 --chains 32 --samples 4096 --basis off
```

- `--basis off` 仅测量 LC/CO/CDW、赝自旋及量子数，跳过昂贵的 SC 配对
  和动量占据；`--basis ab`（默认）或 `extended` 同时保留之前的 SC/n(k) 输出。
- Slurm：`MEASURE=1 BASIS=off ORDER_SAMPLES=4096`；若还需要 SC，将
  `BASIS` 改为 `ab`。仍可用 `MEASURE=0` 只优化。
- `--correlation-probes 0`（默认）完整相干群求和。大体系可用
  `--correlation-probes 8`（Slurm: `CORRELATION_PROBES=8`）进行无偏的
  线性群像积分，需加样本并与完整群求和复核误差。配对的 `--probes`
  与此独立。`--skip-correlations` 可保持旧的 SC/n(k) 流程。
- 存储的投影扇区自动读取并校验，不要用旧的未投影分析器替代。

输出：
- `observables.json`、`summary.json`、`correlations.npz`：原格式
  `S_LC_same/opposite`、connected、intertriangle，CO、CDW、轨道赝自旋等；
  以及 `charge_structure.csv`、`pseudospin_structure.csv`、
  `pseudospin_co_structure.csv` 和实空间密度、键流、三角形等。BOW 均值
  保留，但投影态的 BOW 二阶涨落暂未计算。
- **`competition_structure.csv`**：投影前和投影后共用。每个允许的 q，
  LC same/opposite/full、CO even/odd/full、CDW even/odd/full；统一用
  (1/N_{\rm tri}) 的 Fourier 序参量再平方。LC 使用 (J/(|t|/\sqrt3))
  （E 双态本征值为 ±1）；CO 使用完整的密度 Pauli 顶角；
  CDW 使用每三角形总电荷减平均值（一电子为单位）而不是把三角形内部
  CO 再算成 CDW。full 为不限定 A/B 相对方向的领先本征值。
  `_intertriangle` 去掉同三角形项但保留原最优方向；
  `_intertriangle_opt` 在去局域贡献后独立优化；
  `_connected` 减掉一阶期望乘积。固定领先模式给出采样误差；
  扫描 q、方向选最大值的 selection bias 不包含在误差中。
  这些是统一归一化的关联强度，不是自由能，不可仅凭一个有限簇的峰值
  断言热力学基态；最好比较 intertriangle 和有限尺寸标度。对 t1=-t2 的
  对齐赝自旋框架，物理 LC opposite 对应 z-even，而 CO even 对应 xy-even。
- **`quantum_numbers.json`**：粒子数、费米子奇偶、指定动量、
  C3 m / C3v irrep、镜面宇称（仅 A1/A2 是固定的）、独立测量的
  平移/旋转/镜面期望与目标扇区残差，以及 C3 各本征扇区权重；
  对允许的 C6/C2（包括 t1=-t2 的带规范符号操作）报告期望和最近本征值，
  不把未投影的操作误报为确定量子数。自旋无关的时间反演是反幺正，
  报告不变性重叠的模，而不是假造 ± 宇称；本代码 spinless，没有 S²。
- 计算直接使用投影波函数的 (\langle O_i O_j\rangle\)：
  对抽样 ket 施加两个算符，保留相干群像、费米符号、Jastrow/backflow
  及中间/单个群像节点。不是把两个局域估计器相乘（在投影波函数存在
  精确零点时后者会漏项）。动量投影态利用平移协变性只计算两个参考
  三角形与全部目标的关联，再重建完整实空间矩阵；未恢复平移时计算
  所有起点。直接估计器本身不要求空间对称性。

### V 扫描曲线：保留旧 VMC 的原始归一化

`MEASURE=1` 时 Slurm 脚本默认在每个数组任务完成后自动更新 `OUT_ROOT/scan/`；
最后一个完成的任务会纳入之前所有已完成的测量。无需额外运行 VMC。
如果已完成扫描，也可手动重建：

```bash
python ed_benchmark/vmc_zeroT/collect_fullpf_vap_scan.py OUT_ROOT
# 如果之前的未投影数据移动了位置，支持按参数哈希查找：
python ed_benchmark/vmc_zeroT/collect_fullpf_vap_scan.py OUT_ROOT --raw-root RAW_ROOT
```

Slurm 可设置 `AUTO_SCAN=0` 禁用自动绘图，`SCAN_RAW_ROOT=/path/to/raw`
指定原始扫描结果根目录。如果每个 V 单独设了 OUT_ROOT，使用统一的
`SCAN_ROOT=/path/to/all_V` 自动收集整个 V 扫描。

- **`correlation_vs_V.png`**：默认主图，完全沿用原先未投影 VMC 的
  `S_LC_same/opposite`、`CO_ps_even/odd_xy_qmax`、`S_CO_E_over_Ntriangle`、
  `S_CO_N_over_Ntriangle` 等字段的原始定义和归一化。相同的通道在 raw、
  PAV、VAP 三条曲线上使用同一纵轴；不再另外将 LC 除以 `t/sqrt(3)`。
  每个 V 和阶段的代表态按独立测量的最低能量选择，不按序参量最大值选择。
  未提供整个 RAW_ROOT 时，raw 仅在实际作为投影起点的原始分支中选最低能量。
  LC、CO 和 CDW 的物理量纲/局域归一化不同，所以不将三者强行绘在同一
  纵轴；原来图中的每一个数值都可直接对照。
- `correlation_branches_vs_V.png`：所有种子和投影扇区的分支曲线，保留原始
  数据而不是取平均。
- `dimensionless_competition_vs_V.png`：额外的统一无量纲比较图，只有新版本
  的 `competition_*` 输出才有对应点；老结果缺少该量时不伪造、不重标。
- `correlation_scan.csv` / `lowest_energy_scan.csv`：包含原始关联值、误差、
  选取的能量、V、阶段、种子、扇区和源路径。旧结果没有的量保持空缺。
  `scan_warnings.txt` 会报告缺失/不一致/未完成的测量，绝不将缺失值补零。
  若同一目录包含不同体系，自动分开模型出图。

原始 CO/CDW 表示：`S_CO_E_over_Ntriangle` 是三角形内部电荷 E 模，
`S_CO_N_over_Ntriangle` 是三角形总电荷 N 模，两者不是同一个结构因子。
`S_CO_over_Ntriangle` 是完整微观站点电荷模式，可能同时包含这两部分。

## 从一开始选择逐级恢复对称性，或者从老 PF 结果启动

这不是早期超胞 constrained ansatz，也不改变无超胞限制的 full-space
Pfaffian。仍使用 `run_fullpf_vap.py`、相干投影采样和原来的加速 SR；
新增的是训练调度和逐级测量。默认阶段为：

1. **raw**：用原 fullpf VMC 正常优化，不加空间或时间反演投影。
2. **translation**：从 raw 最终参数初始化，在指定总动量扇区优化。
3. **point**：从上一步的最终参数初始化，保持同一总动量，同时加点群投影。
4. **time_reversal**：从上一步初始化，同时保留前两种投影，并施加 spinless
   时间反演投影（实波函数规范）。

默认 Γ、C3v A1、TR 开启。这里的“全部”指**所选的平移、点群、TR**
投影，并非自动搜索所有动量和 irrep；也没有将规范补偿的 C6/C2 误当作已
投影量子数。A1/A2/E、c3、c3+/c3- 可自行选，具体可用性取决于 torus。
单独的 K 或 K′、复 C3 本征扇区被 TR 交换，因此不能同时要求这一单独
扇区且 TR 不变。此类设置会在正式 raw 训练前拒绝；若要研究单一 K，
设置 `SYM_TR=0`（续跑脚本为 `TR=0`）。真正联合 K/K′ 的表示
不等同于单一动量本征态，本流程不会将两者混淆。

原先 `run_fullpf_vap.py --tr` 已经支持 TR，但老 Slurm 默认 `TR=0`；
因此老结果是否考虑 TR，应以 `config.json` 的 `projection.time_reversal`
为准，而非仅凭文件夹名称。现在 staged workflow 默认 `TR=1`。

### 1. 新计算：沿用原 PF 扫 V 提交

```bash
RESTORE_SYMMETRY=1 SYM_MOMENTUM=gamma SYM_POINT=A1 SYM_TR=1 \
  SYM_TRANSLATION_STEPS=24 SYM_POINT_STEPS=24 SYM_TR_STEPS=24 \
  SYM_BASIS=off SYM_ORDER_SAMPLES=2048 \
  sbatch ed_benchmark/vmc_zeroT/slurm_fullpf_only_cpu.sh
```

将这些环境变量加入原先已经使用的几何、填充、V、采样等提交设置即可。
`RESTORE_SYMMETRY=0` 只进行 raw 训练。每个 V 的 raw 跑完才开始该 V
的逐级投影，下一 V 的 raw warm start **仍从上一 V 的 raw 参数**
出发，不会误用对称性恢复后的参数。原 raw checkpoint/setting 格式
保持兼容。命令行入口可使用：

```bash
python ed_benchmark/vmc_zeroT/run_fullpf_only_vscan.py [原来的参数] \
  --restore-symmetry --sym-momentum gamma --sym-point A1 --sym-tr \
  --sym-translation-steps 24 --sym-point-steps 24 --sym-tr-steps 24
```

`--resume --output <原目录>` 会继承该目录的 symmetry_workflow.json，重用
已完成的逐级状态和测量，继续未完成的 checkpoint；不必重新训练原 raw。
改变物理扇区或阶段预算建议使用新 `--sym-tag` / `SYM_TAG`。
每个阶段步数为 0 时仍然做 PAV 和关联测量；正数则做 VAP 后测量。
`SYM_BASIS=ab`（Slurm 默认）保留最终阶段的 SC/n(k)，
`SYM_BASIS=off` 仅测 LC/CO/CDW 和量子数，默认中间阶段只测后者；
可用 `SYM_INTERMEDIATE_BASIS=ab` 打开中间阶段配对测量。

### 2. 已完成 unrestricted PF 的启动方式

```bash
RAW=/path/to/old/V_4/pfaffian/seed/sr OUT_ROOT=/path/to/stage_scan \
  MOMENTUM=gamma POINT=A1 TR=1 \
  TRANSLATION_STEPS=24 POINT_STEPS=24 TR_STEPS=24 BASIS=off \
  sbatch ed_benchmark/vmc_zeroT/slurm_fullpf_vap_cpu.sh
```

`RUN_LIST` 和 Slurm array 的方式不变（一行一个已完成 raw 目录）。
该脚本默认走逐级流程，所有级别都进行关联测量；`STAGED_SYMMETRY=0`
保留旧的单目标 VAP/PAV 入口及旧参数语义。也可直接运行新入口：

```bash
python ed_benchmark/vmc_zeroT/run_fullpf_symmetry_stages.py OLD_RAW \
  --output OUT_ROOT/seed_stages --momentum gamma --point A1 --tr \
  --translation-steps 24 --point-steps 24 --tr-steps 24 --basis off
```

老 raw 数据若已经测量关联，直接使用旧的数值。若没有这些微观关联输出，
额外以 identity projector 测量**同一份 raw 参数**，并不重新优化或换
初态。某个种子若在目标投影扇区无法找到非零初态，将标记该阶段未完成，
不会把它误当作最终候选或伪造关联量。

### 3. 每个 V 的二维关联轨迹图

每个完成的 raw seed 的各阶段和父参数 SHA 保存在
`symmetry_stages.json`。自动分析在 `SCAN_ROOT/scan/symmetry_paths/V_4/`
等每 V 子目录生成：

- **`lowest_each_symmetry_LC_CO.png`**：每个对称性级别独立按
  独立测量的最低能量选 seed（可能换 seed），用箭头连接各级的
  ((S_{LC,opposite}, CO_{ps,xy,max}))。
- **`final_winner_seed_LC_CO.png`**：只选择最终指定对称性级别中
  能量最低的已完成 workflow，用其哈希验证的同一 raw seed 和同一
  参数传递链回溯全部级别，绝不在中间改换 seed。
- `symmetry_trajectory.csv`：两个选择策略的各级数据、seed、sector、
  关联与误差、能量及近似能量差、来源与参数哈希。未测量阶段为空，
  不会补零；候选计数标在图上，不完整或不可用的 workflow 在
  `warnings.txt` 中报告。

默认横轴 `S_LC_opposite`，纵轴 `CO_ps_xy_qmax`，完全使用旧 VMC
原归一化；`--x-order` 和 `--y-order` 可选择任意已输出的关联字段，
例如 `S_LC_opposite_intertriangle`、`S_CO_E_over_Ntriangle` 或
`CO_ps_even_xy_qmax`。也支持简称 `LC_opposite`、`CO`、`CO_even`、
`CO_E`、`CDW`。新计算使用 `SYM_X_ORDER/SYM_Y_ORDER`，续跑使用
`X_ORDER/Y_ORDER`。两图的物理含义不同：第一图是各级最优候选包络，
第二图是固定最终赢家的实际参数传递链。能量近简并时不能据此断言唯一
基态，查看 CSV 的能量差和标准误。

整个 array 或多个 V 目录用同一个 `SCAN_ROOT`。大量 array 任务可用
`SYM_AUTO_SCAN=0` / `AUTO_SCAN=0` 禁止每个任务自动绘图，待所有任务
完成后执行一次：

```bash
python ed_benchmark/vmc_zeroT/collect_fullpf_symmetry_stages.py SCAN_ROOT \
  --x-order S_LC_opposite --y-order CO_ps_xy_qmax
python ed_benchmark/vmc_zeroT/collect_fullpf_vap_scan.py SCAN_ROOT
```

后一命令仍输出之前的关联随 V 曲线；对 staged workflow 只把最终对称性
级别视为 projected 结果，避免将中间较少约束的 VAP 与全对称 VAP 混为一条
“最低能量”曲线。

## 大尺寸 VAP 内存与 SR 调优（精确）

TR 投影后的实 SR 矩阵不需要再从复导数矩阵复制一份：
`RealTRDesign` 用原有复导数缓冲区的交错实/虚视图完成实参数顺序下的
矩阵和转置向量乘积。Jastrow 的实块独立存储；CG/预条件器/小样本
Woodbury 都使用同一精确线性算符。大尺寸默认仍完整群像求和。

288-site、8192 样本可能超过旧 VAP 的默认 3072 MiB 安全上限。
在有足够内存的计算节点上可显式设定 `SYM_MAX_MIB=8192`；
对后启动的 staged Slurm 脚本使用 `MAX_MIB=8192`。
大体系建议测试 `SYM_BATCH=64` 和 `SYM_SR_BLAS_THREADS=3`
（后启动使用 `BATCH=64 SR_BLAS_THREADS=3`），只调整群像批处理
与 SR BLAS 线程，不减少群像或改变 SR 方程。SR precondition rank 可用
`SYM_SR_PRECONDITION_RANK` / `SR_PRECONDITION_RANK` 设置，默认 64。
群像随机探测仍为独立可选项，不因这里的优化而自动启用。

## 独立的 72 周期性预训练 + 精确约简 + 完整 PF 精修路线

这一入口不同于之前的 `slurm_fullpf_only_cpu.sh`，不会覆盖已有的
unrestricted 计算目录。物理系统仍是 (72 L_1L_2) site；**不是**先
在 72 site 物理小簇上算再据此代替 288-site 结果。前期只约束
配对矩阵在 72-site 超胞平移下不变，其他微观跃迁、投影后的能量、采样
与空间关联仍然在完整物理环面计算。

默认顺序：
1. raw72：优化 72 周期性 PF（实际 288-site MC）；默认 raw 用 energy
   control，后续投影用 overlap control。
2. translation → point → TR：每级以上一级的受限系数启动，使用
   所选物理对称群的**精确右陪集约简**，同时直接计算受限导数。
3. release：把受限系数精确展开到完整 PF，加入相对范数
   `RELEASE_JITTER=0.005` 的、只沿非周期子空间的 F 扰动；
   然后使用原完整物理群（不再约简）进行 `RELEASE_STEPS` 次
   不受限 SR 精修。Jastrow/backflow 不因这个扰动而变化。
   严格周期性起点的完整投影梯度可能恰好留在周期性切空间，故不应把
   单纯展开、零扰动的若干步误认为检验了所有不受限自由度。

在 Γ+C3+TR、288 sites、2×2 个 72 超胞的情况下：
- 独立参数数 82,671 → 20,463（默认四层 Jastrow、键 backflow）；
- 群像 144 → 36，若选 C3v A1 则 288 → 72；
- 约简只在精确周期性的受限阶段成立，release 自动恢复全群像。
- 若指定的总动量在 72 超胞平移子群上有非平凡特征标，则此受限
  Pfaffian 经该投影后为零；入口会明确拒绝，不会偷偷更换动量。
  单一 K/K′ 加 TR 的限制仍与旧脚本一致。

### 新 Slurm 脚本

保持原来 32 seed array 使用方式：

```bash
GEOMETRY=fullpf72 L1=2 L2=2 FILLING=11/36 V_VALUES="4 3.8 3.6" \
  OUT_ROOT=results/periodic72_hybrid_288 \
  RAW_STEPS=120 CONT_STEPS=80 TRANSLATION_STEPS=24 POINT_STEPS=24 TR_STEPS=24 \
  RELEASE_STEPS=12 RELEASE_JITTER=0.005 MOMENTUM=gamma POINT=c3 TR=1 \
  RAW_SAMPLES=8192 SAMPLES=8192 EVAL_SAMPLES=4096 ORDER_SAMPLES=2048 \
  SWEEP_SIZE=55 MAX_MIB=8192 BATCH=64 SR_BLAS_THREADS=3 BASIS=off \
  sbatch ed_benchmark/vmc_zeroT/slurm_periodic72_hybrid_cpu.sh
```

- `POINT=c3` 是这个新路线默认值；也可选 A1/A2/E 等合法点群扇区。
  原 full-PF staged 脚本的 A1 默认不变。
- **只有 raw 使用四阶段训练**（early / late / transition / refine），
  第 2、3 阶段内部沿用原先 5 段几何衰减（因子 0.8409）。
  默认 `RAW_STEPS=120` 的分界为 40/86/106；后续
  `CONT_STEPS=80` 分界为 18/43/65。每个阶段的基准 LR：
  首点 0.03/0.02/0.01/0.005，续算 0.015/0.0075/0.00375/0.001875；
  SR shift 为 0.10/0.05/0.05/0.05。默认样本按
  `RAW_SAMPLES` 的 1/8、1/4、1/2、1（向下取整到整链帧）递增，
  例如 `RAW_SAMPLES=8192` 即 1024/2048/4096/8192。
  `ANCHOR_SWITCH1/2/3`、`CONT_SWITCH1/2/3`（环境变量分别写全），
  `ANCHOR_LR[_MID/_TRANSITION/_REFINE]`、`CONT_LR[...]`、
  相应 `*_SHIFT`、`TRAIN_SAMPLES_EARLY/LATE/TRANSITION/REFINE`，
  以及 `LR_DECAY_PARTS/FACTOR` 均可调。统一 `RAW_LR` 按首点
  起始 LR 比例缩放两套学习率；`RAW_SHIFT` 设置各阶段统一 shift；
  显式阶段参数优先。`RAW_SCHEDULE=constant` 恢复旧固定参数路径
  （可继续旧 checkpoint），默认不改变之前的总迭代预算。
  平移、点群、TR、release 始终用固定 `LR/SHIFT/SAMPLES`，不做四阶段。
- V 扫描默认 **raw→raw**：每个 seed 的上一 V raw72 独立续算，
  记录父 V 和参数哈希，绝不重新压缩最终 release 全 PF。
  对称性阶段在每个 V 从当点 raw 重新开始。
- 若要检验滞后/亚稳态，可设置 `FINAL_CONTINUATION=1`：
  第一 V 共用最终 release，之后另开完全不受限的 final→final 分支，
  在新 V 保持相同投影扇区直接用前一 V 的参数完成固定
  `FINAL_CONTINUATION_STEPS`（默认 RELEASE_STEPS）步 SR，
  不重复加扰动、不退回周期性约束、不覆盖 raw 或 main release。
  每条分支保持自己的延续态，不因单次 MC 能量排序交换参数。
  每个 V 输出 `final_branch_comparison.json`，每 seed 输出
  `final_branch_comparison_<seed>.csv`（两条最终路线独立评估的能量、
  LC/CO/CDW、误差、能量差及合并误差、名义较低能量分支）。
  原有两张 LC–CO 对称性轨迹仍只沿当前 V 的真实 raw 父链；
  跨 V 竞争分支另行比较，不能伪装成同 V raw 的投影后代。
  希望节省时间时保持默认关闭，仅对重要 V 区间开此分支。
- `START_PERIODIC_RUN=/path/to/old/periodic72/run` 可读已完成的
  周期性 raw 结果作为起点；用单一 seed/array task，`RAW_STEPS=0`
  跳过进一步 raw 训练。会核对尺寸、粒子数、跳跃和参数哈希。
- `RELEASE_STEPS=0` 只测展开并扰动后的 PAV，不是完整不受限精修；
  正文应用请保留正的优化步数。所有阶段的训练样本和步数均可调整。
- 中间阶段默认不测昂贵的 SC；最终 `BASIS=ab` 同时测配对和 n(k)，
  `BASIS=off` 只测 LC/CO/CDW 和量子数。
- 同一输出目录兼容设置下自动续跑。受限阶段 checkpoint 在
  `restricted_checkpoint/`，`reduced_params.npz` 是优化变量；
  `final_params.npz` 则保存精确展开后的完整参数、用于现有分析器。
  新预算、不同初态或扇区请用新 OUT_ROOT。
- 旧 unrestricted 脚本与参数仍可独立使用。Python 接口为
  `python ed_benchmark/vmc_zeroT/run_periodic72_hybrid_vscan.py --help`。

每个 V/seed 输出与现有相同定义的关联量，保存 `symmetry_stages.json`
及各级能量/量子数和参数哈希。原扫描分析与每 V 两类 LC–CO 图会
自动生成；`release` 是最终胜出态，将其真实父链与各阶段能量选优
分开。每个 array task 完成后收集；全扫描很大时可设 `AUTO_SCAN=0`
最后手动调用 `collect_fullpf_symmetry_stages.py` 和
`collect_fullpf_vap_scan.py`。

**精确提速**：局域能量 kernel 直接将每个 F 导数分量累加到对应的
带符号周期轨道（包括零振幅 fallback）；不必先为每个样本保存
完整的 288-site F 导数矩阵。TR 的 SR 使用复导数缓冲区的实视图，
避免重复的实 Jacobian。退出受限阶段后，自动回到完整矩阵导数和
完整群采样。默认 probes=0；`PROBES` 只在明确开启时用于训练，
release 的训练、能量验证及最终关联测量强制完整群求和。72 周期预训练并非对最终热力学相的断言，
在关键 V 请比较 release 后的独立能量误差、LC、CO、CDW 与直接
不受限路径和更大系统的结果。
