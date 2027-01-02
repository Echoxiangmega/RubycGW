# 2027-01-03 PF VMC 提速与使用说明

本轮开始时 main 为 `f7220ff1ddcdb391bcb37b435625525182e3a5d6`，
本说明对应整合代码 `cac8adef467d2115da0fcccf2ba6d9cbebd1746c`。
所有生产提速均保留原本的物理哈密顿量、Pfaffian 波函数、变分自由度、
所请求的 MC 样本数和对称性扇区；SR 采用原始 FP64 方程残差做最终检查，
不改变指定的绝对 shift，也不以减少探针/扇区或截断矩阵来换取速度。
不同浮点顺序下参数更新允许数值舍入差异，见实际验证。

## 1. 推荐的新任务设置

从仓库根目录更新代码，并使用仓库中最新 launcher（不是以前复制到根目录的旧版本）：

```bash
git pull
export RAW_SR_PARAMETER_ROW_RANK=256
export RAW_SR_MIXED_ITERATIONS=200
export RAW_SR_MIXED_DUAL=1
export SECTOR_SCREEN_METHOD=commuted-guarded
export AUTO_SCAN=0
# 保持其余原来的模型、filling、seed、V 和样本/步数参数
sbatch ed_benchmark/vmc_zeroT/slurm_periodic72_hybrid_cpu.sh
```

这三个 RAW_SR 选项仅作用于 raw 阶段：较大的参数空间用小行块预条件器
和混合精度起点，接近收敛时使用原始双精度残差修正；合适的样本空间用
混合 Cholesky 修正。最终求解始终检查原始 FP64 方程。全空间很宽且易解的
样本系统优先尝试精确 CG，避免浪费时间构造大 Gram。

不要直接在已存在结果目录中更改训练选项（包括样本、学习率、shift 和
SR 开关），因为已有 stage identity 需要匹配；新设置使用新 OUT_ROOT。
如仅想停止已存在任务的重复全根目录自动分析，可以保持原 AUTO_SCAN，
只增加不改变 stage identity 的运行时开关：

```bash
export FULLPF_DEFER_AUTO_SCAN=1
```

这里不会跳过实际 VMC 测量，仅延后重复报告。计算结束后再统一分析。

## 2. 实际匹配 raw 单步测试

同一台 AMD EPYC 7763 CPU，3 PF/BLAS threads，32 chains，micro=120，
thin=1，V/t=4，t1=-0.5,t2=0.5，filling=11/36。相同参数、种子及
MC stream，使用两组交替顺序（AB/BA）的已预热重放。旧版是本轮起点，
新版是上面的整合版本，raw 使用 rank256/mixed200/mixed-dual。
这些是 **periodic72 参数约束下实际一次 raw 完整迭代**，不是整 V 或基态
收敛耗时。

| site / 粒子 | 样本 | 初态 | 旧版 s | 新版 s | 提速 | 节省 wall |
|---|---:|---|---:|---:|---:|---:|
| 72 / 22 | 8192 | LC opposite | 8.92 | 7.25 | 1.23x | 19% |
| 144 / 44 | 8192 | LC opposite | 21.61 | 15.35 | 1.41x | 29% |
| 288 / 88 | 8192 | LC opposite | 68.92 | 55.52 | 1.24x | 19% |
| 288 / 88 | 16384 | PS CO even | 132.08 | 84.07 | 1.57x | 36% |

对应 SR 分别为 3.45→1.97、13.36→7.06、42.17→28.12、81.42→37.35 s。
每组初始参数哈希、抽样能量、链末态与 RNG 哈希完全匹配，原始固定
shift=0.05，最大原始参数方程相对残差均小于 1e-6。四组更新 L2 差
1.31e-6、1.06e-6、1.27e-8、9.85e-7。

另有早期预算的旧版对当时整合版重放：144 的 2048 / 4096 / 16384 样本
分别 3.64→2.87、11.66→7.62、40.74→32.36 s；288 的 2048 / 4096
约 8.28→8.37、17.37→17.16 s，基本无明显提速。早期样本少的阶段本来
求解并不昂贵。本轮改善主要在后期大样本，不应把最大比例直接乘给每个阶段。

连续训练检查（8192 samples）也通过：144 PS-CO-even 8 步 1.46x，
288 LC opposite 5 步 1.38x，全部步接受，链/RNG 哈希完全一致。
另开 16384 样本验收，能量差远低于独立链统计误差。短重放只验证数值方案，
不是相竞争或热力学基态的证据。

## 3. 对称性恢复阶段：真正的大瓶颈仍是全图像求和

| 实际完整 VAP 单步 | 投影图像 | 样本 / unique | 旧版 s | SR 改进版 s |
|---|---:|---:|---:|---:|
| 144 gauge/TR，LC reference | 96 | 8192 / 4584 | 112.3 | 112.6 |
| 288 gauge/TR，LC short fixture | 192 | 4096 / 1303 | 292.7 | 305.4 |

相同能量、链末态和 RNG。144 SR 5.33→3.93 s，但全步几乎不变，因为约
52 s 在局域能与梯度，42 s 在候选能量精确校验。288 的小 unique 池按原
规则直接 Woodbury 求解，约 2–3 s，真正瓶颈约 130 s 能量+梯度及
109 s 校验。不能把 raw 提速用于这些投影步。

本轮另外优化了 288 及更大的全空间投影导数的安全累加：
实际 192-root 普通/规范补偿投影固定池，能量+梯度核 28.89→26.43、
23.49→21.24 s（1.09–1.11x）。能量完全相等，导数最大差8.54e-14。
保持全图像；近节点、随机探针、较小尺寸和非相容布局保留原始路径。
288 完整步额外实测本核 300.2 s，而两次原版本为305.4/321.2 s，
算是小幅整体改善，不能宣称大幅 VAP 提速。

## 4. 3 核 vs 6 核

如果超算配额允许，特别是投影阶段 6 CPU 对 wall time 有用。本轮实际结果：

| 案例 | 3 核 s | 6 核 s | wall 提速 | 实测 CPU 时间变化 |
|---|---:|---:|---:|---:|
| 144 raw 8192 | 16.55 | 11.41 | 1.45x | +30% |
| 288 raw 8192 | 49.85 | 32.21 | 1.55x | +23% |
| 288 raw 16384 | 107.87 | 79.99 | 1.35x | +44% |
| 144 gauge/TR 8192 | 112.63 | 68.45 | 1.65x | +18% |
| 288 gauge/TR 4096，stream | 300.23 | 164.12 | 1.83x | +8% |

因此若计算时间优先于核心总配额，直接 `sbatch --cpus-per-task=6 ...`
可明显减少单 seed 墙钟时间。更多 CPU 也占用更多 Slurm 核时和内存；
若大量 seeds 同时跑而总 CPU 配额固定，raw 用 3 核可能更高吞吐。
这些本机结果不是超算实测。

若 FINAL_CONTINUATION=0，可使用仓库现有的 raw-only → 全扇区 screen →
冻结 shortlist → 每个扇区独立 Slurm array 的工作流，raw 与对称化给不同
CPU 配额，详见 README_ALL_SECTORS_zh.md、README_VMC_20261231_SUMMARY_zh.md。
分开提交的扇区仍从实际相同的 raw 祖先启动；要保持原训练和筛选选项，
不要无意更换扇区类型、V 的 continuation 方式或筛选预算。

本轮用实际保存的144-site LC raw checkpoint，screen 128样本覆盖44个
signed sectors，冻结两个候选 g006/g008，各做一小步复投影并分别优化两
个 TR 实分量（每态128样本，小规模工程验证，不是收敛物理结果）。
分别串行（3核）和两任务并行（各3核，共6核），以 AB/BA 次序各运行一次：
串行中位89.63s，并行46.05s，约1.95x；全部六个候选的能量与末态参数
逐字节哈希在两种调度中一致。这里用更多同时可用的核心换墙钟时间。

一个分开提交的例子（保留原来的所有训练、筛选、对称性设置）：

```bash
D=ed_benchmark/vmc_zeroT
ROOT=results/你的结果目录
# raw 阶段：原 seed array 使用 SECTOR_MODE=raw-only
# raw 都完成后：
python -u "$D/run_fullpf_sector_search.py" --raw-root "$ROOT"     --write-plan "$ROOT/sector_plan.json"
# 若原任务明确使用 gauge sectors，可加入 --gauge-sectors；不要为提速擅自改对称群。
N=$(python -c 'import json,sys;print(len(json.load(open(sys.argv[1]))["entries"]))' "$ROOT/sector_plan.json")
SECTOR_PLAN="$ROOT/sector_plan.json" SCREEN_ONLY=1     sbatch --array=0-$((N-1)) "$D/slurm_fullpf_sector_search_cpu.sh"
# 所有 screen 完成后：冻结原先所需的两个候选
python -u "$D/run_fullpf_sector_search.py" --plan "$ROOT/sector_plan.json"     --write-shortlist-plan "$ROOT/sector_top2.json" --sector-budget 2
J=$(python -c 'import json,sys;print(sum(len(e["sectors"]) for e in json.load(open(sys.argv[1]))["entries"]))' "$ROOT/sector_top2.json")
SECTOR_PLAN="$ROOT/sector_top2.json" SCREEN_ONLY=0     sbatch --cpus-per-task=3 --array=0-$((J-1)) "$D/slurm_fullpf_sector_search_cpu.sh"
```

务必对两个 screen/VAP 提交使用一致的 SECTOR_SCREEN_METHOD、
SECTOR_SCREEN_SAMPLES、SWEEP_SIZE、EVAL_BURN/EVAL_THIN 等，并在 VAP
提交继续使用与之前相同的 SECTOR_STEPS、TR_STEPS、RELEASE_STEPS、
SAMPLES、BASIS 等。若以前没有显式 SECTOR_STEPS，hybrid 的预算由
TRANSLATION_STEPS+POINT_STEPS+RELEASE_STEPS 决定。脚本默认值不一定是
你之前自定义的数值。不要在现有不同设置的 sector 目录里混算。

## 5. 内存提醒：不同 random seed 的实际变分空间不一样

288 full-space seed 有约82671个实参数（不是72周期限制约20463个）。
8192 unique roots 原 FP64 紧凑导数约5.05 GiB，16384 unique roots约10.1 GiB，
还不包括 SR 工作区。默认 MAX_MIB=8192 时部分全空间 seed 的大样本阶段
可能超预算。现在 raw schedule 在需要时提前打印保守上界，不减少样本，不
改变 stage identity。使用与实际 Slurm 内存申请相容的 MAX_MIB 或容量足够
的节点本地 SR_SCRATCH_DIR；不要把 MAX_MIB 当作 Slurm 内存申请。
PLAN_ONLY=1 可以查看随机种子对应 periodic72/full 预估类型。

对全空间 288/8192 做过真实矩阵检查：直接分块 mixed factor 虽能放进8GiB，
但矩阵很宽、精确 CG 只需32次，强行建 Gram 反而约67 s（普通 CG约10 s）。
新版会先尝试宽矩阵的有界原始精确 CG pilot；实际重放时间13.045→13.030 s、
方向逐位一致，避开不必要的 Gram。分块 factor 仅作合适时的内存方案；
不会盲目将其称为提速。

## 6. 扇区筛选及分析

保持全部允许的动量与小群扇区的 screen，不改变 shortlist 预算或规则。
commuted-guarded 只在其原有 guard 通过时使用 commuted 估计，否则自动
回到 direct PAV。1024样本实际 144 的44个扇区 guard 触发，原重复抽样流程
9.52→8.38 s，结果逐项一致；288 的96扇区 guard 通过，实际 screen 约21 s，
没有触发重复抽样，因此不把模拟 fallback 时间计作提速。

旧结果根目录可用 FULLPF_DEFER_AUTO_SCAN=1 避免每个 array seed 都重复跑
整目录分析，训练和单态测量未改变。计算结束后一次执行分析：

```bash
OUT_ROOT=results/你的结果目录 PLOT_WORKERS=3 \
    sbatch --cpus-per-task=3 ed_benchmark/vmc_zeroT/slurm_analyze_fullpf_symmetry_cpu.sh
```

对13个V、8 seeds的合成已验证manifest，26个PNG及所有CSV/text逐字节一致，
stage collector 9.22→4.11s（2.24x）。不是 Lustre 或整个分析脚本的实测
提速。收集器在一次运行内复用已验证的参数 SHA，仍核对文件与祖先完整性。

## 7. 整合版本回归与最新 launcher

最终整合版本 cac8ade 上选取31个测试文件，65项 pytest 全部通过。
包括本轮采样、参数残差、投影、报告/manifest、扇区筛选、SR内存等。
实际本机 bash 运行最新 Slurm launcher（非超算提交）：之前完成的288-site
raw smoke 15个稳定文件哈希全部保持一致并显示 reuse；新72-site 8192样本
raw单步实际完成。证明使用原来匹配的训练设置能够识别完成的 checkpoint。

实际单线程根计算拆分（不是整个训练速度）：288真实投影 roots 的
P×逆矩阵及 residual check 约0.54ms/root（最大分项），skew inverse
0.17ms、local H0.11ms、hopping0.13ms、导数0.15ms。单独 sweep inverse 约0.17ms，独立 LAPACK inverse+检查约0.50ms；
两者检查位置不同，不把这两个数直接当作等价的整个求逆路径提速。
因此后续优化优先精确图像内的 Green contraction，不靠省略图像。

## 8. 可复现资料

- README_PF_MIXED_DUAL_SR.md：混合双空间分解、宽矩阵 pilot、真实步验证。
- README_PF_MIXED_ROW_SR.md：行预条件器、混合残差修正及参数测试。
- README_PF_RAW_DRAW_TABLE.md：raw 固定参数表，288 sampler 1.16x 的独立测试。
- README_PF_PROJECTED_STREAM.md：全图像导数核。
- README_PF_SCREEN_REUSE.md、README_PF_REPORT_CACHE.md、README_PF_REPORT_DEFERRAL.md、README_PF_PLOT_WORKERS.md。
- reference_results 对应目录保留原始日志/JSON、基准代码和检测值。

最终的统一直接对照、各阶段预算、3/6核计时、完整投影步、实际两扇区
分开提交、screen1024、根核 profile、最新 launcher trace、resume 哈希及
65项回归记录，集中在 `reference_results/pf_20270103_final/`。
实际 split 与 profile 的脚本也一同附在仓库中。

## 9. 后续交叉验证（01/03 04:00，仍使用上述整合代码）

不同初态及不同物理参数的固定样本池上，检查了原始 SR 方程
`||(D^T D+shift I)d-g||/||g||`；16次求解全部低于10^-6，均使用原请求
shift，无额外阻尼。下表为 SR 部分时间（秒），不是完整一步：

| size / train samples | seed | V / shift | 旧选项 → 新选项 |
|---|---|---|---|
|144 / 8192|normal|2 / .10|10.20 → 5.59|
|144 / 8192|normal|4.5 / .02|13.56 → 7.78|
|288 / 8192|pf_dplus|2 / .10|18.10 → 20.09|
|288 / 8192|pf_dplus|4.5 / .02|35.48 → 18.13|
|288 / 8192|random_0005（full，q=(0,1/4)）|2 / .10|17.57 → 16.09|
|288 / 8192|同上|4.5 / .02|17.60 → 18.69|
|288 / 16384|normal|2 / .10|65.68 → 32.99|
|288 / 16384|normal|4.5 / .02|95.77 → 52.69|

各初值都使用真实 MC 池，单次配对时间不能外推为固定倍率。对 full
random 的两次精确 pilot，方向和残差逐位相同。额外测试 100/150/200/250/300
混合迭代预算：288/16384 ps_co_even 固定池分别42.07/49.09/30.82/35.87/44.96 s
（200取首尾中位数），144存在其它预算偶尔更快的情况，因此仍建议默认200，
不保证每一步最优。

真实连续训练（两组均用 `cac8ade`，只比较旧 SR 64/0/0 和新 256/200/1；
相同模型、初态、RNG、MC 和线搜索控制）：

| size/samples/seed | steps | 旧/新完整 raw 步中位数(s) | SR 中位数(s) |
|---|---:|---:|---:|
|144/8192/lc_opposite|12|20.01 / 13.18|12.66 / 6.13|
|288/16384/ps_co_even|10|123.95 / 85.51|79.92 / 40.33|

全部44步原始残差<10^-6，shift=.05，各组前4步的采样末态逐位相同，
之后由于有限精度差异触发不同的随机接受决定，轨迹不再逐位一致；随机数流
仍完全一致。因此在短训练后用独立的16384样本测量能量和精确的
LC/CO/CDW 关联，不以最终参数相同为判据。独立能量每site：
144 -0.312075(245) / -0.311668(243)；288 -0.259706(235) / -0.259528(318)。
差值分别 1.18 和 0.45 个合并链误差。
对应 intertriangle qmax 的 LC opposite / CO full / CDW full 在两组结果中
均相容（分别以各自的固定模式链误差比较，差值小于一个合并误差）。
这只是数值一致性检查，10、12步不是收敛结论，也不能判断相图。

可复现 JSON 和脚本位于
`reference_results/pf_20270103_final/further_validation/`。

## 10. 中途快速分析（显式可选）

如果只想刷新当前能量 vs LC/CO 散点及核心 CSV，而不是每个 V 的完整
对称性阶段路径、runtime/convergence 分析：

```bash
OUT_ROOT=results/你的结果目录 ANALYSIS_MODE=quick \\
    sbatch ed_benchmark/vmc_zeroT/slurm_analyze_fullpf_symmetry_cpu.sh
```

会重新运行完整校验的 energy/order 收集器，再画散点；不会用旧 CSV
假装新结果，也不会刷新阶段路径图和 runtime/convergence 报告。
默认 `ANALYSIS_MODE=full` 不变。实际两个扇区短测试结果目录中，full
与 quick 的3个核心 CSV/PNG 逐字节一致，quick 未修改8个阶段 PNG；
两次配对中位数7.79→5.29s（1.47x，单个小型本机结果目录）。
不是实际集群 Lustre 大目录耗时的保证。全部 V 完成后建议仍做一次 full。

## 11. 288-site 全空间及大样本的磁盘 I/O

在9.7GiB内存机器上实际生成了288/Nf88/full-space、16384 unique roots
的精确 FP64 紧凑导数（10,835,853,312 bytes，约10.09GiB），使用
`SR_SCRATCH_DIR` 映射磁盘。发现 sample-CG 预条件器逐列读取有严重
重复页读取。新版对大 mmap 采用逐行局部 gather（相同列、参数、原始
方程、阻尼；不是截断变分空间），RAM 的路径不变。
实际 rank256 选列 453.86→4.86s（两次配对中位，**仅选列**；
cache/文件系统极敏感）；rank64 冷/早访问25.06→5.16s，热缓存~.06s
两者相近。14项相关回归测试通过。详见 README_PF_MAPPED_COLUMNS.md，
不能把这个局部倍率当作整个 PF 的提速。

对 full-space 288 的16384样本，若超算资源允许，优先实际申请16–24GiB
每 seed，并将 `MAX_MIB` 与实际分配对应，避免反复走磁盘；
例如有24GiB实际内存时可以先试 `MAX_MIB=16384`。
注意这和周期限制 seed 不是同样内存要求。
