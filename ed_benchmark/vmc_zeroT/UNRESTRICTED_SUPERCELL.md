# 原 ring3 超胞几何上的全实空间 K-BFGS

入口 `run_unrestricted_supercell.py` 沿用旧 `run_supercell_vscan.py` 的物理几何：

    M = [[1,1],[-1,2]] @ diag(L1,L2)
    Ns = 18*L1*L2

2x2 是 72 格点；4x4 是 288 格点，1/4 filling 对应 72 粒子。
保留物理 PBC，但不要求波函数在 18 格点超胞平移下为本征态。
不使用 Bloch 分块、不固定各 k 的粒子数、不投影 C3 或平移，不锁定 CO/LC/SDW/配对对称性。
旧 primitive benchmark 入口及其 `Ns=6*L1*L2` 定义保持不变。

## 变分空间与优化

默认 Pfaffian，直接优化整个复数反对称 F[Ns,Ns] 的上三角：

    Psi(n) = Pf[(T(n) F T(n).T)_occ,occ] exp(J(n))
    T(n) = I + sum_k eta_k B_k diag(n-Nf/Ns)

F 有 Ns*(Ns-1) 个实参数，不绑定不同超胞的矩阵元素。
默认沿用 7 个 bond-aware Jastrow 通道与 4 个复数 backflow 通道
（t_A、t_B、t1、t2）。这些相关因子的通道参数共享，但不会使自由的 F 满足平移对称性。
可用 `--backflow none` 关闭 backflow。`--ansatz slater` 可使用任意 Q[Ns,Nf]，
此时必须通过 `--seeds` 排除配对初态。Pfaffian 要求偶数 Nf。

沿用最新版有限深度 K-BFGS：同一采样池两端计算 secant，新端重要性重加权；
相关采样回溯检查；不保存完整样本 Jacobian 或 P*P Hessian；
每 K 个接受步重启，非正曲率跳过。**这里 K 是 `--bfgs-depth`，不是动量 k。**
Python 默认 K=min(L1,L2)，超算脚本明确设 K=10，可通过 BFGS_DEPTH 修改。
没有新增 BFGS/SR 比较，结果表为 `branch_scan.csv`。

## V 连续扫描与方向

默认 `--scan-mode continuation --direction up`，扫描 V=0.5,0.7,...,3.5。
可通过 `--V-min/--V-max/--V-step` 指定区间，也可使用 `--V-values` 给出任意列表；
这两种指定方式互斥。step 始终为正；up 按从小到大排列，down 按从大到小排列。
如果步长未恰好落在 V-max，最后仍包含 V-max。

每个 seed 单独形成连续分支：第一个端点由该 seed 初始化，之后的 V 完整继承
前一个 V 的最终 F/Q、Jastrow、backflow 参数，不重新加随机扰动。
跨 V 时重置 K-BFGS 历史并重新预热采样链；同一 V 内中断续跑则恢复其完整历史、链和 RNG。
`summary.json` 保存初/末参数 SHA256 及前一个 V 的路径，便于核对参数确实传递。
`--scan-mode independent` 可保留各 V 独立初始化的运行方式。
up 与 down 分别从各自区间端点的 seed 开始，互不借用另一个方向的结果。

## 初态

全部 seed 只决定初值，优化时使用相同的全实空间自由度。
SD/ISD 的初始键型使用旧 18 格点 pattern 的平铺，避免把一个局部 star 当作全系统周期初态。

| array | seed | 初值 |
|---:|---|---|
| 0 | normal | 正常态低能轨道 |
| 1 | sd | 旧 SD 键型 |
| 2 | isd | 旧 ISD 键型 |
| 3 | ps_co_even | 三角形内零迹电荷型 (1,-1/2,-1/2)，A/B 同号 |
| 4 | ps_co_odd | 同一电荷型，A/B 异号 |
| 5 | lc_same | A/B 同向 loop current |
| 6 | lc_opposite | A/B 反向 loop current |
| 7 | sdw | 三 M 点 tetrahedral pseudospin 场 |
| 8 | pf_s | Slater 嵌入加 s 配对源 |
| 9 | pf_dplus | Slater 嵌入加 d+id 配对源 |
| 10 | random_normal | 正常态轨道加全实空间复随机扰动；初始 F=Q J0 Q.T |
| 11 | random_pair | 同样的随机轨道，加虚轨道空间内复反对称随机配对 |

`random_normal` 在任何 jitter 下仍是 Slater 的 Pfaffian 嵌入，初始 rank(F)=Nf；
`random_pair` 的额外配对由 seed-amplitude 控制，jitter=0 时仍存在，通常 rank(F)>Nf。
这一区别指固定 N 波函数是否超出单个 Slater，不用 F 是否非零来区分。
两个随机 seed 都可通过 `--rng-seed` 重现。

配对仅考虑 s 和 d+id，沿用已有 E-orbital A–B 的反对称源；
名称指辅助源的 form factor，F 初值是在嵌入 Slater 的 F 上加源，不是旧 BdG 自洽解。
配对源当前要求 t1=-t2。SDW 要求两个 ring3 重复数都为偶数，否则报错；
奇数尺寸可指定不包含 sdw 的 seed 列表。所有尺寸均先验证粒子数为整数。

## 直接运行

依赖 numpy、scipy>=1.14、matplotlib；Windows 另需 psutil。无 JAX/NetKet 依赖。
在仓库根目录：

```bash
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 python ed_benchmark/vmc_zeroT/run_unrestricted_supercell.py \
  --L1 4 --L2 4 --filling 1/4 --t 1 --t1 -0.5 --t2 0.5 \
  --V-min 0.5 --V-max 3.5 --V-step 0.2 --direction up \
  --bfgs-depth 10 --steps 100 --samples 1024 \
  --eval-samples 8192 --pair-samples 128 --pair-origins 4 --chunk-size 32 \
  --output results/unrestricted_ring3_4x4/continuation/up
```

默认依次跑表中 12 个 seed，各 seed 的连续扫描参数互相独立。
down 扫描将 `--direction up` 改为 `--direction down`，并使用另一个 output 目录。
不指定 output 时，程序根据 L1/L2、scan-mode、direction 自动选择不同目录。
可用 `--seeds lc_same lc_opposite ps_co_even ps_co_odd pf_s pf_dplus random_normal random_pair`
选择部分。快速流程检查可先使用 2x2、`--steps 2 --samples 32 --eval-samples 64
--chains 4 --burn 1 --eval-burn 2 --pair-samples 16 --pair-origins 2`。
这组小样本仅检查流程，不用于物理判断。

## 超算数组

```bash
mkdir -p logs
sbatch --export=ALL,L1=4,L2=4,V_MIN=0.5,V_MAX=3.5,V_STEP=0.2,DIRECTION=up,STEPS=100,SAMPLES=1024,BFGS_DEPTH=10 \
  ed_benchmark/vmc_zeroT/slurm_unrestricted_supercell_cpu.sh

sbatch --export=ALL,L1=4,L2=4,V_MIN=0.5,V_MAX=3.5,V_STEP=0.2,DIRECTION=down,STEPS=100,SAMPLES=1024,BFGS_DEPTH=10 \
  ed_benchmark/vmc_zeroT/slurm_unrestricted_supercell_cpu.sh
```

默认 array=0–11，每个任务跑一个 seed 的整条 V 扫描。结果放在
`results/unrestricted_ring3_4x4/continuation/<direction>/seed_<seed>/V_<V>/pfaffian/<seed>/bfgs/`。
单个 seed：使用 `sbatch --array=11 ...`。多 V 可提前
`export V_VALUES='1 1.5 2.5 4'`，再 `sbatch --export=ALL,...`。
使用 V_VALUES 时不要同时导出 V_MIN/V_MAX/V_STEP；单点检查仍可使用 `V=1.5`。
默认不设置任何 V 参数时扫 0.5–3.5、步长 0.2，而非单个 V。
`SCAN_MODE=independent` 切换为独立初始化，每个模式和方向使用不同输出目录。
多组独立 RNG 请设置不同 RNG_SEED 和 OUT_ROOT，避免覆盖。

相同提交命令会自动续跑已有输出。checkpoint 原子保存参数、Markov 链、RNG、
BFGS 历史和计时；已完成任务跳过。某个 V 在 time-budget 内未达到目标步数，
会保存该点并暂停整条扫描，不把未完成结果传到下一个 V；再次提交相同命令即可继续。
已有下游 V checkpoint 后不允许直接增加 STEPS，以免使它们的初值来源失效；
要整体增加预算，请另设 OUT_ROOT 重跑。旧版独立扫描仍按原模式恢复，
不能在同一输出目录内切换为 continuation，也不能切换 up/down。
Python 入口只给原目录即可恢复：

```bash
python ed_benchmark/vmc_zeroT/run_unrestricted_supercell.py --resume \
  --output results/unrestricted_ring3_4x4/continuation/up
```

数组任务结束后汇总：

```bash
python ed_benchmark/vmc_zeroT/collect_unrestricted_supercell.py results/unrestricted_ring3_4x4
```

汇总保留 scan_mode、direction、seed，图中 up/down 分开绘制，不会连成同一条曲线。

## 最终关联量

最终测量使用最后一步波函数和独立预热的 MC 链，不使用训练最低噪声能量挑选参数。
所有 seed 都计算相同的观测量，不把 seed 名称当作优化后相的标签。

- `site_density.csv`：每个格点密度及真实坐标。
- `bond_observables.csv`：全部 t/t1/t2 键的 rho、实键序和定向电流；图中包含三角形外的键。
- `triangle_observables.csv`：每个三角形的粒子数及按旧约定定义的定向平均环流。
- `charge_structure.csv`：全部允许 q 的六分量 CO 最大本征值，raw/connected。
- `pseudospin_map.csv` / `pseudospin_structure.csv`：E 双态的对齐 pseudospin，
  使用 sigma_a、无额外 1/2；全部 q 的 A/B even/odd 分量和 connected 关联。
- `correlations.npz`：完整密度二阶矩、密度协方差、三角形电流二阶矩/协方差、
  pseudospin 二阶矩/协方差、坐标、torus matrix 与各三角形占据数概率。
- `observables.json`：历史同归一化的 LC same/opposite、CO_E/CO_N、
  local/intertriangle 分解、B_star 及二阶矩和单占据概率等。
- `pair_correlations.csv/npz`：多个明确位置的远距离三方向 3x3 配对关联矩阵，
  以及 s/d+id form factor 的投影。每个 origin 使用其最远 minimum-image partner；
  各 origin 的数值与最终平均都保留。没有假定不同 origin 等价。
- `spatial_observables.png`：密度、全系统各类键电流和远距离配对关联。
- `branch_scan.csv/png`：所有初值分支的最终独立能量与关联量。

配对算符和旧 competing 脚本一致：P_(R,u)=sum_ij M_ij c_i c_j；
C_uv=<P_(a,u)^dag P_(b,v)>；报告 f^dag C f，其中 f 的三方向范数归一为 1。
PAIR_SAMPLES/`--pair-samples` 控制成本，0 关闭配对测量。
MC 配对样本按完整链帧从最终测量中间隔抽取，向下取整为 chains 的倍数；
非零时至少为 chains。误差按链与时间分块估计，短链需要增加采样检查。
固定 N 的 <cc>=0；远距离配对关联仍需多尺寸分析后才能判断超导。

LC/pseudospin 二阶矩用 Hermitian 算符的局域估计量 Gram 矩阵。
小体系 exact 模式直接计算 O|psi>，保留波函数精确节点上的贡献。
通常 MC 的随机复初值有完整支撑；若刻意保留具有精确节点的特殊态，
局域估计量二阶矩可能遗漏节点贡献，需 exact 检查或加入小随机扰动。

这是 CPU 全矩阵参考实现，F 参数数目、部分中间数组随 Ns^2 增长，
采样与关联测量会反复评估完整 Pfaffian。4x4 的耗时不能从旧 Bloch/Slater
Woodbury 版本直接外推；先短跑检查每步时间，再决定训练与最终采样预算。

验证：`OPENBLAS_NUM_THREADS=1 python -m pytest tests/test_unrestricted_vmc.py
tests/test_unrestricted_resume.py tests/test_unrestricted_supercell.py -q`。
