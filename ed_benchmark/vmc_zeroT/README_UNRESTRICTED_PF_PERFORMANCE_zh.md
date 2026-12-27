# 无超胞约束 Pf：参数、精确提速和可选 SR 尺度化

独立全空间 Pfaffian 扫描、开壳层对照、采样提速及有限动量配对分析见 [README_FULLPF_zh.md](README_FULLPF_zh.md)。

入口仍为 `run_unrestricted_supercell.py`。L1=L2=4 是 288-site 物理环面，
不是 periodic72 入口的 L1=L2=2。优化中不绑定 F 的空间平移，也不固定总动量。

## 哪些参数可以无损去除

F 为复反对称矩阵，目前已经只训练上三角：轨道部分实坐标为 Ns(Ns-1)，
288 sites 时为 82656；加默认 7 个 Jastrow、4 个复 backflow 共 82671。
反对称性已经用于压缩，不能再以同一理由把这个数减半。

固定偶数 Nf 时，F→cF 将整个振幅乘以 c^(Nf/2)。因此整体尺度、整体相位是
两个普遍存在的实冗余方向；中心化 log 导数会消去它们对归一化态的一阶影响。
本次没有额外改变 F 的规范或参数布局，以保持旧参数文件直接可读。
仅固定这两个坐标无法显著减少八万多个参数的计算。

Slater 极限附近会出现更多冗余或弱响应方向，但它们未必在一般配对态中仍冗余。
不能把它们全部永久删除。特别是：固定 F 的低秩、删掉远距离配对或只保留实数，
都属于增加变分约束，并非一般意义上的无损去冗余。

有限 M 个样本估计的实 SR 矩阵秩最多为 2(M-1)，也不意味着只需要保留这么多
物理参数。Woodbury/样本空间求解利用这个计算结构，保留完整参数方向。
本次 288-site 测试池的 7 个中心化 Jastrow 特征满秩，4 个 backflow 通道矩阵也
线性独立；没有据此删减这些关联因子。

## 默认启用的精确梯度提速

原来的 full-space Pf log 导数使用稠密 R.T c R，以及每个 backflow 通道的
dR F R.T。新 Numba 路径仅遍历 backflow 的结构非零项，复用 F R.T，计算相同的
完整上三角导数和全部 backflow 导数。零 backflow 初值处仍保留非零 eta 导数。
Jastrow 特征也按固定 Nf 的恒等式计算，不再在每个构型上做完整 Ns×Ns 收缩。
无需重复计算梯度中未使用的 Pfaffian 对数。

保持 complex128/float64，无 fastmath、幅度截断、参数截断或采样改变。
条件数估计超过 1e10 的根，以及稀疏矩阵构造后求逆失败的批次，回到原稠密参考
路径，避免节点附近的求和顺序差异被放大。summary 中记录 derivative_fallbacks。
精确枚举所需的节点余子式导数仍使用原来的 dense/cofactor 路径。
Slater 和 periodic72 的导数实现不受这条 full-space 专用路径影响。

Numba 可用时默认自动启用；缺少 Numba 时保留 NumPy 实现。

```bash
python -m pip install 'numba>=0.59'
# 正常运行中启用
--kernel-backend numba --derivative-kernel auto
# 独立稠密参考，用于核对
--derivative-kernel dense
```

## 288-site、1024 样本对照

硬件 AMD EPYC 9V45，BLAS 3 线程，Ns=288、Nf=72、16 chains、burn=16、thin=2、
sweep-size=90、chunk=32、V=3.5。以 lc_same 初态为基础，构造非零 Jastrow 和复
backflow 的固定测试参数；这不是声称已训练收敛的态。
两个实现使用完全相同的参数、样本、SR 方程、精度和 line-search。
排除 JIT 预热、初始化、写文件和最终测量。

| 部分 | dense 参考 | sparse auto |
|---|---:|---:|
| 采样，共用 | 12.659 s | 12.659 s |
| 局域能量，共用 | 2.709 s | 2.709 s |
| 梯度 | 4.379 s | 1.992 s |
| SR 求解 | 1.731 s | 1.574 s |
| 一次 line-search | 2.522 s | 2.693 s |
| 合计 | 24.000 s | 21.627 s |

此例梯度约提速 2.2 倍，整步约节省 10% 时间；不同硬件和参数点不能直接按秒换算。
完整 Jacobian 仍为 1354481664 bytes（约 1.26 GiB），本次没有降低精度或减少存储
的参数数目。梯度相对差异约 1e-13，SR 更新相对差异约 1e-14，接受后的同池能量
一致；没有额外 damping，两个实现均一次 line-search 接受。

采样是此例最大耗时。单独把采样 BLAS 从 3 线程改为 1 线程，得到相同样本和接受率，
时间 12.66→11.71 s，收益有限；因此没有为这次测试再改变默认线程策略。
减少 burn/thin 或移除全局提议会改变采样行为，本次没有采用。
8192 样本的完整无约束 Jacobian 单独就约 10.1 GiB，应按完整工作集配置内存。

复现（从仓库根目录）：

```bash
python ed_benchmark/vmc_zeroT/benchmark_unrestricted_derivatives.py \
  --samples 1024 --threads 3 --output results/pf_derivative_benchmark
```

该命令会保存较小的 pool.npz（theta 与占据构型，不包含完整 Jacobian）和 JSON。
后续可通过 `--pool results/pf_derivative_benchmark` 复用参数/样本；此时合计时间沿用
原报告的采样耗时。添加 `--compare-diagonal` 可对照下面的可选 SR，不应把其同池
重加权能量当作独立验证的收敛收益。

## 可选：按尺度正则化 SR

默认保持原方法：`(S + shift I) delta = gradient`。
新增 `--sr-regularization diagonal`：

`D_i = max(S_ii, sr_diagonal_floor * max_j S_jj)`

`(S + shift D) delta = gradient`。

通过归一化 Jacobian 列复用现有 Woodbury/CG，未额外复制一份大 Jacobian；所有
参数继续参与优化。求解后检查原坐标下的方程残差，仍要求达到 cg-tol；求解器内部
为保证这个精度可使用更紧的容差。数值失败仍保留 checkpoint，不会放宽精度。
这是有意改变正则化方式，和默认绝对 shift 的数值不能直接当作同一强度。
日志标明 reg=diagonal；cg_relative_residual 是原坐标残差，sr_scaled_relative_residual
是内部尺度化方程残差。自适应 damping 若发生仍单独记录。

18-site、Nf=4、V=3.5、完整固定 N 精确求和、相同 lr=0.03、shift=0.05、20 步的
对照如下，三种初态均接受 20 步：

| 初态 | absolute 最终能量 | diagonal 最终能量 |
|---|---:|---:|
| lc_same | -5.409699155 | -5.443806300 |
| random_normal | -5.435423691 | -5.449947443 |
| random_pair | -5.435110710 | -5.449857219 |

这是小尺寸收敛测试，不证明 288-site 必然更快。288-site 的同一测试池上，diagonal
通过原方程残差检查且没有额外 damping，但第一步的同池能量并不优于 absolute。
因此默认仍为 absolute；不声称新方法在所有阶段都占优。

直接 Python 使用：

```bash
python ed_benchmark/vmc_zeroT/run_unrestricted_supercell.py \
  --L1 4 --L2 4 --optimizer sr --kernel-backend numba \
  --sr-solver auto --sr-dual-max-rows 4096 \
  --sr-regularization diagonal --sr-diagonal-floor 1e-6 \
  --max-jacobian-mib 32768 --seeds lc_same --V-values 3.5 \
  --output results/unrestricted_pf_diagonal_test
```

该示例使用原入口的默认三阶段，完整最终评估与关联量计算保持不变。比较 absolute
时应使用另一输出目录，保持同样的物理、初始化和采样参数；最终使用独立能量评估。

原 `slurm_unrestricted_supercell_cpu.sh` 已转发这些可选项。可在提交前设置：

```bash
export OPTIMIZER=sr
export KERNEL_BACKEND=numba
export SR_REGULARIZATION=diagonal
export SR_DIAGONAL_FLOOR=1e-6
export SR_DUAL_MAX_ROWS=4096
export OUT_ROOT="$PWD/results/unrestricted_pf_diagonal_4x4"
sbatch ed_benchmark/vmc_zeroT/slurm_unrestricted_supercell_cpu.sh
```

该 sh 的优化器默认仍是原来的 bfgs；需要 SR 时显式设置 OPTIMIZER。
改进每步下降还应检查实际 line-search 缩步、Euclidean 步长上限和窗口平均能量。
本次 288-site 测试没有触发步长上限或额外 damping，不能把那些机制预先当作该点的
瓶颈。SPRING/动量型 SR 也是可研究的方向，但其随机优化超参数需要独立测试，
本次没有叠加到现有算法里。

参考：Tahara and Imada, JPSJ 77, 114701 (2008), https://arxiv.org/abs/0805.4457；
Goldshlager et al., https://arxiv.org/abs/2401.10190。

## 验证

78 项相关测试通过，覆盖独立稠密公式、方向有限差分、整体尺度/相位规范方向、
节点附近回退、完整 SR 方程残差、尺度变换协变性、异常时恢复 Jacobian、续算、
原三/四阶段日程、periodic72 兼容性，以及融合测量。
原有详细日志测试显式启用 verbose，默认 compact 日志保持不变。
原始测试报告位于 reference_results/unrestricted_pf_performance/；小系统下降改善
与大系统单步计时的验证范围不同，不能相互替代。
