# 配对关联的精确低秩更新

独立全空间 Pfaffian 扫描、开壳层对照、采样提速及有限动量配对分析见 [README_FULLPF_zh.md](README_FULLPF_zh.md)。

`unrestricted_observables.py` 的最终配对测量现在复用根构型的逆矩阵；Pfaffian
有密度 backflow 时还复用 F R.T。两个粒子的移动直接作一次联合低秩更新，
不通过中间波函数，因此中间构型恰好为节点时也可以正确计算最终非零关联。

这条路径保留所有非零 backflow 修正、原有 Jastrow、四算符 Fock 符号和配对方向
系数，不做空间截断、样本删减或精度降低。浮点类型仍为 float64/complex128，
Numba 不启用 fastmath。多个测量起点共享同一批根逆矩阵和投影，内存由
`CHUNK_SIZE` 控制，不随全部配对样本数线性保留逆矩阵。

Slater、无空间约束 Pf、periodic72 Pf 和新的 Slater→Pf 工作流均使用同一接口。
`AMPLITUDE_KERNEL=cached`（现有默认）自动启用；`KERNEL_BACKEND=auto` 在安装了
Numba 时使用编译核，未安装时仍有精确的 NumPy 低秩路径。
原来的完整重算路径保留为独立核对方式；病态根构型也会自动回退到完整重算。
最终关联同时测量 s、d+id、d-id、dxy、d(x²-y²)、f_ab 和 f_nnn。
两种 f 对应跨 A–B 与同类三角形两种不同的投影配对算符；f_nnn 有 A–A 和
B–B 两组键，因此按六个定向键归一化，f_ab 按三个键归一化。各通道共用同一批
样本和根构型缓存；加入 f 后仍需计算额外的四算符目标，测量耗时会增加。

## 同样本计时

288 sites、Nf=72、复杂 bond backflow、3 个 BLAS 线程、4 个起点、chunk=32：

| 配对样本数 | 原完整重算 | 缓存联合更新 | 提速 |
|---:|---:|---:|---:|
| 128 | 4.94 s | 0.374 s | 13.2× |
| 1024 | 40.23 s | 2.994 s | 13.4× |

1024 行为两次计时的中位数，按 full/cached 和 cached/full 交替执行。
此表是加入 f 之前仅计算 s/d 的基准，不能作为新增 f 后的总耗时估计。
计时包含根缓存构造和四个起点的全部配对测量，不含采样和首次 JIT 编译。
两条路径使用完全相同的参数、构型和起点；逐样本比较 3×3 复配对方向矩阵，
1024 样本的最大绝对差约 2e-12、RMS 差约 2e-14，无完整重算回退。
这是单机测量，超算上的秒数仍取决于 CPU、线程和当前波函数的条件数。

原始记录在 `reference_results/pair_updates_288/`。

## 使用和复现

更新后用原来的提交脚本即可。样本数仍由用户的 sh 参数决定，例如：

```bash
PAIR_SAMPLES=1024
PAIR_ORIGINS=4
```

128→1024 只改变配对测量，不改变训练或最终能量样本数。本次 1024 样本的加速测量
甚至比原来 128 样本的完整重算更快，但更精确的关联仍需要检查误差、空间分布和尺寸。
`EVAL_SAMPLES=16384` 不会自动把配对样本数设为 16384。

在仓库根目录复现：

```bash
OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 \
python ed_benchmark/vmc_zeroT/benchmark_pair_updates.py \
  --L1 2 --L2 2 --samples 1024 --origins 4 --repeats 2 \
  --output results/pair_updates_benchmark.json
```

这里 L1/L2 为 72-site 重复数，默认生成带非零 Jastrow 和复杂 backflow 的全空间 Pf。
可以指定 `--run-dir /path/to/worker`，读取其 `config.json` 和 `final_params.npz`，
在自己的优化终态上比较；源文件只读。也可用 `--ansatz slater` 或 `--backend numpy`。

## 输出和验证

`pair_correlations.csv`、`pair_correlations.npz` 和原有 s/d+id 汇总量的含义不变。
CSV 和独立配对图新增 f_ab、f_nnn；NPZ 的 `channel_samples` 在原五通道后追加
两种 f，并保存 `f_ab_matrices`、`f_nnn_matrices`。`observables.json` 的
`pair_channel_names` 给出通道顺序。
最终链中选取哪些样本、误差估计、配对起点及最远伙伴的选择均不改变。
summary/observables 新增：

- `pair_measurement_kernel`：cached/full。
- `pair_cache_root_builds`：构造根缓存的构型数，起点共享缓存。
- `pair_ratio_count`、`pair_full_fallbacks`：缓存路径的比值数量和回退数量。
- `pair_measurement_seconds`：配对测量时间。

核对覆盖非零 Jastrow 和复 backflow 的振幅比、Slater/Pf、NumPy/Numba、重叠及同起点算符、
精确中间节点和最终节点、病态根回退、共享根的内存界限、periodic72、Bloch Slater、
精确 Slater→Pf 起点、288-site，以及逐样本矩阵和最终 CSV/NPZ 汇总的一致性。
相关 170 项回归分批核对通过。壁钟耗时是运行诊断，不要求不同调用的秒数相等；
所有物理量及保存的逐样本矩阵仍作数值一致性比较。
