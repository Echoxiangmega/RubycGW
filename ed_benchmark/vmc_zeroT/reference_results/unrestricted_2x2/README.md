# 2x2 物理原胞：全实空间 VMC 与 ED 对照

参数：Ns=24，Nf=6，t=1，t1=-0.5，t2=0.5，V=1.5；实 Jastrow + 四通道复数 backflow。
BFGS depth=2=min(L1,L2)，学习率 .05，单个 RNG seed=2026；同一 ansatz 的两个优化器初始参数 SHA256 完全相同。
ED 基准 E0=-8.385352792964609；Hilbert 维数 134596。最终能量和方差均精确求和，无最终 MC 测量误差。

## Monte Carlo 训练：60 步、每步 1024 个样本

| ansatz | optimizer | 最终 E | E-E_ED | 训练秒数 | 训练峰值 RSS / MiB | Jacobian / MiB |
|---|---|---:|---:|---:|---:|---:|
| slater | bfgs | -8.260528812 | 0.124824 | 82.12 | 65.63 | 0.000 |
| slater | sr | -8.267518252 | 0.117835 | 65.13 | 70.23 | 4.734 |
| pfaffian | bfgs | -8.219556324 | 0.165796 | 157.25 | 67.73 | 0.000 |
| pfaffian | sr | -8.259851551 | 0.125501 | 82.99 | 75.99 | 8.859 |

![MC comparison](mc/comparison.png)

这个短程单 seed 测试中，SR 比 depth=2 的 BFGS 更快，最终能量也较低。Pfaffian 训练尚未超过 Slater，说明不能把参数更多或表示更一般等同于优化已充分收敛。
BFGS 的主要耗时来自采样/local energy 和相关采样回溯，而不是历史递推；它并没有在这个小体系上自动提速。

初始试跑发现 Pfaffian SR 有 10 步未达到 CG 容差，随后加入从已有解重试和独立残差检查，并重跑整个 Pfaffian/SR 分支；本表和图使用重跑后的结果。其余分支原本全部满足容差，算法和结果无需改变。

## 全枚举梯度：6 步，排除训练采样噪声

| ansatz | optimizer | 最终 E | E-E_ED | 训练秒数 | 训练峰值 RSS / MiB | Jacobian / MiB |
|---|---|---:|---:|---:|---:|---:|
| slater | bfgs | -8.121621454 | 0.263731 | 34.71 | 177.80 | 0.000 |
| slater | sr | -8.187231671 | 0.198121 | 37.53 | 760.79 | 622.293 |
| pfaffian | bfgs | -8.156286386 | 0.229066 | 55.88 | 179.88 | 0.000 |
| pfaffian | sr | -8.190280769 | 0.195072 | 65.36 | 1303.06 | 1164.489 |

![Exact-gradient comparison](exact/comparison.png)

该测试每步对全部 134596 个构型求和，因此 SR 完整 Jacobian 的存储成本明显。BFGS 不保存这张矩阵；Pfaffian 的训练 RSS 约 180 MiB，而 SR 约 1303 MiB。六步仅用于算法/存储对照，不表示能量收敛。

## 核验与复现

- 解析复数梯度（含非零 backflow）对有限差分、两粒子 local energy 对 ED、六粒子 Slater/Pfaffian 嵌入、精确节点导数均已核验。
- 额外对完整 24-site、6-particle Pfaffian 能量做方向差分：解析 -0.1360291176306，数值 -0.1360291284058，绝对差 1.08e-8。
- BFGS 双循环与显式逆 Hessian 更新一致；SR 与稠密线性求解一致；CG 重试、失败检查和 Jacobian 分配前内存上限有测试。
- `OPENBLAS_NUM_THREADS=1 python -m pytest tests/test_unrestricted_vmc.py -q`：7 passed。原有 `tests/check_quarter_competing_vscan.py` 也通过。
- 运行命令见 [UNRESTRICTED_VMC.md](../../UNRESTRICTED_VMC.md)。MC: `--steps 60 --samples 1024 --chunk-size 128 --ed`；exact: `--mode exact --steps 6 --chunk-size 256`。其余用默认参数。
- 使用 CPU，OPENBLAS_NUM_THREADS=1、OMP_NUM_THREADS=1；RSS 每 10ms 采样，训练和最终 ED 评估分开。短时 CPU 基准并非隔离机器上的多重复性能测试，时间应理解为本次运行结果。
- 存档包含逐步轨迹、初始化/最终参数、配置和 ED 参考摘要；大型 Hamiltonian 和完整态向量可由命令重新生成。
- 这些结果没有证明哪一种算法普遍更好，也没有确定超导序；需要增加迭代、比较多个 RNG/depth/学习率并测量配对关联。
