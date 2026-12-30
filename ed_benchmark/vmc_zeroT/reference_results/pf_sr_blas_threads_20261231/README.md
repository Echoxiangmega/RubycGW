# Pfaffian SR：实测 BLAS 线程数选择（2026-12-31）

固定同一物理采样池和 SR design，只改变 SR 的 BLAS 线程限制。不是改变 sampler
线程数、样本、对称性图像、模型参数或正则化精度。测试机 AMD EPYC 7763，9 个可用
affinity CPU，NumPy OpenBLAS 0.3.34、SciPy OpenBLAS 0.3.30。云机有其他负载，
每个预算以不同顺序运行两遍，保留单次 wall/CPU seconds，不将秒数当作超算集群保证。

288 sites，88 粒子，raw 72 周期参数，V/t=4、t1/t=-.5、t2/t=.5、n=11/36，
8192 samples、32 chains、micro124、burn6、global_probability=.01、sampling threads3。
真实 SR (16384,20463)；rank64，shift=.05，目标残差1e-6。全部八次都在原 shift
完成416次 sample-CG，无自适应 shift 重试；采样池和梯度 SHA 一致。

| BLAS threads | wall s (两次) | CPU s (两次) | 原 shift 残差 | 方向相对差 vs 3 |
|---:|---:|---:|---:|---:|
|1|49.42 / 49.06|49.57 / 49.23|7.97e-7|3.90e-8|
|2|41.14 / 32.63|82.04 / 65.56|7.79e-7|2.37e-8|
|3|38.71 / 28.58|115.26 / 85.79|7.68e-7|0|
|6|31.12 / 27.39|167.47 / 147.03|7.53e-7|5.44e-9|

中位 wall 49.24 / 36.88 / 33.64 / 29.25 秒；中位 CPU 49.40 / 73.80 / 100.53 /
157.25 秒。线程扩展在这类内存带宽消耗很大的 SR 乘法中远低于线性：
第二次 3→6 仅 28.58→27.39 秒，CPU 却 85.79→147.03。默认 Slurm 3 CPU/task
仍建议用3（不要超配6线程）；如果可用 CPU 紧张或特别关注 CPU 总消耗，1/2 也可测试。
CPU seconds 是实际进程消耗，不等同 Slurm 按分配资源计费；同一任务申请3 CPU
即使只用1 BLAS线程也不意味着少支付其余2 CPU。其他每步开销未计入本表，
6线程的整步加速必小于 SR 单项加速。该测试使用目前稳定的 FP64 rank64 求解器，
不代表任何后续近似预条件/混合精度改进的线程最佳值。

复现：
```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python ed_benchmark/vmc_zeroT/benchmark_fullpf_sr_threads.py \
 --output /tmp/pf_threads288.json --sites 288 --samples 8192 --threads 3 \
 --blas-threads 3 1 2 6 2 6 3 1
```
原始 JSON 同目录，含每次 BLAS 实际线程、残差、direction差、采样 SHA 等。

## 144-site 完整投影 + TR 同设计复测

CO even 初态，Γ/lg_A1+TR，48 完整图像，release 使用生产垂直于周期约束的
.005 扰动，其他参数同上。7118 unique samples，real-TR design (7118,20607)，
所有运行共120次 sample-CG 于 shift=.05 完成，未加 damping。

| BLAS threads | wall s (中位) | CPU s (中位) | 原 shift 残差 | 方向相对差 vs3 |
|---:|---:|---:|---:|---:|
|1|11.95|12.14|3.96e-7|2.99e-7|
|2|7.91|15.95|7.28e-7|1.72e-7|
|3|7.35|22.08|5.12e-7|0|
|6|6.33|37.49|8.02e-7|2.14e-7|

同样看到 3→6 SR wall 仅下降约14%，CPU 增加约70%。这里只计求解实际 SR 方程，
不含48图像完整局域能量/梯度，不能将该数当作每步优化时间。若样本相关性或 checkpoint
导致更少 unique rows，求解器可能走 direct Woodbury，线程缩放也会不同。
对已充分收敛的不同物理态仍需按实际样本与 CPU 节点测量。

```bash
python ed_benchmark/vmc_zeroT/benchmark_fullpf_sr_threads.py \
 --output /tmp/pf_threads144TR.json --sites 144 --samples 8192 --threads 3 \
 --blas-threads 3 1 2 6 2 6 3 1 --full --momentum gamma --point lg_A1 --tr \
 --seed ps_co_even --release-jitter .005
```
