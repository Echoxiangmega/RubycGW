# Pfaffian：不同 BFGS depth 的时间、精度和内存比较

专用入口：`ed_benchmark/vmc_zeroT/compare_pfaffian_depths.py`。
默认 L1=L2=2（24 个物理格点）、Nf=6、V=3.5，depth 为 2、5、10、20。
固定 Pfaffian + 相同 Jastrow/backflow，只改变 BFGS 的重启周期。

## 笔记本运行

在仓库根目录，PowerShell 执行：

```powershell
git pull --ff-only
python -m pip install "numpy>=1.24" "scipy>=1.14" "matplotlib>=3.7" psutil
python ed_benchmark/vmc_zeroT/compare_pfaffian_depths.py --depths 2 5 10 20 --V-values 3.5 --steps 300 --samples 1024 --output results/pf_depth_compare
```

脚本默认在导入数值库之前设置 BLAS/OMP/MKL 为单线程，子进程继承设置；
需要更改时用 `--blas-threads 4`，同一比较中的所有 depth 使用相同线程数。
不需要自己写循环，也不需要手动分别运行 ED。

先快速检查可以用 `--steps 12 --samples 256`，另选一个输出目录。
如果 steps 小于 depth，大 depth 尚未触发重启，结果可能相同；短程测试不能据此判断最优 depth。

## 固定步数、固定时间和多 RNG

上面的命令比较相同步数下的实际耗时、内存、最终精度。
若要按相同训练时间比较，例如每组约 120 秒：

```powershell
python ed_benchmark/vmc_zeroT/compare_pfaffian_depths.py --depths 2 5 10 20 --V-values 3.5 --steps 100000 --time-budget 120 --samples 1024 --output results/pf_depth_equal_time
```

大 steps 上限用于避免先碰到步数限制。时间预算在完整优化步之间检查，最后一步可能略超时；
CSV 中记录实际时间和超出预算的秒数。ED 准备、初始化和最终测量不计入训练预算。
恢复后只获得剩余预算，不会重新获得 120 秒。

比较多个随机初态/采样 RNG：

```powershell
python ed_benchmark/vmc_zeroT/compare_pfaffian_depths.py --depths 2 5 10 20 --rng-seeds 2026 2027 2028 --V-values 3.5 --steps 300 --samples 1024 --output results/pf_depth_three_rng
```

同一个 RNG 下，不同 depth 的参数初值逐字节相同，并使用相同的初始采样 RNG。
程序核对 `initial_parameter_sha256`；任何不一致会报错。
不同 depth 各自在新进程中顺序运行，避免内存峰值受上一个 depth 的分配器状态影响。
不同更新方向会自然导致后续采样路径不同。多个 RNG 的计算量按组数增加。

## 精度如何评估

默认在固定 N 的 Hilbert 维数不超过 `--max-exact-states 200000` 时自动启用 ED。
2x2、1/4 filling 的维数为 C(24,6)=134596，默认会计算 ED。
同一个 V 的 ED/Hamiltonian 只构造一次，保存在 `references/`，所有 depth/RNG 共用。

训练默认是 Monte Carlo；结束后对最后一步参数进行完整固定 N 求和，
报告无最终 MC 测量误差的 E、E-E_ED、每格点误差、能量方差和已解析 ED 基态子空间的 fidelity。
不使用训练日志里最低的 noisy energy 代替最终能量，也不通过 ED 挑选训练中间步骤。

更大尺寸自动关闭 ED；可以显式 `--no-ed`。此时最后一步由新的独立 MC 链评估，
记录 MC error 和方差，**方差是诊断量，不是已知的真实基态能量误差**。
`--ed` 可强制开启，但超过精确求和上限会报错。
小体系可加 `--mode exact` 排除训练采样噪声；这会每步枚举全空间，计算量明显增加。

## 输出

输出目录包含：

- `depth_runs.csv`：每个 depth/RNG 的训练时间、进程总时间、各计算阶段时间、峰值 RSS、
  BFGS 历史内存、最终能量/方差/ED 误差等。
- `depth_summary.csv`：按 V/depth 汇总均值与跨 RNG 标准差；只有一个 RNG 时标准差留空。
- `depth_comparison_V_3p5.png`：训练能量随时间、最终精度、峰值内存和耗时四个面板。
- `depth_report.md`：汇总表、解释和图。
- 各 `V_*/depth_*/rng_*/`：逐步记录、参数、完整检查点和日志。
- `depth_settings.json`、`depth_runtime.json`：参数、数值库版本、线程数和源码哈希。

峰值 RSS 包含数值库、采样和中间数组；`peak_bfgs_history_mib` 单独记录历史向量实际存储。
历史存储量约为 2*K*P*8 bytes，但实际峰值受已接受步数和跳过的 secant 限制。
小体系中这部分很小，RSS 可能由其他工作空间或系统波动主导，所以不保证 RSS 随 depth 单调增长。

图中的连续曲线是训练估计，末端 x 是独立/精确最终评估；不能把 noisy 训练能量与精确最终能量混为一谈。
跨 RNG 标准差反映初始化/优化/采样路径的变化，与单次最终 MC 误差不同。
笔记本的温度、后台负载也会影响耗时；脚本不会自动宣称某个 depth 普遍最优。

## 中断恢复或追加 depth

```powershell
python ed_benchmark/vmc_zeroT/compare_pfaffian_depths.py --resume --output results/pf_depth_compare
```

省略的参数从 `depth_settings.json` 读取。完成的组会跳过，未完成的组恢复参数、采样链/RNG 和 BFGS 历史。
旧格式检查点仍按底层运行器规则恢复参数并重新预热。

```powershell
python ed_benchmark/vmc_zeroT/compare_pfaffian_depths.py --resume --output results/pf_depth_compare --depths 40
```

这会在保留原有 depth 列表的同时追加 40。`--rng-seeds` 也可以追加。
可以增加 steps 或同一模式下的时间预算；改变物理模型、采样设置、学习率，
或在固定步数和固定时间模式间切换时，应选一个新的输出目录。

测试：`OPENBLAS_NUM_THREADS=1 python -m pytest tests/test_pfaffian_depth_comparison.py -q`。
