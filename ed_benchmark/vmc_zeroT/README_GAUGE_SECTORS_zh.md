# t1=-t2 的规范补偿空间对称性（偶数 Nf）

原来的平移 + 普通点群扇区仍是合法的变分空间划分；但对于带符号的
Ruby 跃迁，部分交换 A/B 三角形的空间操作需要附加一个轨道规范变换才
与哈密顿量对易。对固定偶数 Nf，使用
`U_g |X> = sign(g,X) (-1)^(sum_{i in X} mask_g(i)) |gX>`，
其中 mask 为规范补偿的站点集合。对所有跃迁和相互作用边逐一验证，
再按真实动量小群构造投影；签名在 Fock 空间中包含费米重排符号。
全局负号在偶数 Nf 恒为 +1，因而可用普通单值小群表示；
奇数 Nf 需要双群，当前拒绝该模式而不错误投影。普通模式仍支持奇数 Nf。

t1/t=-0.5, t2/t=+0.5 的 72/144/288 几何：普通点群分别 D3/Cs/D3，
规范补偿的群分别 D6/D2/D6。下面是时间反演非等价的 (Q, 小群投影标签)
数，不是全部空间群的不可约表示维数之和。二维表示的两个分量不重复优化。

| Ns | Nf (n=11/36) | 普通 | 规范补偿 | 新默认种子总数（8 preset） |
|---:|---:|---:|---:|---:|
|72|22|18|27|35|
|144|44|21|28|36|
|288|88|45|57|65|

规范补偿的标签为 sg_A1, sg_A2, sg_B1, sg_B2, sg_E1, sg_E2 或 sg_m*
（依 Q 的小群而定）；没有新增规范操作的 Q 可保留 lg_* 标签。
普通与规范扇区同一 Q 的标签不可直接当成同一物理投影。
对于其他 t1,t2，脚本按实际群枚举，而不是强加 D6/D2。
使用 RANDOM_SEEDS=-1 和 PLAN_ONLY=1 查看实际任务数。

## 新的 Slater 扫描（不含配对）
```bash
mkdir -p logs
L1=2 L2=1 NF=44 GAUGE_SECTORS=1 IRREP_START_TRIALS=64 PLAN_ONLY=1 \
  bash ed_benchmark/vmc_zeroT/slurm_slater_symmetry_cpu.sh
L1=2 L2=1 NF=44 GAUGE_SECTORS=1 IRREP_START_TRIALS=64 \
  OUT_ROOT=results/slater_signed144 V_VALUES="3.9 3.6" \
  sbatch --array=0-35 ed_benchmark/vmc_zeroT/slurm_slater_symmetry_cpu.sh
```
可另设 RAW_CHART=bloch72 采用兼容的 72-site Bloch chart + full release；
默认 full-space。IRREP_START_TRIALS 搜索精确总动量的 determinant
初值的目标小群权重，达到阈值后停；这不是保证所有初始波函数都为纯 irrep，
权重小的候选也保留并显式优化。72/144/288 的随机 roster 各覆盖全部非等价
标签，而两个候选的优化预算仍不代表穷举。旧 raw 导入不赋予虚假的新种子标签。

## PF 新运行
```bash
L1=2 L2=1 NF=44 GAUGE_SECTORS=1 BASIS=off INTERMEDIATE_BASIS=off \
  ORDER_COMPETITION_ONLY=1 IRREP_START_TRIALS=64 PLAN_ONLY=1 \
  bash ed_benchmark/vmc_zeroT/slurm_periodic72_sector_aware_cpu.sh
L1=2 L2=1 NF=44 GAUGE_SECTORS=1 BASIS=off INTERMEDIATE_BASIS=off \
  ORDER_COMPETITION_ONLY=1 IRREP_START_TRIALS=64 \
  OUT_ROOT=results/pf_signed144 V_VALUES="3.9 3.6" \
  sbatch --array=0-35 ed_benchmark/vmc_zeroT/slurm_periodic72_sector_aware_cpu.sh
```
这里 BASIS=off 是禁用仅针对普通空间操作的参数基限制，不是关闭投影。
PF 的配对变分自由度仍在；signed 模式目前精确测量 LC/CO/CDW 竞争关联，
尚不支持全部跨三角形 bond / pair 关联图的签名变换，因此显式禁用。
普通模式仍可算原完整配对与 bond maps。Slater 没有配对参数及配对测量。

## 已完成 raw / 单一竞争态的继续计算
可用 `run_fullpf_sector_search.py --raw-root ROOT --write-plan plan.json --gauge-sectors`
为已有 PF raw 重新构造 signed 筛选计划，结果写在独立 gauge_sector_search 目录；
如果通过 Slurm 运行，使用 GAUGE_SECTORS=1、BASIS=off、ORDER_COMPETITION_ONLY=1
及新的 plan，查看其 --help / slurm_fullpf_sector_search_cpu.sh。
已有任意 Slater 或 PF checkpoint 可继续一个具体 signed irrep（保留兼容 chart，
或 RELEASE_CHART=1 解除 chart），例如：

```bash
SOURCE_RUN=results/old_run/state OUT_ROOT=results/signed_B1 \
 MOMENTUM=0,1/2 POINT=sg_B1 STEPS=60 TR=0 \
 sbatch ed_benchmark/vmc_zeroT/slurm_gauge_vmc_sector_cpu.sh
```

独立能量确认沿用 remeasure_vmc_competitors.py；orders 子命令用
--competition-only。quantum_numbers 检查实际 Fock 签名而不是仅打印标签，
自共轭 TR 在选定实/虚投影优化，非自共轭保留复态。

## 验证与现有数据的意义
`test_fullpf_gauge_symmetry.py` 检验 18/24-site 两粒子全 Fock 空间的
哈密顿量对易、投影完备、正交与普通/规范投影兼容；
`test_gauge_vmc_kernels.py` 对照逐 Fock 配置的 Slater/PF 振幅、
局域能量、导数、含节点的关联、TR 和采样；普通投影回归测试同时通过。
`audit_vmc_gauge_sectors.py` 用同一 raw 样本池筛选两种群。
144-site/44 粒子 V=4 的 LC raw 普通 Q=(0,1/2), lg_A1 权重约 0.935，
进一步分为 signed sg_B1 约 0.482 与 sg_A1 约 0.453。
因此仅普通点群恢复可遗漏细分量子数；先前的普通扇区能量仍为有效
变分上界，但不能据此断言哪一个 signed 扇区为最低。
不同 trial、有限 MC 样本、有限优化步数仍需要独立精确能量复核。
