# 单跳 rank≤3 Pfaffian minor 特化：没有持续加速

一次替换 x_i→k 时 R 的修正 R'=R+U V^T，rank≤3。
U_0 是被替换粒子槽的单位向量，V_0 为轨道行差；另两个 V 向量如果存在，
分别仅是源和目标格点的单位向量。原实现对所有 rank/支持长度用通用小矩阵收缩。
原型显式采用单位 V_1、V_2，避免不必要循环；rank3 保留原有安全的多项式/带主元回退，
双跳仍走现有通用路径。数学相同，未减少样本或对称性。

独立稠密 U,V block（600组 rank1/2/3 随机例，包括 V0 重叠支持）最大缩放误差
3.58e-15；现有 dense hop/commit/local energy 72/144/288 测试最大4.41e-13。
所有9组真实采样池上的 local E、uncentered projected z/J、候选图像 log 和 raw image
energy 都恰好逐元素相等。

实际相同池，V=4，n=11/36，t1=-t2=-.5，128 samples，32 chains，micro55，
3 CPU，带非零 bond backflow/Jastrow；72/144/288 使用各自真实物理扇区
（72/288 K/A2，144=(0,1/2)/A1+TR），release 扰动用生产函数。
JIT warmup 后3次中位秒数；首次 baseline 与另一 SR benchmark 并行，故只列出原型后
重新顺序运行的 baseline。候选为 image_energy_logs 的完整图像能量：

| sites | phase | E/grad baseline→prototype (s) | candidate baseline→prototype (s) |
|---|---|---:|---:|
|72|raw|.0121→.0133|.0095→.0107|
|72|quotient|.4383→.4154|.3580→.3872|
|72|release|.4456→.4358|.3693→.3899|
|144|raw|.0334→.0282|.0168→.0184|
|144|quotient|.2498→.2824|.1886→.1879|
|144|release|.5845→.5398|.4143→.4100|
|288|raw|.0946→.0957|.0723→.0677|
|288|quotient|3.0964→3.2162|2.6849→2.6034|
|288|release|13.1212→13.2072|11.0856→11.3424|

结果混合，288 实际完整投影没有收益。**不合并生产代码**，仅记录原型 patch、
回归及真实 JSON。源代码的 benchmark 会生成样本池到 --pool-dir；第二 checkout
使用同一池和 --reference 指向 baseline，逐元素检查数值，输入 SHA 一致。需使用
2aab0b6 附近基准代码（或对应相同 PF 核实现），原型在独立 checkout 执行
`git apply <path-to-single_hop.patch>` 后：
```bash
export PYTHONPATH="$PWD/ed_benchmark/vmc_zeroT:$PYTHONPATH"
python path/to/pf_single_hop_profile.py --output /tmp/base --pool-dir /tmp/hop_pools
# after applying patch in another checkout with same dependency setup:
python path/to/pf_single_hop_profile.py --output /tmp/opt --pool-dir /tmp/hop_pools --reference /tmp/base
python path/to/test_fullpf_single_hop_minor.py
```
