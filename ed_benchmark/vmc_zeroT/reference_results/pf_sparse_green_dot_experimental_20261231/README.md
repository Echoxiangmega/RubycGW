# 长行 sparse local Green contraction 的 BLAS dot：整步没有收益

局域 hopping minor 中用到 H_ij = F_ij + Σ_a G_ia P_ja，只对图上稀疏支持计算。
测试把长度 Nf≥64 的逐项双线性积改成同一无共轭的 `np.dot(g[i],p[j])`；短行保留原实现。
在单线程 isolated/small microbench（1000 次相同支持）288-site/88粒子、1728支持对，
两次原循环 .272/.244 s、BLAS .169/.204 s；另一次原循环 .170/.171 s、BLAS
.141/.142 s。144-site/44粒子、864对，BLAS更慢。另测四/八个独立累加器，结果不稳定，
均没有在生产路径启用。浮点关联顺序有差异，数学仍是无共轭双线性积。

更重要的实际组：与 `../pf_single_hop_specialization_20261231/baseline_replay.json`
同一固定实际128 samples，3 CPU，K/A2，包括完整 288 图像。3 次中位：

| 288-site phase | E/grad original→dot(s) | candidate original→dot(s) |
|---|---:|---:|
|raw|.0946→.1472|.0723→.0872|
|quotient72|3.096→3.394|2.685→2.717|
|full release288|13.121→14.476|11.086→11.752|

真实 local E 与原程序最大缩放差<3.82e-16，候选图像局域能量<3.03e-15，导数/图像
振幅日志逐元素相同，独立 dense ratio 测试也通过。但每图像大量小 BLAS 调用及线程竞争
可能抵消 isolated dot 优势；不能从小内核的单线程测试直接推断整体加速。
不改生产代码，仅留复现实验。micro scripts 源及真实 JSON/patch 在本目录，
full benchmark 重跑方法参见 sibling 的 single-hop 实验（在另一 checkout 应用 dot.patch）。
