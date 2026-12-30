# 等价轨道去重：实测负结果（2026-12-31）

以相同全图像投影的真实 Markov 链采样测试是否能进一步合并由平移或点群联系起来的
占据配置，而不仅是 `ProjectedPool` 已经实现的完全相同配置去重。固定 V/t=4、
t1/t=-.5、t2/t=.5、n=11/36、8192 samples、32 chains、micro124、burn6、thin1、
global move probability .05，3 CPU。LC/CO 初态带有非零 backflow 和 Jastrow，
release 用生产代码的正交补空间扰动 `release_perturbation(...,.005,123)`。
不是已充分优化的生产 checkpoint，不能保证所有分布都没有额外重复。

| Ns | 初态 | phase | images | 完全相同配置去重后 | 轨道等价去重后 |
|---|---|---|---:|---:|---:|
|72|LC opposite|raw|1|8192|8192|
|72|LC opposite|quotient|72|8011|8011|
|72|LC opposite|release|72|8011|8011|
|144|LC opposite|raw|1|8192|8192|
|144|LC opposite|quotient|24|4700|4700|
|144|LC opposite|release|48|4650|4650|
|288|LC opposite|raw|1|8192|8192|
|288|LC opposite|quotient|72|4154|4154|
|288|LC opposite|release|288|4158|4158|
|72|CO even|quotient|72|3559|3559|
|72|CO even|release|72|3559|3559|
|144|CO even|quotient|24|7191|7191|
|144|CO even|release|48|7152|7152|

LC 扇区 72/288 为 K/lg_A2（复），144 为 (0,1/2)/lg_A1+TR（实）；CO 为 Γ/lg_A1+TR。
原始 raw 无固定 Q，因此该行仅计算全部平移所能提供的 *几何* 重复的上界，
不假定 raw 具有这些对称性；实际严格相容的 72 周期子群当然也没有额外重复。

对于一维投影，ψ(gx)/ψ(x)=sgn(g,x)c_g/c_identity（单位模归一化），符号来自
把变换后的占据指标重排成升序的费米子置换。显式验证最大误差 1.75e-13，
包括奇置换、非零动量及 TR 实投影、quotient/full。局域能量及投影导数最大相对误差
分别 <8e-15 和 <3.4e-13（TR 时 Jastrow 导数取实部）。
反例：72-site Γ/lg_E1 二维中心投影，平移仍正确（E、导数相对误差 <8e-15），
但点群变换可改变局域能量（相对差0.183）、导数（0.854）及 log|ψ|（1.84）。
因此不能把二维 irrep 当作标量。

13 个实际采样池均没有额外轨道重复。bitset 规范化扫描耗时约0.01–0.19秒
（第一组可能含首次编译，0.42秒）；若实现完整轨道压缩，还需保持原始 Markov 顺序、
重复次数、独立探针噪声，以及真实链末端的图像振幅（不能直接复用规范代表的图像日志）。
未修改生产代码，因为没有观察到收益，避免正确性风险及额外复杂性。

## 候选能量控制（已有精确融合路径）

现有 `image_energy_logs` 同时计算所有图像振幅及局域能量，再精确压缩分子；
对照分别求振幅、reweight 和局域能量。3 次候选重测中位数（同一个真实小样本池；
72/144 初始128 samples、288初始64 samples，micro55）：

| Ns/phase | image count | unique | 分离 (s) | 现有融合 (s) |
|---|---:|---:|---:|---:|
|72 quotient|72|126|0.524|0.537|
|72 release|72|126|0.485|0.447|
|144 quotient|24|77|0.368|0.224|
|144 release|48|81|0.557|0.504|
|288 quotient|72|43|2.199|1.997|
|288 release|288|43|9.119|8.068|

各组 E_loc、reweight weights 与 ESS 在本机测试完全一致。已有融合在 144/288 保持优势，
72 的结果混合且收益不稳定，所以保留生产代码原有条件。融合后的 reduction、reweight
仅毫秒级，占绝大多数时间的是每图像 Pfaffian 局域能量，不值得通过减少精确图像来提速。

## 重跑

从仓库根目录（需 NumPy/SciPy/Numba/threadpoolctl）：
```bash
export PYTHONPATH="$PWD/ed_benchmark/vmc_zeroT:$PYTHONPATH"
P=ed_benchmark/vmc_zeroT/reference_results/fullpf_orbit_redundancy_20261231
python "$P/pf_orbit_probe.py" --sites 72 144 288 --seeds lc_opposite --samples 8192 --output /tmp/pf_orbit_lc.json
python "$P/pf_orbit_probe.py" --sites 72 144 --seeds ps_co_even --phases quotient release --samples 8192 --output /tmp/pf_orbit_co.json
python "$P/pf_orbit_sign.py"
python "$P/pf_orbit_negative.py"
python "$P/pf_candidate_profile.py"
```
完整实测 JSON 与源代码均保留于本目录。后3个脚本输出至对应 /tmp/*.json 文件。
