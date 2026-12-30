# 直接按投影权重积累导数：精度好，性能不稳定

现有实现对每张图像先完整计算 F 导数至 scratch row，然后乘以投影振幅并累加。
原型让每个 sparse backflow 外积的系数预乘图像权重，直接写最终投影导数行，减少
每张图像的 pairing scratch row 清零和额外整行的乘加。数学公式相同，浮点求和次序不同。
保护条件：完整图像求和、无 probes、≥8 images、无单独 orbit scatter、非零 backflow、
|den|≥1e-3 Σ|a_g|；否则走原路径。raw、不满足保护的实/复投影及测量不改变。

同一实际 MC 池，LC opposite，V=4，n=11/36，t1=-.5,t2=.5，
128 draws，32 chains，micro55，3 CPU；72/288 K/A2，144=(0,1/2)/A1+TR。
同一进程两分支交替顺序、各3次中位 wall：

| sites | 物理路径 | images | 旧→原型(s) |
|---|---|---:|---:|
|72|quotient|72|.421→.405|
|72|release|72|.410→.434|
|144|quotient|24|.260→.232|
|144|release|48|.503→.452|
|288|quotient|72|3.317→3.196|
|288|release|288|14.340→12.753|

E/J 完全一致，6组 z 最大逐元素缩放差3.35e-14（absolute max2.97e-13），
实际 SR force 相对差 <7.34e-16。已有 raw/共享 Jastrow/realTR 对照测试通过。
但同一池原始未改核的另一次独立 baseline 288 release 13.121s；由于云机负载/编译分支
影响，不应将该表14.34→12.75全部当作稳定生产加速。

## 独立较成熟状态

另取用户研究的 144-site/Nf44、V=4 的 Bloch72 Slater raw，训练40步后，保持
F=q_even q_odd^T-q_odd q_even^T、Jastrow/backflow 完全不变提升到 PF。
完整物理投影48 images，512 draws（32 chains，micro124，balanced .4），
固定实际池和参数。只读源，未改其 checkpoint，未将这种初态当作已优化 PF VAP。

| seed | Q | unique | 原 raw source E/N | 投影池 E/N | 旧→原型(s) |
|---|---|---:|---:|---:|---:|
|LC opp|(0,1/2)|315|-.35023142|-.35061106|2.061→1.917|
|CO even|Γ|459|-.34712917|-.34731864|2.768→2.826|

两组 TR real 的 guard fraction=1，z 最大逐元素差<5.21e-15，force <4.36e-16；
LC 稍有优势、CO 没有。不是可稳定宣称的生产路径普遍提速；默认不改变代码。
成熟源仅在重测期间存在，reference JSON 保留源参数 SHA 及池 SHA，
不保存整个用户 checkpoint。较小的初态 benchmark 仍可按固定随机流重跑。

原型 patch、实际 JSON、脚本均保存本目录；在独立 checkout 应用 patch 后运行
`pf_grad_profile.py --pool-dir ... --output ...`（pool 由
`../pf_single_hop_specialization_20261231/pf_single_hop_profile.py` 生成），
成熟源脚本需实际对应 checkpoint 路径。注意这些实验脚本不是生产入口，
显式 direct_weight=True/False 仅用于对照。
