# 从无约束 Pfaffian 末态做对称性恢复和再优化

在本目录运行。沿用 spinless Ruby t–V 模型、真实有限环面和原来的全空间 F、Jastrow 与 bond backflow。参数不做超胞绑定。输入为包含 `config.json` 和 `final_params.npz` 的单次训练目录，通常以 `/sr` 结尾。保留原目录，输出到新目录。依赖和原有 fused 路径一致，需 Numba、NumPy、SciPy，建议安装 threadpoolctl。

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
# RAW=/path/to/.../sr
python screen_fullpf_sectors.py "$RAW" --point --threads 3 --output weights.csv
python run_fullpf_vap.py "$RAW" --output pav_G --momentum gamma --steps 0 --threads 3
python run_fullpf_vap.py "$RAW" --output vap_GE --momentum gamma --point E \
  --steps 24 --samples 512 --eval-samples 4096 --threads 3 --chains 16
```

- 先看 `weights.csv`。每个 `point=none` 行给出该多体总动量的总权重，全体动量之和为 1。加 `--point` 后，兼容的 q 下再分解为 A1、A2、E，三者之和等于同一 q 总权重。对每个原始样本在其完整轨道上作条件平均，独立链间估计误差。权重只说明从该起点能投出多少，不能替代能量比较。种子的配对动量和多体总动量是不同量。
- `--steps 0` 仅投影后测量（PAV）。正步数用投影波函数的模平方、局域能量、对数导数和 SR 度量重新优化（VAP）。默认用独立链测前后能量。可用 `--skip-before` 跳过前测，`--initial` 改读原始初值。
- `--momentum gamma|K|Kp|M|q1,q2|off` 使用原胞倒格矢分数坐标，K 为 (1/3,1/3)，Kp 为 (2/3,2/3)。off 跳过平移投影。平移本征值为 exp(−2πi q·R)。`--point none|c3|c3+|c3-|A1|A2|E` 中 C3 本征值依次为 1、exp(+2πi/3)、exp(−2πi/3)。A1、A2 为 C3v 的镜面偶、奇一维表示，E 是整个二维表示的中心投影。E 不指定双重态内部方向。仅支持经模型和边界验证的普通置换。
- `--tr --phase 0.3` 在实表示和自反动量下取 Re[exp(i phase) Φ]，相位以弧度计。在零磁场、实跃迁的 spinless 占据基底上实现。单独的 K、Kp 或复 C3 表示不能同时施加此约束。A1/A2 的 `tr_phase` 使初始实部权重最大。掺杂后未强加赝自旋 SU(2)。
- 可以把上一步 PAV/VAP 输出目录作为下一步输入。读取其中的全空间基底参数，按**新命令完整指定**目标。例子中从 Γ 续到 Γ–E 时应同时给出 `--momentum gamma --point E`。投影在每次求值时施加，保存的 θ 需要配合 `config.json` 中的 projection 使用。
- 重复同一 VAP 命令并加 `--resume`、增大 `--steps` 即可续算到指定总步数。每步原子性保存 θ、链、随机数状态和轨迹。改变目标或学习率时用新目录热启动。
- `before.json` 和 `summary.json` 提供独立能量、每格点链间误差、能量 ESS 估计和 split R-hat。`trace.csv` 中的训练能量和重加权 ESS 仅用于监测更新。应检查热化、多个随机种子、验证能量和统计误差。原始波函数的序参量不沿用到投影结果。

## 采样和优化

对每个占据组态 x，令 a_g = c_g ψ(g⁻¹x)，Φ = Σ a_g，M = Σ |a_g|²。反向置换后保留粒子槽位次序，Pfaffian 自动带入费米符号。TR 取带相位的和的实部。

按 |a_g|²/M 抽取一个像，在该像用原始可逆 Metropolis 核做固定次数的跳跃（`--micro`，默认 Nf）。映回后以 min(1, [|Φ(y)|²/M(y)]/[|Φ(x)|²/M(x)]) 接受。因为 M(x)Q(x,y) 是各像详细平衡通量之和，该校正保证投影分布。每次完整校正算一个外层步。`--burn`、`--thin` 和验证的相应参数均按外层步计。用 `benchmark_fullpf_vap.py "$RAW" --output compare.csv` 对照每次单跳重算完整投影的实现。

采样时缓存完整复振幅，重复组态只求一次能量和导数，保留原时间序列统计。对每个像累加 c_g Hψ 和 c_g ∂ψ，最后除以 Φ。遇到单像节点，直接算未归一化跃迁振幅和 Pfaffian 余子式。分块累加后只保留一份投影导数矩阵。TR 在求导后取实部。默认 `--control overlap` 限制 SR 波函数距离、参数步长和重加权 ESS。`--control energy` 额外要求相关采样能量下降。两者都不能保证独立验证能量单调下降。
