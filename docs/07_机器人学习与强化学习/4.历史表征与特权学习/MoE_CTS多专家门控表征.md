# MoE-CTS：多专家门控历史表征

!!! abstract "本章定位"
    - **论文与源码基线**：*Toward Reliable Sim-to-Real Predictability for MoE-based Robust Quadrupedal Locomotion*, arXiv:2602.00678v4；源码核对 `wertyuilife2/go2_rl_robotlab` 提交 `c85e51c70df0f25e9f865654be978a2c2d53cccd`。
    - **核心突破**：在不改动 PPO、不拆分四条腿动作控制的前提下，仅将 CTS 的单 MLP 学生编码器升级为“共享主干 + 多专家输出头 + 独立门控软融合”，同时用严格标定尺度的批次均衡损失化解赢者通吃坍缩。
    - **前置依赖**：[CTS 并发师生强化学习](CTS并发师生强化学习.md)。
    - **代码验证**：`code/rl/test_rl_algorithms.py`（`test_moe_soft_fusion_and_load_balance_identity`）。

| 符号 | 含义 |
|---|---|
| $H_t$ / $K$ / $D$ | 本体历史窗口（默认 10 步 × 45 维 = 450 维）/ 专家数（默认 8）/ 潜变量维数（默认 32） |
| $e_k\in\mathbb R^D$ | 第 $k$ 个专家输出头产出的候选特征 |
| $u\in\mathbb R^K$ / $\omega\in\Delta^{K-1}$ | 门控 logits 打分 / Softmax 软权重（$\omega_k\ge 0,\ \sum_k\omega_k=1$） |
| $\bar\omega_k$ / $\beta$ | Mini-Batch 均值门控权重 $\frac{1}{B}\sum_{j=1}^B \omega_k^{(j)}$ / 均衡损失系数 |

## 1. 只替换学生编码器：共享主干加多专家软融合

当四足机器人需要在平地高速奔跑、陡坡攀爬、楼梯踩空与冰面打滑之间频繁切换时，CTS 原有的单个学生 MLP 编码器会撞上表征容量天花板——同一组权重既要拟合高频稳态步态，又要记忆极端救车动力学，往往顾此失彼。

MoE-CTS 的架构升级非常克制：==既不修改 PPO 优化器，也不让 8 个专家各管一条腿的关节力矩，而是仅把学生历史编码器升级为多专家软融合特征提取器==。特别提醒（按 `moe.py` 源码核对）：实际网络并非 $K$ 套完全独立的重型 MLP，而是**一套共享底层特征提取主干 + $K$ 个输出头 + 一个独立门控网络 $G(H_t)$**。其单步前向分为三步：

$$
\begin{aligned}
u &= G(H_t), \\
\omega_k &= \frac{\exp(u_k)}{\sum_{i=1}^K \exp(u_i)}, \\
\tilde z &= \sum_{k=1}^K \omega_k e_k, \\
z_S &= \frac{\tilde z}{\lVert\tilde z\rVert_2 + \varepsilon}
\end{aligned}
\tag{1}
$$

整个软融合与共享主干结构如图 1 所示：

![MoE-CTS 软融合架构](../../assets/figures/moe_cts_soft_fusion.svg)

*图 1　MoE-CTS 软融合架构（仅示意画出专家头 1、2、3、8）：专家输出在特征空间加权并 L2 归一化对齐教师潜空间，共享 Actor 依然统一输出整机 12 维动作。*

选择全量软融合而非硬 `argmax` Top-1 路由，是为了利用 Softmax 的连续可微性直接训练门控（代价是所有专家头每步都前向一次，省不下算力，换取更强的表征分化能力）。

## 2. 赢者通吃机理：为什么多专家必然坍缩 {: .derivation-heading }

直接拿同状态蒸馏损失 $L_{\mathrm{latent}}$ 训练式 (1)，8 个专家头往往在数百步内退化到只剩 1 个专家在工作。这不是偶发初始化运气，而是 Softmax 路由梯度正反馈的必然结果。

忽略微小防除零项 $\varepsilon$，记上游损失对 $z_S$ 的梯度为 $g_z=\partial L_{\mathrm{latent}}/\partial z_S$。L2 归一化层将梯度投影到与 $z_S$ 正交的切空间并按向量长度缩放：$g_{\tilde z} = \frac{1}{\lVert\tilde z\rVert_2}(I - z_S z_S^{\mathrm T}) g_z$。据此分别求对专家输出 $e_k$ 与门控打分 $u_j$ 的偏导（利用 Softmax 雅可比 $\partial\omega_k/\partial u_j = \omega_k(\delta_{kj}-\omega_j)$）：

$$
\begin{aligned}
\frac{\partial L_{\mathrm{latent}}}{\partial e_k} &= \omega_k\, g_{\tilde z}, \\
\frac{\partial L_{\mathrm{latent}}}{\partial u_j} &= \omega_j (s_j - \bar s), \\
s_j &:= g_{\tilde z}^{\mathrm T} e_j, \\
\bar s &:= \sum_{k=1}^K \omega_k s_k
\end{aligned}
\tag{2}
$$

式 (2) 揭示了致命的正反馈环路：训练极早期只要某个专家 $m$ 因随机初始化略微更贴合教师（$-s_m > -\bar s$），梯度下降就会推高 $u_m$ 从而增大 $\omega_m$；而专家自身的更新幅值 $\lVert\Delta e_m\rVert \propto \omega_m$ 同步放大，冷门专家仅分得 $\omega_k \to 0$ 的微弱梯度几乎陷入冻结（图 2）。强者越训越准、弱者停在原地，最终锁死为 $\omega_m\to 1$ 的独裁态。

![赢者通吃梯度份额](../../assets/figures/moe_cts_collapse_feedback.svg)

*图 2　权重 $[0.60, 0.30, 0.08, 0.02, \dots]$ 下各专家分得的反向梯度份额：权重 0.02 的冷门专家学习速率比领跑者慢 30 倍。*

## 3. 负载均衡与两类公式的 $K^2$ 尺度陷阱 {: .derivation-heading }

### 3.1 均衡的是批次均值，不是单样本路由

为打破正反馈，源码启用基于 Mini-Batch 均值权重 $\bar\omega_k = \frac{1}{B}\sum_{j=1}^B \omega_k^{(j)}$ 的均匀偏差 MSE（下称**甲式**）：

$$
L_A = \frac{1}{K}\sum_{k=1}^K \left(\bar\omega_k - \frac{1}{K}\right)^2
\tag{3}
$$

==式 (3) 绝不要求每个样本平分权重==：平地样本可以专一激活专家 1、爬坡样本专一激活专家 2，只要整个批次统计下来 8 个专家被均衡使用，$L_A$ 照样趋零。由于 $L_A$ 仅依赖门控权重，它只直接更新门控网络 $G(H_t)$ 而不直接训练专家头表征。

### 3.2 严谨证明：$L_B = K^2 L_A + 1$ 与切空间 $64\times$ 梯度差

论文与注释中常见另一类写法 $L_B = K\sum_{k=1}^K \bar\omega_k^2$（**乙式**，核对仓库仅存于注释未启用）。利用概率单纯形约束 $\sum_{k=1}^K \bar\omega_k = 1$ 展开甲式：

$$
\begin{aligned}
L_A &= \frac{1}{K}\sum_{k=1}^K \bar\omega_k^2 - \frac{2}{K^2}\underbrace{\sum_{k=1}^K \bar\omega_k}_{=1} + \frac{1}{K^2} \\
&= \frac{1}{K}\sum_{k=1}^K \bar\omega_k^2 - \frac{1}{K^2}
\implies \boxed{L_B = K^2 L_A + 1}
\end{aligned}
\tag{4}
$$

但对原始梯度必须分两层写清：
$$
\begin{aligned}
\frac{\partial L_A}{\partial\bar\omega_k} &= \frac{2}{K}\left(\bar\omega_k - \frac{1}{K}\right), \\
\frac{\partial L_B}{\partial\bar\omega_k} &= 2K\bar\omega_k = K^2 \frac{\partial L_A}{\partial\bar\omega_k} + 2
\end{aligned}
$$
乙式原始梯度比甲式的 $K^2$ 倍多出一个沿单纯形法向的常数向量 $(2,\dots,2)$；然而权重只能在 $\sum_k \delta_k=0$ 的切空间内移动，经 Softmax 雅可比 $\sum_k \omega_k(\delta_{kj}-\omega_j)$ 反传后该常数向量精确消去！因此：**在经 Softmax 对打分 $u$ 求导的有效梯度意义下，乙式精确等于甲式的 $K^2$ 倍**（$K=8$ 时高达 $64\times$）。

!!! example "数值验算｜8 专家偏置分布（K = 8，主专家权重 0.50）"
    - **损失数值**：$L_A = \frac{1}{8}[(0.375)^2 + 7(-0.053571)^2] = 0.020089$；$L_B = 8[0.5^2 + 7(0.071429)^2] = 2.285714$。校验恒等式 (4)：$64\times 0.020089 + 1 = 2.285714$ 精确吻合。
    - **梯度对比**：$\partial L_A/\partial\bar\omega_1 = 0.09375$，$\partial L_B/\partial\bar\omega_1 = 8.0$（恰为 $64\times 0.09375 + 2$）；各自减去均值投影到切空间后，分量比值严格为 $64$。极端均匀时 $L_A=0,\ L_B=1$；单专家坍缩时 $L_A=0.109375,\ L_B=8$（两类公式取值对照见图 3）。

![两类均衡公式取值对照](../../assets/figures/moe_cts_lb_scale.svg)

*图 3　甲式 $L_A$ 与乙式 $L_B$ 在完美均匀、偏置与坍缩三状态下的数值对照（条长按平方根缩放以便同图展示）。*

!!! warning "调参红线：替换均衡公式必须同步将 β 缩放 K² 倍"
    若将源码甲式（配套 $\beta=0.01$）替换为乙式却忘记将 $\beta$ 除以 $64$（应改约 $1.56\times 10^{-4}$），门控承受的均匀推力瞬间暴增 64 倍，所有工况被抹平为均摊 $1/8$，路由判别力完全丧失。

## 4. 更新次序、默认配置与双熵健康诊断

学生辅助更新采用总损失 $L_{\mathrm{student}} = L_{\mathrm{latent}} + \beta L_{\mathrm{LB}}$，在每轮 PPO Epoch 更新完成之后，利用学生子集同状态数据由学生优化器步进（图 4）。

![学生更新次序](../../assets/figures/moe_cts_update_order.svg)

*图 4　MoE-CTS 学生阶段梯度流与两步串行顺序：蒸馏更新主干、专家头与门控，而 $L_{\mathrm{LB}}$ 仅直接更新门控。*

下表归档提交 `c85e51c...` 的静态默认配置：

| 配置项 | 静态核对值 | 工程读码提示 |
|---|---|---|
| 本体观测 / 历史长 / 学生输入 | 45 维 / 10 步 / 450 维 | 对齐历史滚动方向与复位填充 |
| 潜变量 / Actor 输入 / 动作输出 | 32 维 / 77 维 / 12 维 | $32+45=77$ 维输入，12 维残差位置目标 |
| 专家数 $K$ / 物理与策略频率 | 8 / 200 Hz 与 50 Hz | `decimation = 4`；共享主干 + 8 输出头 |
| `teacher_env_ratio` / 并行环境 / Rollout | 0.75 / 16384 / 24 步 | 双优化器：先 PPO（5 Epoch / 4 Mini-batch），再学生辅助 |
| 均衡系数 $\beta$ | 0.01（配套甲式 $L_A$） | 改用乙式时须缩小至 $0.01/64\approx 1.56\times 10^{-4}$ |

仅仅看到 $L_A \approx 0$ 无法区分“各司其职”还是“8 个专家学成了一模一样的复制向量（伪分工）”。必须并行监控**单样本路由熵 $H_{\mathrm{sample}}$**、**批平均路由熵 $H_{\mathrm{batch}}$** 与**专家头两两平均余弦相似度**。由熵的凹性与 Jensen 不等式，硬约束 $H_{\mathrm{batch}} \ge H_{\mathrm{sample}}$ 恒成立（$K=8$ 时上限 $\ln 8 \approx 2.08$，诊断平面见图 5）。

![双熵诊断平面](../../assets/figures/moe_cts_entropy_quadrant.svg)

*图 5　双熵健康诊断平面：对角线下方物理不可达；健康区位于左上方（批平均高熵、单样本中低专一熵，如算例点 $(1.45, 2.08)$）。*

| 诊断指标组合（$K=8$） | 路由状态判定 | 排查与调节动作 |
|---|---|---|
| $H_{\mathrm{batch}}\in[1.8, 2.08],\ H_{\mathrm{sample}}\in[0.8, 1.5]$ | **健康分工** | 按工况专一路由且整批充分利用 8 个专家 |
| $H_{\mathrm{batch}} < 0.8$ | **专家坍缩** | 增大 $\beta$、核查初始化或门控学习率 |
| $H_{\mathrm{batch}}\approx 2.08,\ H_{\mathrm{sample}}\approx 2.08$ | **过度均摊** | 减小 $\beta$，严查是否误用乙式导致 64 倍放大 |
| 专家两两余弦相似度 $> 0.9$ | **伪分工** | 权重虽均衡但专家特征近复制，需做正交化消融 |

## 5. 自测题

1. MoE-CTS 的 8 个专家输出的是关节动作指令还是潜变量特征？为什么不让 4 个专家分别接管 4 条腿的控制？
2. 均衡损失 $L_A$ 是否要求单个样本对 8 个专家保持均匀权重？为什么 $H_{\mathrm{batch}} \ge H_{\mathrm{sample}}$ 必然成立？
3. 若将代码中的甲式 $L_A$ 替换为乙式 $L_B=K\sum\bar\omega_k^2$（$K=8$）却仍保留 $\beta=0.01$，训练日志的路由熵会出现什么变化？
4. 为什么偏置分布算例中 $\partial L_B/\partial\bar\omega_1=8.0$ 而不等于 $64\times 0.09375=6.0$，但最终对门控打分的有效梯度却严格差 64 倍？

??? example "参考解析"
    1. 输出的是历史特征表征 $e_k\in\mathbb R^D$，软融合并 L2 归一化得 $z_S$ 后送入唯一共享 Actor。四条腿存在强烈的质心动力学与步态相位耦合，按腿拆分会撕裂整机协同。
    2. 不要求。健康状态是单样本专一（$H_{\mathrm{sample}}$ 中低）而整批均衡（$H_{\mathrm{batch}}$ 高）。由 Shannon 熵的严格凹性与 Jensen 不等式，均值分布的熵恒大于等于各样本熵的均值。
    3. 有效均匀推力被意外放大 $64$ 倍，单样本路由熵 $H_{\mathrm{sample}}$ 会被迅速推向极限 $\ln 8\approx 2.08$，丧失按地形区分路由的能力；等效系数应设为 $0.01/64\approx 1.56\times 10^{-4}$。
    4. 因为 $L_B=64L_A+1$ 依赖单纯形约束 $\sum_k \bar\omega_k=1$，无约束偏导相差常数向量 $(2,\dots,2)$；而该常数向量沿单纯形法向，在经过 Softmax 雅可比反传时被精确消去，故切空间有效梯度严格相差 $64$ 倍。

## 6. 参考资料

- *Toward Reliable Sim-to-Real Predictability for MoE-based Robust Quadrupedal Locomotion*, arXiv:2602.00678v4.
- Shazeer, N., et al. *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*, ICLR 2017.
- Fedus, W., Zoph, B., & Shazeer, N. *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*, JMLR 2022.
- Go2 源码核对：`wertyuilife2/go2_rl_robotlab`（commit `c85e51c70df0f25e9f865654be978a2c2d53cccd`）。
