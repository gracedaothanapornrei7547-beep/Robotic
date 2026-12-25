# MoE-CTS：多专家门控历史表征

!!! abstract "本章定位"
    **学这一章到底干什么**：在 [CTS 并发师生强化学习](CTS并发师生强化学习.md) 中，单个 MLP 学生编码器要同时应付平地高速跑、陡坡爬升、楼梯踩空和冰面打滑等截然不同的物理工况，很容易出现表达容量不够、顾此失彼的问题。**MoE-CTS** 只把 CTS 里的这一个学生历史编码器升级为**多专家软融合结构**，让不同专家视角互补编码历史特征；而本章最核心的实战价值，是帮你彻底避开多专家训练里最隐蔽的两个坑——**赢者通吃导致专家坍缩**，以及**套错负载均衡公式引发 64 倍梯度爆炸**。
    **全章推进主线**：
    1. 先锁定 MoE 在 CTS 里的精确替换位置与三步软融合前向（打破“按腿分专家”误解）。
    2. 推导 Softmax 路由梯度，看清专家坍缩如何由赢者通吃正反馈引发。
    3. 推导批次均衡损失并严格证明两类公式之间 $L_B = K^2 L_A + 1$ 的 64 倍尺度差。
    4. 落地到学生双损失更新次序、Go2 默认静态配置表与路由熵健康监控指标。
    **前置知识**：[CTS 并发师生强化学习](CTS并发师生强化学习.md)

## 1. 为什么在 CTS 里只换学生编码器：三步软融合前向

把机器人放进混合复杂地形后，学生编码器 $E_S(H_t)$ 面临的输入分布跨度非常大：平地高速巡航时关节节律规则，而踩滑或撞台阶瞬间的角速度与关节误差剧烈跳变。单一 MLP 用同一套权重去拟合所有工况，往往会在高频切换中顾此失彼。

**MoE-CTS（*Toward Reliable Sim-to-Real Predictability for MoE-based Robust Quadrupedal Locomotion*, arXiv `2602.00678v4`；源码核对基线 `wertyuilife2/go2_rl_robotlab` 提交 `c85e51c70df0f25e9f865654be978a2c2d53cccd`）** 解决这个容量瓶颈的办法非常克制：**既没有替换 PPO，也没有让 8 个专家分别接管某一条腿的电机力矩，而是只把 CTS 的学生历史编码器升级成多专家特征融合器**。面对同一段本体历史 $H_t$，先由多个专家视角产出 $K$ 组候选理解特征 $e_k$，再按当前输入动态加权融合为唯一的潜变量 $z_S$，照常送进共享 Actor。

一次学生前向计算按三步串联推进：

1. **产生候选特征**：各专家输出头基于历史 $H_t$ 生成候选表征 $e_1, \ldots, e_K \in \mathbb{R}^D$。核对项目 `moe.py` 源码时要注意：**实际实现采用“共享特征提取主干 + $K$ 个输出头”配独立 Gate 网络**，概念推导上可简记为 $E_k(H_t)$，但读码与算参数量时不要误以为是 $K$ 套完全独立的重型 MLP。
2. **门控打分**：独立门控网络 $G(H_t)$ 输出 logits $u \in \mathbb{R}^K$，经 Softmax 归一化为非负权重 $\omega \in \Delta^{K-1}$。
3. **软加权与 L2 归一化**：按门控权重线性叠加全部专家输出，并做 L2 归一化对齐潜空间尺度：

$$
\begin{aligned}
\omega &= \operatorname{Softmax}\big(G(H_t)\big) \\
\tilde{z} &= \sum_{k=1}^{K} \omega_k e_k \\
z_S &= \operatorname{Norm}(\tilde{z}) = \frac{\tilde{z}}{\lVert \tilde{z} \rVert_2 + \varepsilon}
\end{aligned}
$$

举个直观例子：如果某个样本算出的前四个权重是 $0.60, 0.30, 0.08, 0.02$，意思是当前历史特征主要融合了前两个专家的动力学理解视角，**绝不代表前两条腿拿走了 90% 的电机力矩**。另外，这里采用每步全量计算的**软融合**而不是只激活单个专家的硬 `argmax` 路由，是因为 Softmax 连续可微，反向传播能直接训练门控网络。

![MoE-CTS 多专家门控软融合架构与并发蒸馏路径](../../assets/figures/rl07_moe_cts_gating_balance.svg)

对照上图可以看到，共享主干与 $K$ 个专家输出头和独立 Gate 门控并行处理同一段历史 $H_t$，在软加权并经 L2 归一化得到 $z_S$ 后，与并发教师潜变量 $z_T$ 一同对接共享 Actor 并经 $L_{\mathrm{latent}}$ 对齐。

## 2. 为什么多专家会触发赢者通吃：Softmax 路由梯度与坍缩动力学

搭好三步软融合后，如果直接拿 CTS 里的 $L_{\mathrm{latent}}$ 去训，跑几百轮往往会发现一个反直觉现象：**8 个专家里只剩 1 个权重接近 1.0，其余 7 个几乎永久归零**，付出 8 倍输出头算力却退化回单专家。本节通过推导两行反向传播梯度，揭示这种**专家坍缩（Expert Collapse）**背后的正反馈机制，从而自然引出下一节的负载均衡约束。

设融合前向量 $\tilde{z} = \sum_{k=1}^K \omega_k e_k$，上游蒸馏损失对 $\tilde{z}$ 的梯度记为 $g_{\tilde{z}} = \frac{\partial L_{\mathrm{latent}}}{\partial \tilde{z}}$。先对第 $k$ 个专家输出 $e_k$ 求偏导：

$$
\frac{\partial L_{\mathrm{latent}}}{\partial e_k} = \omega_k\, g_{\tilde{z}}
$$

可见每个专家拿到的梯度严格正比于当前权重 $\omega_k$。再对门控 logits $u_j$ 求偏导，利用 Softmax 雅可比矩阵 $\frac{\partial \omega_k}{\partial u_j} = \omega_k(\delta_{kj} - \omega_j)$，由链式法则立即得权重乘以相对当前均值下降优势的形式：

$$
\begin{aligned}
\frac{\partial L_{\mathrm{latent}}}{\partial u_j}
&= \sum_{k=1}^K \big(g_{\tilde{z}}^T e_k\big)\, \omega_k(\delta_{kj} - \omega_j) \\
&= \omega_j \left(g_{\tilde{z}}^T e_j - \sum_{k=1}^K \omega_k\, g_{\tilde{z}}^T e_k\right)
\end{aligned}
$$

令 $s_j = g_{\tilde{z}}^T e_j$（$-s_j$ 即第 $j$ 个专家对降低损失的贡献），上式和强化学习策略梯度里的基线中心化几乎一模一样。把这两行梯度连起来看，训练极早期只要因为随机初始化波动，某个专家 $m$ 碰巧比其他专家更贴合教师靶心（$-s_m > -\bar{s}$），就会立刻触发三步**赢者通吃正反馈**：

1. 门控更新 $\Delta u_m \propto -\frac{\partial L}{\partial u_m} > 0$，把 $\omega_m$ 抬高、把其余 $\omega_{k \ne m}$ 压低；
2. 专家更新幅值 $\lVert \Delta e_m \rVert \propto \omega_m$ 同步放大，而冷门专家 $\lVert \Delta e_k \rVert \propto \omega_k \to 0$ 几乎失去梯度、被冻结在原地；
3. 专家 $m$ 越训越准、优势越拉越大，最终锁死在 $\omega_m \to 1,\; \omega_{k \ne m} \to 0$。

专家坍缩未必会让机器人立刻摔倒，但它彻底丧失了多专家结构的额外表征容量。

## 3. 负载均衡本质与两类公式 64 倍尺度差证明

既然坍缩的病根是“权重高的专家拿走全部梯度”，那解法就是在学生损失里加一项**负载均衡损失 $L_{\mathrm{LB}}$**，强行把门控权重往均匀方向拉一把。但这里藏着两个工程重灾区：**第一，均衡到底该均衡“单个样本”还是“整个批次”？第二，为什么把论文里常见的均衡公式抄进代码、保留同样的 $\beta$，门控会瞬间丧失工况区分能力？**

### 3.1 均衡的是批次平均权重，不是单个样本

先对一个 Mini-Batch 内第 $k$ 个专家的门控权重取平均（满足 $\sum_{k=1}^K \bar{\omega}_k = 1$）：

$$
\begin{aligned}
\bar{\omega}_k &= \frac{1}{B}\sum_{j=1}^B \omega_k^{(j)} \\
L_A &= \frac{1}{K}\sum_{k=1}^K \left(\bar{\omega}_k - \frac{1}{K}\right)^2
\end{aligned}
$$

```mermaid
flowchart TD
    H["输入历史 H_t"] --> EXP["专家输出 e_1 ... e_K"]
    H --> G["门控 Gate 输出 logits"]
    G --> W["Softmax → omega_k"]
    EXP --> SUM["加权融合 sum(omega_k * e_k)"]
    W --> SUM
    SUM --> Z["L2 归一化 → z_S"]
    W --> AVG["按 Batch 求平均权重"]
    AVG --> LB["L_LB：约束批次使用均衡"]
    Z --> LAT["L_latent：对齐 sg(z_T)"]
```

读懂这个公式要牢记两条边界：第一，**$L_A$ 绝不要求每个单独样本把权重平分给 8 个专家**——平地样本可以专一偏向专家 1，爬坡样本可以专一偏向专家 2，只要整个批次统计下来 8 个专家都被充分用到，$L_A$ 照样趋近于零；第二，**$L_A \approx 0$ 也不等于形成了有效分工**——如果 8 个专家输出头学成彼此完全相同的复制向量，门控无差别均分也能让 $L_A = 0$，这就是“伪分工”，必须结合余弦相似度核查（见第 4 节）。

### 3.2 严格代数证明：为什么混用两类公式会差 64 倍梯度

不少论文和代码注释里把负载均衡写成另一种形式 $L_B = K \sum_{k=1}^K \bar{\omega}_k^2$（在核对仓库提交 `c85e51c...` 里，$L_B$ 仅出现在注释中未启用，实际跑的是 $L_A$）。很多人以为两者“只是写法不同、等价替换”，把 $L_A$ 展开一次就知道后果有多严重。利用 $\sum_{k=1}^K \bar{\omega}_k = 1$：

$$
\begin{aligned}
L_A &= \frac{1}{K}\sum_{k=1}^K \left(\bar{\omega}_k^2 - \frac{2}{K}\bar{\omega}_k + \frac{1}{K^2}\right) \\
&= \frac{1}{K}\sum_{k=1}^K \bar{\omega}_k^2 - \frac{2}{K^2}\underbrace{\sum_{k=1}^K \bar{\omega}_k}_{=\,1} + \frac{K}{K^3} \\
&= \frac{1}{K}\sum_{k=1}^K \bar{\omega}_k^2 - \frac{1}{K^2}
\end{aligned}
$$

两边同乘 $K^2$，立即得到严格恒等式（已由仓库单元测试校验至 $10^{-12}$ 精度；损失值相差 $K^2$ 倍缩放与常数 $1$，同一点梯度精确放大 $K^2$ 倍）：

$$
\begin{aligned}
L_B &= K^2 L_A + 1 \\
\frac{\partial L_B}{\partial \bar{\omega}_k} &= K^2 \frac{\partial L_A}{\partial \bar{\omega}_k}
\end{aligned}
$$

| 对比维度 | 源码启用式 $L_A = \frac{1}{K}\sum(\bar{\omega}_k - \frac{1}{K})^2$ | 论文常见式 $L_B = K\sum\bar{\omega}_k^2$ |
|---|---|---|
| 完美均匀基线（$\bar{\omega}_k = 1/K$） | $0.0$ | $1.0$ |
| $K=8$ 彻底坍缩值（$\bar{\omega} = [1, 0, \ldots]$） | $0.109375$ | $8.0$ |
| 同一点梯度尺度倍率 | $1\times$ | $K^2 = 64\times$ |

![MoE-CTS 负载均衡 64 倍尺度恒等式与路由熵健康象限](../../assets/figures/rl07_moe_lb_64x_and_entropy.svg)

拿 $K = 8$ 算一个具体偏置分布验算：设当前批平均权重 $\bar{\omega} = [0.50,\; \frac{0.50}{7},\; \ldots,\; \frac{0.50}{7}]$，代入计算得：
- $L_A = \frac{1}{8}\big[(0.5 - 0.125)^2 + 7(0.071429 - 0.125)^2\big] = 0.020089$；
- $L_B = 8\big[0.5^2 + 7(0.071429)^2\big] = 2.285714$；
- 核对恒等式：$64 \times 0.020089 + 1 = 2.285714$，小数点后六位完全吻合。
- 核对第 1 专家导数：$\partial L_A / \partial \bar{\omega}_1 = \frac{2}{8}(0.375) = 0.09375$；$\partial L_B / \partial \bar{\omega}_1 = 16(0.5) = 8.0$，扣除概率单纯形均值分量 $16\sum\bar{\omega}_k / 8 = 2.0$ 后，净切空间梯度为 $6.0 = 64 \times 0.09375$。

!!! warning "调参红线：替换负载均衡公式必须同步把系数缩小 K^2 倍"
    对照上图左栏的 64 倍梯度缩放曲线与右栏的路由熵象限：**如果把源码启用的 $L_A$ 换成论文常见的 $L_B$ 却不把系数 $\beta$ 缩小 $K^2 = 64$ 倍，门控会承受放大 64 倍的均匀推力，把所有工况路由强行抹平成 $1/8$，彻底丧失按地形专一路由的能力。**

## 4. 学生更新次序、Go2 静态配置与路由熵健康监控

公式和尺度陷阱都扫清后，最后一步是把 MoE-CTS 接进训练循环，并在 TensorBoard / WandB 里放上能一眼看穿“健康 / 坍缩 / 过度均摊 / 伪分工”四种状态的监控仪表盘。

### 4.1 学生总损失与串行更新次序

学生辅助阶段的总损失为：

$$
L_{\mathrm{student}} = L_{\mathrm{latent}} + \beta\, L_{\mathrm{LB}}
$$

其中 $L_{\mathrm{latent}}$ 同时训练专家共享主干、$K$ 个输出头和门控网络；$L_{\mathrm{LB}}$ 只依赖门控权重，因此**只直接更新 Gate 参数**。工程执行顺序沿用 CTS 的两步串行：先跑完本轮合并 Rollout 的 PPO Epoch 更新，再用学生子集的同状态配对数据执行学生优化器步进。

```mermaid
flowchart TD
    PPO["先完成本轮 PPO 更新"] --> PAIR["取学生子集同状态 z_T / z_S"]
    PAIR --> LAT["L_latent：对齐 sg(z_T)"]
    LAT --> EXP["更新专家主干与输出头"]
    LAT --> GATE["更新门控 Gate"]
    PAIR --> AVG["门控权重按 Batch 求平均"]
    AVG --> LB["L_LB：批次均衡约束"]
    LB --> GATE
    EXP --> STEP["Student 优化器 step"]
    GATE --> STEP
```

### 4.2 `go2_rl_robotlab` 静态配置参考

对应提交 `c85e51c70df0f25e9f865654be978a2c2d53cccd` 的默认静态配置（命令行参数可覆盖）：

| 配置项目 | 静态核对数值 | 工程读码与复现提示 |
|---|---|---|
| 单步本体观测 / 历史长 / 学生历史输入 | `45` 维 / `10` 步 / `450` 维 | 须对齐历史滚动拼接方向与 Reset 填充方式 |
| 潜变量 $z$ 维 / Actor 输入 / 动作输出 | `32` 维 / `77` 维 / `12` 维 | 32 维潜变量 + 45 维本体观测 → 12 维位置偏置 |
| 专家数量 $K$ / 物理步长 / 策略周期 | `8` 个 / `0.005 s` ($200\ \mathrm{Hz}$) / $50\ \mathrm{Hz}$ | `decimation = 4`；共享主干 + 8 个输出头 |
| `teacher_env_ratio` / 并行环境 / Rollout | `0.75` / `16384` / `24` 步 | 0.75 为环境比例；师生策略损失各求均值后 1:1 相加 |
| Epoch / Mini-batch / `beta` 系数 | `5` / `4` / `0.01`（配 $L_A$） | 双 Adam 优化器：先 PPO Epoch，再学生子集辅助更新 |

### 4.3 用双熵与余弦相似度实时诊断路由健康

只看总奖励上升，根本不知道 8 个专家是在认真分工、单专家独裁，还是被迫均摊。每轮迭代建议在日志里并行记录**单样本路由熵 $H_{\mathrm{sample}}$**、**批平均路由熵 $H_{\mathrm{batch}}$** 以及**专家两两平均余弦相似度**：

$$
\begin{aligned}
H_{\mathrm{sample}} &= -\frac{1}{B}\sum_{j=1}^B \sum_{k=1}^K \omega_k^{(j)} \ln\big(\omega_k^{(j)} + 10^{-8}\big) \\
H_{\mathrm{batch}} &= -\sum_{k=1}^K \bar{\omega}_k \ln\big(\bar{\omega}_k + 10^{-8}\big)
\end{aligned}
$$

| 诊断组合 | 健康目标区间（$K=8,\; \ln 8 \approx 2.08$） | 对应异常病灶判定与动作 |
|---|---|---|
| $H_{\mathrm{batch}}$ 高、$H_{\mathrm{sample}}$ 中低 | $H_{\mathrm{batch}} \in [1.8, 2.08]$，$H_{\mathrm{sample}} \in [0.8, 1.5]$ | 健康状态：按工况专一路由，全批 8 专家均衡利用 |
| $H_{\mathrm{batch}}$ 极低（$< 0.8$） | 异常 | 专家坍缩：少数专家通吃，需调大 $\beta$ 或查初始化 |
| $H_{\mathrm{batch}}$ 高、$H_{\mathrm{sample}} \approx 2.08$ | 异常 | 过度均摊：$\beta$ 过大（常见于误用 $L_B$ 差 64×），门控丧失判别力 |
| 专家两两余弦 $\overline{\cos(e_i, e_j)} > 0.9$ | 异常 | 伪分工：权重虽均衡但专家输出几乎复制，缺乏互补性 |

如果日志显示专家两两余弦持续超过 `0.9`（伪分工），可在消融实验中尝试叠加极弱的专家正交惩罚 $L_{\mathrm{orth}} = \frac{1}{K(K-1)}\sum_{i \ne j}(\hat{e}_i^T \hat{e}_j)^2$，注意系数必须足够小以免干扰主对齐损失 $L_{\mathrm{latent}}$。

!!! tip "MoE 训练日志必记的五项诊断字段"
    每次迭代结束在 `no_grad()` 下统计并上报：`moe/batch_entropy`（批平均熵 $H_{\mathrm{batch}}$）、`moe/sample_entropy`（单样本平均熵 $H_{\mathrm{sample}}$）、`moe/max_expert_usage` 与 `moe/min_expert_usage`（最高与最低专家平均使用率），以及 `moe/expert_mean_cos_sim`（$K \times K$ 归一化专家特征矩阵非对角线平均余弦相似度），五项联查即可第一时间区分健康分工、专家坍缩、过度均摊与伪分工。

## 易混概念与工程红线

- **MoE 融合的是潜变量特征 $z_S$，不是按四条腿拆动作**：四足动力学高度耦合，按腿拆专家会破坏整机协调；MoE-CTS 仅替换学生历史编码器。
- **均衡损失压的是批平均分布 $\bar{\omega}_k$，不是单样本分布 $\omega_k^{(j)}$**：健康路由必须同时呈现高 $H_{\mathrm{batch}}$ 和中低 $H_{\mathrm{sample}}$。
- **绝不能用同一 $\beta$ 直接把 $L_A$ 换成 $L_B$**：$K=8$ 时梯度尺度相差 64 倍，换公式必须同步把 $\beta$ 除以 $K^2$。
- **$L_A = 0$ 不代表真分工**：未查专家两两余弦相似度与工况热图前，不要凭空给“专家 1”贴上“爬坡专家”的语义标签。
- **调大 $\beta$ 不等于提升专家表征能力**：$L_{\mathrm{LB}}$ 只直接更新 Gate 参数，过度加权反而会抹平路由判别力。

## 本章自测

1. MoE-CTS 的 8 个专家输出的是关节动作还是特征表征？为何不直接把 4 条腿拆给不同专家控制？
2. 负载均衡损失要求“每个样本”都均匀使用 8 个专家吗？请结合 $H_{\mathrm{sample}}$ 与 $H_{\mathrm{batch}}$ 说明健康状态。
3. 若直接把 $L_A$ 替换为 $L_B = K\sum\bar{\omega}_k^2$（$K=8$）而保留 $\beta = 0.01$，路由熵会出现什么变化？
4. 若某次训练日志显示 $L_A \approx 0$ 且所有专家平均使用率都恰好为 $0.125$，这是否证明专家形成了有效的物理分工？还要查哪项指标？

??? info "自测参考解析（点击展开核对）"
    1. 输出的是历史特征表征 $z_S$（经软加权融合与 L2 归一化后送入共享 Actor），并非关节动作。四条腿运动存在强烈的质心动力学与步态耦合，直接按腿拆分会破坏整机协调。
    2. 不要求。健康状态是高批平均熵 $H_{\mathrm{batch}}$（如 $[1.8, 2.08]$，全批层面 8 个专家都被充分利用）搭配中低单样本熵 $H_{\mathrm{sample}}$（如 $[0.8, 1.5]$，每个具体工况样本专一偏向少数专家）。
    3. 梯度尺度暴涨 $K^2 = 64$ 倍，门控网络承受过强的均匀推力，单样本熵 $H_{\mathrm{sample}}$ 被强行推近上限 $\ln 8 \approx 2.08$，路由退化为平均分配并丧失按工况区分的能力。
    4. 不能证明。若所有专家输出头学成彼此几乎相同的复制向量，即使门控无差别均分使 $L_A = 0$，也没有形成有效互补分工。必须额外检查专家两两平均余弦相似度（$>0.9$ 即伪分工）与不同地形/速度下的门控热图。

## 下一章衔接

到这里，第 4 节的三条历史表征路线全部走完：CTS 用特权教师同状态蒸馏、HiMLoco 用步后响应做双向原型预测、MoE-CTS 用多专家软融合扩充学生表达容量。但它们都还在“纯本体历史”的框架里做文章——如果希望编码器**显式地用变分自编码器（VAE）对未来状态做生成式重建**，并在后面进一步把深度图、高程图等**外感知模态**安全融合进来，该怎么设计？下一章我们将进入第 5 节，从 [DreamWaQ 隐式估计与 VAE 表征](../5.隐式估计与多模态感知/DreamWaQ隐式估计与VAE表征.md) 出发，拆解生成式隐式估计与 AdaBoot 自适应引导机制。

### 参考资料

- *Toward Reliable Sim-to-Real Predictability for MoE-based Robust Quadrupedal Locomotion*, arXiv:2602.00678v4
- Go2 源码核对：`actor_critic_moe_cts.py`、`moe_cts.py`、`moe.py`、`rsl_rl_cfg.py`（commit `c85e51c70df0f25e9f865654be978a2c2d53cccd`）
