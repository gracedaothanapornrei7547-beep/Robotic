# DreamWaQ：隐式状态估计与 VAE 上下文表征

!!! abstract "本章定位"
    - **论文与版本边界**：I. M. A. Nahrendra et al., *DreamWaQ: Learning Robust Quadrupedal Locomotion With Implicit Terrain Imagination via Deep Reinforcement Learning*, ICRA 2023（arXiv:2301.10602v2）；同步对照第三方社区复现 `romankalyna/dreamwaq-isaaclab`（静态核对 `cenet.py`、`dreamwaq_actor_critic.py`），严格区分论文接线与社区代码实现差异。
    - **核心突破**：不依赖特权教师策略，仅从本体观测历史通过 CENet（Context-Aided Estimator Network）同时抽取显式线速度 $\hat v_t$ 与变分上下文隐变量 $z_t$，并利用 AdaBoot 在训练期完成从仿真真值速度向估计速度的平滑断奶。
    - **前置依赖**：[PPO 算法原理与更新](../2.核心强化学习算法/PPO算法原理与更新.md)、[HiMLoco 历史表征与原型学习](../4.历史表征与特权学习/HiMLoco历史表征与原型学习.md)。
    - **代码验证**：`code/rl/test_rl_algorithms.py`（`test_dreamwaq_reparam_backprop_kl_and_adaboot`）。

## 1. 速度歧义与版本接线对照

HiMLoco 用原型聚类解决隐状态表征，CTS 则借特权教师在线蒸馏。DreamWaQ 走了第三条路：==用生成式变分自编码器（VAE）对观测进行重建，把本体历史中的接触与地形动力学压成连续潜变量 $z_t$==。

即便速度估计器把三维线速度 $\hat v_t$ 估到毫厘不差，单独的速度输入仍然存在多对一歧义：在同样 $0.4\ \mathrm{m/s}$ 前向速度下，机器人在高摩擦平地小跑、前足顶着暗台阶高力矩蹬爬、以及湿滑地面打滑前移所需的关节力矩截然不同（图 1）。因此 CENet 必须并行产出两路信号：

$$
\begin{aligned}
H_t &\longrightarrow (\hat v_t,\; z_t), \\
a_t &\sim \pi_\theta(\cdot\mid o_t,\; \tilde v_t,\; z_t)
\end{aligned}
\tag{1}
$$

其中 $\tilde v_t$ 是训练期经 AdaBoot 切换的速度输入（部署时恒取 $\tilde v_t=\hat v_t$）。注意区分估计精度与控制跟踪精度：指令要求 $0.7\ \mathrm{m/s}$、实测与估计同为 $0.4\ \mathrm{m/s}$ 时，估计器完全准确，跟不上指令应排查奖励或力矩限幅。

![同速度不同工况](../../assets/figures/rl07_dreamwaq_speed_ambiguity.svg)

*图 1　同为 $0.4\ \mathrm{m/s}$ 速度下的三种动力学处境：单靠显式速度呈多对一映射，必须由隐上下文 $z_t$ 补充区分。*

在进入损失与梯度之前，必须先核清**原论文 v2** 与**社区复现**的两处关键接线差异——否则极易对“重建梯度到底流没流向速度头”得出截然相反的结论：

| 结构对照点 | 原论文 v2（Fig. 2 与正文式 7） | 社区复现（`cenet.py` 静态核对） |
|---|---|---|
| **观测重建目标** | 预测下一帧本体观测 $o_{t+1}$ | 重建当前帧本体观测 $o_t$ |
| **解码器输入接线** | 联合输入 `decoder([v_hat, z])` | 单分支输入 `decoder(z)` |
| **重建梯度是否直达速度头** | 联合接线且未截断时存在可达路径 | 不经过速度头，仅经共享编码主干 |
| **送入策略前的 `detach()`** | 正文概括联合训练，未披露全部截断细节 | `get_actor_obs()` 对 $\hat v_t$ 与 $z_t$ 均执行 `detach()` |

## 2. CENet 变分重参数化、ELBO 与后验坍缩 {: .derivation-heading }

若直接训练确定性自编码器 $H_t \to z_t$，潜空间容易出现不连续空洞，真机噪声稍有扰动便落出训练域；若从后验分布 $q_\psi(z_t\mid H_t)$ 直接采样，随机节点又会阻断梯度反向传播。

### 2.1 路径导数重参数化

CENet 用共享编码主干抽取特征 $f_t=E_\psi(H_t)$，分出速度头 $\hat v_t=V_\eta(f_t)$、均值头 $\mu_t=M_\mu(f_t)$ 与对数方差头 $\ell_t=\log\sigma_t^2=M_\ell(f_t)$，将随机性剥离至外生标准正态噪声 $\varepsilon_t$：

$$
\begin{aligned}
z_t &= \mu_t + \sigma_t \odot \varepsilon_t, \\
\sigma_t &= \exp(\ell_t / 2), \qquad \varepsilon_t \sim \mathcal N(0, I)
\end{aligned}
\tag{2}
$$

相比高方差的评分函数梯度估计（REINFORCE），固定本次 $\varepsilon_t$ 后 $z_t$ 是 $(\mu_t, \sigma_t)$ 的确定性可微函数，直接保留了观测重建损失传回来的精确一阶雅可比信息。工程实现中通常对 $\ell_t$ 夹紧至 $[-10, 4]$（对应 $\sigma\in[0.0067, 7.39]$）以防极端碰撞导致指数上溢。注意 $\sigma_t$ 并非经过概率校准的危险报警阈值，切勿将其直接用于避障判断。

### 2.2 证据下界（ELBO）与对角高斯 KL 闭式

CENet 的三项辅助损失组合如式 (3) 与图 2 所示：

$$
\begin{aligned}
L_{\mathrm{CE}} &= L_{\mathrm{est}} + L_{\mathrm{rec}} + \beta L_{\mathrm{KL}}, \\
L_{\mathrm{est}} &= \operatorname{MSE}(\hat v_t, v_t), \\
L_{\mathrm{rec}} &= \operatorname{MSE}(\hat o_{t+1}, o_{t+1})
\end{aligned}
\tag{3}
$$

![CENet 架构与三项损失](../../assets/figures/rl07_dreamwaq_cenet_adaboot.svg)

*图 2　CENet 架构接线：共享主干分出速度头与潜分布头，重参数化采样后经解码器（按版本分为联合或单分支）重建观测。*

**完整 ELBO 推导**：设隐变量先验 $p(z)=\mathcal N(0,I)$、似然 $p(o\mid z)$，利用 Jensen 不等式（$\log\mathbb E[\cdot]\ge\mathbb E[\log\cdot]$）对对数边缘似然缩放：

$$
\begin{aligned}
\log p(o\mid H)
&=\log\int q_\psi(z\mid H)\,\frac{p(o\mid z)p(z)}{q_\psi(z\mid H)}\,dz\\
&\ge \mathbb E_{q_\psi}\!\left[\log p(o\mid z)+\log p(z)-\log q_\psi(z\mid H)\right]\\
&= \mathbb E_{q_\psi}[\log p(o\mid z)] - D_{\mathrm{KL}}\!\big(q_\psi(z\mid H)\,\|\,p(z)\big)
\end{aligned}
$$

当解码似然取固定方差高斯 $p(o\mid z)=\mathcal N(\hat o(z),\sigma_o^2 I)$ 时，最大化 ELBO 等价于最小化 $\operatorname{MSE}(\hat o,o)+\beta L_{\mathrm{KL}}$（$\beta$ 吸收了 $2\sigma_o^2$ 尺度）。由于后验取各维独立对角高斯，利用 $\mathbb E_q[(z-\mu)^2]=\sigma^2$ 与 $\mathbb E_q[z^2]=\mu^2+\sigma^2$ 对标准正态先验积分，即得 KL 闭式：

$$
\begin{aligned}
D_{\mathrm{KL}}\big(\mathcal N(\mu,\sigma^2)\,\|\,\mathcal N(0,1)\big)
&= \mathbb E_q\!\left[-\tfrac{1}{2}\log\sigma^2 - \frac{(z-\mu)^2}{2\sigma^2} + \frac{z^2}{2}\right] \\
&= \frac{1}{2}\sum_{j=1}^{d_z}\big(\mu_j^2 + \sigma_j^2 - \log\sigma_j^2 - 1\big)
\end{aligned}
$$

### 2.3 后验坍缩：$L_{\mathrm{KL}} \to 0$ 的假收敛陷阱

KL 项在 $\mu=0, \sigma=1$ 处取全局极小值 $0$。当 $\beta$ 过大或解码器过强时，编码器会偷懒忽略输入历史 $H_t$、直接输出标准正态 $\mathcal N(0,I)$，使 $L_{\mathrm{KL}}$ 瞬间归零而 $z_t$ 彻底失去信息区分度（图 3）。

![KL 形状与后验坍缩](../../assets/figures/rl07_dreamwaq_kl_collapse.svg)

*图 3　单维 KL 随 $\sigma$ 的变化（$\mu=0$）：$\sigma=0.1, 0.5, 1, 2$ 时分别为 $1.808, 0.318, 0, 0.807$；最小值为 0 的点恰对应无信息的后验坍缩。*

工程上通过 **KL 退火**（前几百轮将 $\beta$ 从 $0$ 线性升至目标量级 $10^{-3}\sim 10^{-2}$）、**自由比特下限**（$\sum_j\max(\lambda_{\mathrm{fb}}, D_{\mathrm{KL},j})$）以及**监控各维均值跨样本方差 $\operatorname{Var}_H(\mu_j)$**（若绝大多数维低于 $10^{-3}$ 则告警）来防坍缩。同时务必核对源码对 $d_z$ 维是 `sum` 还是 `mean`——$d_z=16$ 时二者 $\beta$ 有效尺度相差 $16$ 倍。

## 3. 重参数化反向传播手算与 `detach()` 梯度矩阵

固定本次采样噪声 $\varepsilon$，对式 (2) 链式求导（记上游重建梯度 $g_z=\partial L_{\mathrm{rec}}/\partial z$）：

$$
\begin{aligned}
\frac{\partial L_{\mathrm{rec}}}{\partial\mu} &= g_z, \\
\frac{\partial L_{\mathrm{rec}}}{\partial\sigma} &= g_z\odot\varepsilon, \\
\frac{\partial L_{\mathrm{rec}}}{\partial\ell} &= \frac{1}{2}\,g_z\odot\sigma\odot\varepsilon
\end{aligned}
\tag{4}
$$

!!! example "标量全链路手算验算（对应 test_rl_algorithms.py）"
    设 $\mu=1.0,\ \sigma=0.5,\ \varepsilon=0.2$，线性解码 $\hat y=wz$（$w=2.0$），标签 $y=3.0$，损失 $L=(\hat y-y)^2$：
    - **前向**：$z=1.0+0.5\times 0.2=1.1$，$\hat y=2.2$，$L=(2.2-3.0)^2=0.64$。
    - **反向**：$\partial L/\partial\hat y=2(2.2-3.0)=-1.6$，$\partial L/\partial w=-1.6\times 1.1=-1.76$，$g_z=-1.6\times 2.0=-3.2$。
    - **重参数化反传**：$\partial L/\partial\mu=-3.2$，$\partial L/\partial\sigma=-3.2\times 0.2=-0.64$，$\partial L/\partial\ell=\tfrac{1}{2}(-3.2)(0.5)(0.2)=-0.16$；按学习率 $\eta=0.01$ 更新后 $w_{\mathrm{new}}=2.0-0.01(-1.76)=2.0176$（全部与有限差分及单元测试吻合）。注意若某步抽到 $\varepsilon=0$，单步 $\partial L/\partial\ell=0$ 属正常现象，$\sigma$ 靠多步 $\varepsilon$ 正负分布平均完成更新（全局梯度通路见图 4）。

![梯度可达性总览](../../assets/figures/rl07_dreamwaq_gradient_paths.svg)

*图 4　DreamWaQ 反向梯度路径总览（箭头指向参数更新方向）：社区版策略入口的 `detach()` 仅阻断策略梯度回流编码器，不阻断辅助损失更新主干。*

| 损失或截断写法 | 独立速度头 | 潜分布头 | 共享编码主干 | 解码器 |
|---|---|---|---|---|
| $L_{\mathrm{est}}$ | 有 | 无直接路径 | 有 | 无 |
| $L_{\mathrm{KL}}$ | 无直接路径 | 有 | 有 | 无 |
| $L_{\mathrm{rec}}$（社区 `decoder(z)`） | 无直接路径 | 有 | 有 | 有 |
| $L_{\mathrm{rec}}$（论文 `decoder([v_hat, z])`） | 有直接路径 | 有 | 有 | 有 |
| $L_{\mathrm{rec}}$（`decoder(z.detach())`） | 无 | 被截断 | 无来自 $L_{\mathrm{rec}}$ 梯度 | 仅更新解码器 |
| $L_{\mathrm{rec}}$（`decoder(cat(v_hat, z.detach()))`） | 有 | 被截断 | 仍经 $\hat v$ 更新 | 有 |

## 4. 特权 Critic 与 AdaBoot 概率方向纠偏

训练初期 CENet 尚未收敛，直接喂入误差极大的 $\hat v_t$ 会让策略连站立都学不稳；全程喂仿真真值 $v_t$ 又会在部署瞬间崩溃。DreamWaQ 用特权 Critic（仅降优势方差、部署裁掉）配合 **AdaBoot** 实现速度来源的平滑过渡。

原论文利用多环境回合总奖励 $\mathbf R$ 的变异系数 $\operatorname{CV}(\mathbf R)=\sigma(\mathbf R)/\mu(\mathbf R)$ 度量策略成熟度，特权 Critic 与 AdaBoot 调度如图 5、图 6 所示：

$$
\begin{aligned}
p_{\mathrm{boot}} &= 1 - \tanh\!\big(\operatorname{CV}(\mathbf R)\big), \\
b &\sim \operatorname{Bernoulli}(p_{\mathrm{boot}}), \\
\tilde v_t &= b\,\hat v_t + (1 - b)\,v_t
\end{aligned}
\tag{5}
$$

![特权评论员与 AdaBoot](../../assets/figures/rl07_dreamwaq_critic_adaboot.svg)

*图 5　DreamWaQ 训练期两件套：特权状态仅进入 Critic 降方差，AdaBoot 在真值与估计速度之间按概率切换；二者在部署时全部裁剪。*

![AdaBoot 概率曲线](../../assets/figures/rl07_dreamwaq_adaboot_curve.svg)

*图 6　AdaBoot 概率曲线 $p_{\mathrm{boot}}=1-\tanh(\operatorname{CV})$：$\operatorname{CV}=1.0$（早期波动大）时 $p_{\mathrm{boot}}\approx 0.238$，约 $76\%$ 用真值托底；$\operatorname{CV}=0.1$（成熟稳态）时 $p_{\mathrm{boot}}\approx 0.900$，约 $90\%$ 强制用估计速度适应真机误差。*

> **方向与工程封装纠偏**：==$p_{\mathrm{boot}}$ 是选用“估计速度 $\hat v_t$”的概率，而非选用真值的概率==（与 TD 时序差分自举毫无关系）。工程实现中当训练极早期 $\mu(\mathbf R)\le 0$ 时直接算 $\sigma/\mu$ 会除零或使 $p_{\mathrm{boot}}>1$，应加分母保护 $\max(|\mu(\mathbf R)|,\epsilon_R)$ 并截断至 $[0,1]$；同时联合检查 `est/vel_rmse` 与奖励均值本身，避免所有机器人“集体原地躺平”使奖励方差趋零导致 $p_{\mathrm{boot}}$ 假飙升。

## 5. 时序闭环、部署裁剪与假设边界

最后需注意两项易踩时序坑与一项部署隐雷：
1. **重置前终态与 PPO 条件一致**：预测 $o_{t+1}$ 时不得将自动重置后的新回合初态误配给旧回合末帧；多 Epoch 重算 $\log\pi_\theta$ 时必须锁定采样期缓存的伯努利开关 $b$ 与高斯噪声 $\varepsilon_t$，避免密度比混入额外随机波动。
2. **部署潜变量确定性核查**：上真机仅保留图 7 左侧模块；务必逐行核查导出脚本——`model.eval()` 与确定性动作均值并不会自动把潜变量重参数采样切换为分布均值 $z_t=\mu_t$，必须显式锁定。

![部署裁剪清单](../../assets/figures/rl07_dreamwaq_deploy_trim.svg)

*图 7　DreamWaQ 训练期与部署期模块裁剪对照：真机推理保留归一化、历史缓冲、编码主干、速度头、均值分支与确定性策略。*

**失效边界**：对角高斯后验在多峰接触模式（如左右脚对称试探）下会抹平模态；纯本体传感器存在信息论上限，前方深沟高台阶在接触发生前不可见，需要后续 DreamWaQ++ 引入外感知几何记忆补齐。

## 6. 自测题

1. 当估计器输出的 $\hat v_t=0.4\ \mathrm{m/s}$ 已完全等于仿真真值时，为什么策略仍然需要隐式上下文 $z_t$？
2. 比较社区版 `decoder(z)` 与论文版 `decoder([v_hat, z])`：为什么前者 $L_{\mathrm{rec}}$ 无法直接更新速度头？若对送往解码器的 $z$ 执行 `z.detach()`，会冻结整个共享编码主干吗？
3. 回合奖励变异系数 $\operatorname{CV}$ 从 $1.0$ 降到 $0.1$ 时，AdaBoot 喂给策略的是约 $90\%$ 靠真值还是约 $90\%$ 靠估计速度？
4. 训练中 $L_{\mathrm{KL}}$ 迅速降为 $0$ 且 $\operatorname{Var}_H(\mu_j)<10^{-4}$，发生了什么现象？如何解决？

??? example "参考解析"
    1. 因为三维线速度把高摩擦平地小跑、顶台阶高力矩蹬爬和湿滑地面打滑压成了同一个向量；$z_t$ 用来消除同速多义性，编码速度之外的接触动力学语境（图 1）。
    2. `decoder(z)` 的计算图不经过速度头，故不存在直达速度头的梯度路径（仅经共享主干间接影响）。对输入解码器的 $z$ 做 `detach()` 只切断 $L_{\mathrm{rec}}$ 经 $z$ 的支路，$L_{\mathrm{est}}$ 与 $L_{\mathrm{KL}}$ 仍照常更新共享主干。
    3. 约 $90\%$ 靠估计速度 $\hat v_t$：由式 (5)，$p_{\mathrm{boot}}=1-\tanh(0.1)\approx 0.900$ 代表 $b=1$（选用 $\hat v_t$）的概率（图 6）。
    4. 发生了后验坍缩（编码器忽略历史输出无信息先验 $\mathcal N(0,I)$）。可通过 KL 退火、自由比特配额或调小 $\beta$（先核对 KL 是 `sum` 还是 `mean`）并监控活跃维度方差修复。

## 7. 参考资料

- Nahrendra, I. M. A., et al. *DreamWaQ: Learning Robust Quadrupedal Locomotion With Implicit Terrain Imagination via Deep Reinforcement Learning*, ICRA 2023, arXiv:2301.10602v2.
- Kingma, D. P., & Welling, M. *Auto-Encoding Variational Bayes*, ICLR 2014.
- 社区复现静态参考：`romankalyna/dreamwaq-isaaclab`（`cenet.py`、`dreamwaq_actor_critic.py`，仅作工程对照样本）。
