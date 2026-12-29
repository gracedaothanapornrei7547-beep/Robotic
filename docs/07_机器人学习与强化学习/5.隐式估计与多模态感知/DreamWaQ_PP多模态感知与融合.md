# DreamWaQ++：多模态融合、HEM 与对比感知

!!! abstract "本章定位"
    - **论文与证据边界**：I. M. A. Nahrendra et al., *DreamWaQ++: Learning Versatile Quadrupedal Locomotion via Implicit Multi-Modal Imagination*, arXiv:2409.19709v2（公开论文 Fig. 2–3 与式 4–13 可确证架构接线与辅助公式；完整训练脚本未开源，优化器拆分与未披露 `detach()` 均严谨保持待查）。
    - **核心突破**：针对纯本体历史“接触前失明”的信息论上限，引入约 $10\ \mathrm{Hz}$ 前向深度点云、$SE(3)$ 分层外感知记忆（HEM）、方差置信滤波与双重 VAE + 对比互信息融合，实现视觉正常时提前跨越、视觉受扰时平滑降级。
    - **前置依赖**：[DreamWaQ 隐式估计与 VAE 表征](DreamWaQ隐式估计与VAE表征.md)、[$SO(3)$ 与 $SE(3)$ 李代数扰动](../../01_数学基础/3.空间数学与李群李代数/SO3与SE3李代数扰动.md)、[Odometry、TF、高程图与排障](../../04_感知与状态估计/4.传感器与LIO_VIO工程/Odometry_TF_高程图与排障.md)。
    - **代码验证**：`code/rl/test_rl_algorithms.py`（`test_dreamwaq_pp_hem_filter_and_contrastive_beta`）。

## 1. 多模态接线与三处常见误读纠偏

纯本体历史策略再强，也只能在足端或膝盖撞上台阶沿之后被动纠偏——这是物理因果律决定的信息极限。要让四足机器人提前预判前方深沟与离散落脚点，必须接入前向深度点云；然而相机帧率仅约 $10\ \mathrm{Hz}$（$100\ \mathrm{ms}$ 间隔内 $50\ \mathrm{Hz}$ 策略走 5 步、$200\ \mathrm{Hz}$ 底层环走 20 步），且脚底存在几何盲区、水面与玻璃会产生剧烈飞点。

![DreamWaQ++ 前向接线](../../assets/figures/dreamwaqpp_wiring.svg)

*图 1　DreamWaQ++ 前向连接全图：显式速度估计头留在本体分支，融合特征 $z_t^{pe}$ 与显式速度 $\hat v_t$ 并行喂入策略，未开源脚本中的潜在 `detach()` 边界不做擅自补画。*

对照图 1，先纠正文献阅读中最高频的三处误解：
1. **外感知与本体是互补而非相互替代**：点云预判几厘米高的几何平面，却分不清它是坚硬岩石还是松软积雪；本体历史实时提供支撑反力与滑移反馈，二者互补。
2. **显式速度估计头留在本体分支**：$\hat v_t$ 直接从本体分支输出，无需等待点云完成时空融合即可参与闭环，这也是相机断线时速度估计不受牵连的结构保障。
3. **严格遵守未开源核验边界**：不能把初代社区复现代码的 `detach()` 习惯直接套用至二代论文。

## 2. HEM 历史对齐、置信滤波与采样参数裁剪 {: .derivation-heading }

### 2.1 HEM：基于 $SE(3)$ 刚体变换补全脚底盲区

当机器人走近台阶时，前向深度相机因视场角遮挡在机体正下方形成盲区。HEM（Hierarchical Exteroceptive Memory）缓存过去数帧点云，利用里程计提供的相对位姿 $T_{t\leftarrow t-k}\in SE(3)$ 将历史点云刚体投影至当前机身坐标系：

$$
P_t^{\mathrm{mem}} = \operatorname{Concat}\big(P_t,\; T_{t\leftarrow t-1}P_{t-1},\; \dots,\; T_{t\leftarrow t-k}P_{t-k}\big)
\tag{1}
$$

$$
\begin{aligned}
T_{t\leftarrow t-k} &= \begin{bmatrix} R_{t\leftarrow t-k} & t_{t\leftarrow t-k} \\ 0_{1\times 3} & 1 \end{bmatrix}, \\
\tilde p_t^{(t-k)} &= \begin{bmatrix} R_{t\leftarrow t-k}p_{t-k} + t_{t\leftarrow t-k} \\ 1 \end{bmatrix}
\end{aligned}
\tag{2}
$$

上下楼梯或急转弯伴随剧烈俯仰与偏航旋转，必须采用先旋转再平移的完整 $SE(3)$ 变换（如图 2 所示）。若历史点 $p_{t-k}=[1,0,0.2]^{\mathrm T}\ \mathrm{m}$ 经绕竖直轴旋转 $30^\circ$ 加平移 $[0.5,-0.2,0.1]^{\mathrm T}\ \mathrm{m}$，正确结果为 $[1.366, 0.300, 0.300]^{\mathrm T}\ \mathrm{m}$；若误写成先平移后旋转 $R(p+t)$，则会给出 $[1.399, 0.577, 0.300]^{\mathrm T}\ \mathrm{m}$，凭空产生 $0.277\ \mathrm{m}$ 横向错位。

![HEM 历史点云对齐](../../assets/figures/dreamwaqpp_hem_align.svg)

*图 2　HEM 历史对齐：过去帧观测到的台阶沿经完整 $SE(3)$ 刚体搬运填补当前脚底盲区，但仍受限于静态环境假设与里程计精度。*

### 2.2 PointNet 方差滤波与参数裁剪语义辨析

拼入的记忆点云仍携带闪烁与飞点。论文式 (4) 对点云特征 $\psi^e(P)$ 直接依据特征统计标准差 $\sigma(P)$ 施加平滑衰减权重：

$$
\mathcal C(P) = \psi^e(P) \odot \big[1 - \tanh(\sigma(P))\big]
\tag{3}
$$

随着波动加剧：$\sigma=0 \implies w=1.000$；$\sigma=0.5 \implies w=0.538$；$\sigma=1 \implies w=0.238$；$\sigma=2 \implies w=0.036$；$\sigma=3 \implies w=0.005$。注意 $\sigma(P)$ 仅代表波动抑制权重，**不具校准概率语义**；且与式 (4) 的 VAE 潜变量标准差 $g_\sigma(x)$ 同名不同物。

在重参数化采样中，论文式 (5) 对分布参数头施加上下界限幅：

$$
\begin{aligned}
\sigma_{\min} &\le g_\sigma(x) \le \sigma_{\max}, \\
z &= g_\mu(x) + g_\sigma(x)\odot \varepsilon, \\
&\quad \varepsilon \sim \mathcal N(0, I)
\end{aligned}
\tag{4}
$$

==这属于“分布参数范围裁剪”，绝非统计学里的“截断高斯（Truncated Gaussian）”==：噪声 $\varepsilon$ 的支撑集仍是整条实数轴 $(-\infty,+\infty)$，潜变量尾部并没有被切掉（图 3 对比了置信衰减曲线与标准差参数裁剪语义）。

![置信衰减与标准差裁剪](../../assets/figures/dreamwaqpp_confidence_clip.svg)

*图 3　左：特征波动置信衰减曲线；右：标准差参数裁剪不改变无界采样支集，注意区分两个同名的 $\sigma$。*

## 3. 四项互补辅助目标：双重 VAE、自适应 $\beta$、对比与互信息

为协同训好本体、外感知与融合特征，DreamWaQ++（式 8–13）设计了四类辅助监督：

**1. 双重 VAE 与自适应 $\beta$ 调度**：本体分支重建下一帧本体观测 $o_{t+1}^p$，融合分支重建仿真局部高度图真值 $h_t$（==正则化的对象是融合特征 $z_t^{pe}$，不是单模态视觉特征==）：

$$
\begin{aligned}
L_{\mathrm{VAE}}^p &= \operatorname{MSE}(\hat o_{t+1}^p, o_{t+1}^p) + \beta_p D_{\mathrm{KL}}\big(q(z_t^p\mid H_t)\,\|\,p(z_t^p)\big), \\
L_{\mathrm{VAE}}^e &= \operatorname{MSE}(\hat h_t, h_t) + \beta_e D_{\mathrm{KL}}\big(q(z_t^{pe}\mid o_t^{pe})\,\|\,p(z_t^{pe})\big)
\end{aligned}
\tag{5}
$$

其中一维对角高斯 KL 闭式 $D_{\mathrm{KL}}=\frac{1}{2}(\mu^2+\sigma^2-1-\ln\sigma^2)$（如 $\mu=0.5,\sigma=0.8$ 得 $0.168\ \mathrm{nat}$），$\sigma_{\min}$ 防止 $-\ln\sigma^2\to+\infty$。针对高度分支，论文用自适应 $\beta$ 调节容量分配：

$$
\beta_{\mathrm{new}} = \operatorname{clip}\Big[\beta\exp\big(\eta_\beta(\tau_{\mathrm{rec}} - L_{\mathrm{rec}})\big),\ \beta_{\min},\ \beta_{\max}\Big]
\tag{6}
$$

重建误差 $L_{\mathrm{rec}} > \tau_{\mathrm{rec}}$ 时指数为负、$\beta$ 缩小以放宽正则优先把高度建准（如 $\eta_\beta=2$、超阈 $0.5$ 时因子 $\exp(-1)=0.368$）；反之收紧正则（图 4）。注意本体分支采用固定 $\beta_p$。

![自适应 beta 调度](../../assets/figures/dreamwaqpp_beta_adaptive.svg)

*图 4　自适应 $\beta$ 调节方向：高度重建未达标时自动降低正则权重释放表征容量（曲线两端在实际中另受上下界截断）。*

**2. 对比锚点（非本体-视觉 InfoNCE）与技能互信息**：论文式 (12) 让融合表征 $z_t^{pe}$ 贴近停梯度的特权高度编码正锚点 $\operatorname{sg}(g_{\theta_h}(h_t))$，并按**逐维铰链裕度**推开均匀采样的随机负锚点 $z_t^{\mathrm{random}}$（不含温度 Softmax）：

$$
\begin{aligned}
L_+ &= \lambda_c \big\lVert z_t^{pe} - \operatorname{sg}\big(g_{\theta_h}(h_t)\big)\big\rVert_2^2, \\
L_- &= (1-\lambda_c)\big\lVert \max\!\big(0,\ m - (z_t^{pe} - z_t^{\mathrm{random}})\big)\big\rVert_2^2
\end{aligned}
\tag{7}
$$

如二维向量 $z_t^{pe}=[0.2,-0.1]^{\mathrm T}$、负锚点 $[0.0,0.4]^{\mathrm T}$、$m=1,\lambda_c=0.5$ 时，逐维差 $[0.2,-0.5]^{\mathrm T}$，负项得 $0.5\times(0.8^2+1.5^2)=1.445$——它塑造的是逐维偏序而非球面欧氏距离裕度。式 (13) 另设互信息目标 $\mathcal G_{\mathrm{versatility}} = I(o_t^{pe}; z_t^{pe}) = \mathcal H(z_t^{pe}) - \mathcal H(z_t^{pe}\mid o_t^{pe})$ 兼顾技能多样性与观测确定性（图 5）。

![对比锚点与互信息](../../assets/figures/dreamwaqpp_contrast_mi.svg)

*图 5　融合特征受到的四股组织力：向特权高度正锚点靠拢、与随机负锚点保持逐维裕度，并在互信息驱动下平衡边际与条件熵。*

## 4. 真机相机失效防护、外参敏度与推理预算

论文遮挡实验证明了多模态架构在碰台阶后的渐进降级容错（伴随轻微接触增多），但**绝不等于相机坏掉依然等效安全**。真机落地必须配齐四道护栏（图 6 展示看门狗与外参放大定量账）：

1. **时间戳超龄看门狗**：当点云过期时长 $\Delta t_{\mathrm{stale}} = t - t_{\mathrm{pc}}$ 超阈值后指数衰减置信权重（如 $\tau_0=100\ \mathrm{ms},\ \tau_{\max}=250\ \mathrm{ms},\ \gamma=20\ \mathrm{s^{-1}}$ 下，$150/200/250\ \mathrm{ms}$ 依次衰减至 $0.368/0.135/0.050$ 后清零），防止过期地形残留在脚底制造幽灵障碍。
2. **强反光/全黑帧拒收**：高度区间裁剪与有效点占比低于阈值时拒收该帧并维持计时。
**3. 外参俯仰在线告警**：相机支架俯仰角偏差 $\Delta\theta$ 在前方距离 $L$ 处造出的高程假台阶为：

$$
\Delta z_{\mathrm{ext}} = L\tan\Delta\theta \approx L\,\Delta\theta
\tag{8}
$$

当 $\Delta\theta = 2^\circ$（$0.0349\ \mathrm{rad}$）时，$L=0.5/1.0/2.0\ \mathrm{m}$ 处分别产生 $1.75/3.49/6.98\ \mathrm{cm}$ 虚假台阶！反推要求 $1\ \mathrm{m}$ 处假台阶 $<1\ \mathrm{cm}$，则外参俯仰标定必须锁死在 $\Delta\theta < 0.57^\circ$（工程控制在 $1^\circ$ 内）。

**4. 双策略热切换回退**：断流超时（如 $>1.0\ \mathrm{s}$）平滑限速并切换至纯本体盲走策略。

![相机失效防护两笔账](../../assets/figures/dreamwaqpp_camera_guards.svg)

*图 6　点云超龄置信衰减曲线（左）与支架俯仰偏 $2^\circ$ 在不同前瞻距离下的虚假高程投影误差（右）。*

在机载计算预算上（Orin NX / x86 量级示意），深度转换（$0.5$–$1.0\ \mathrm{ms}$）+ HEM 与体素下采样（$0.4$–$0.8\ \mathrm{ms}$）+ 点云编码与融合（$0.8$–$1.8\ \mathrm{ms}$）+ 策略推理（$<0.2\ \mathrm{ms}$）合计仅 $1.7$–$3.8\ \mathrm{ms}$，仅占 $50\ \mathrm{Hz}$（$20\ \mathrm{ms}$）周期的 $19\%$；真正制约前瞻反应速度的往往是 $10\ \mathrm{Hz}$ 点云自身到达节奏。

| 对比维度 | HiMLoco | MoE-CTS | DreamWaQ | DreamWaQ++ |
|---|---|---|---|---|
| 传感器输入 | 本体历史 | 本体历史 | 本体历史 | 本体历史 + $\sim 10\ \mathrm{Hz}$ 点云 |
| 显式速度头 | 有 | 无 | 有 | 有（留本体分支） |
| 隐式表征机制 | 原型对比 | 特权蒸馏 | 本体 VAE | 双重 VAE + 对比 + 互信息 |
| 地形交互模式 | 接触后被动适应 | 接触后被动适应 | 接触后被动适应 | **前瞻几何预判 + 接触反馈** |
| 外参标定敏感度 | 无 | 无 | 无 | **强**（俯仰须控 $1^\circ$ 内） |

## 5. 梯度核验边界与两代演进收束

由于官方未公开完整训练脚本，图 7 将可由论文公式确证的直接依赖（实线）与有待核查代码的截断/优化器边界（虚线）严格分栏；真机部署仅保留图 1 前向接线上的模块，彻底剥离高度重建解码器、正负锚点、Critic 与互信息估计器。

![梯度归属与部署裁剪](../../assets/figures/dreamwaqpp_gradient_deploy.svg)

*图 7　DreamWaQ++ 训练信号归属与部署裁剪边界：实线可由公开公式确证，虚线保持待查不做猜测。*

尽管一、二代均冠以 Dream 之名，二者均**不属于基于显式世界模型多步想象轨迹的模型强化学习（MBRL）**——它们通过隐式生成/对比表征增强无模型策略的动力学想象力，从一代纯本体被动修正迈向二代多模态前瞻融合。

## 6. 自测题

1. 点云掉帧期间，HEM 将过去几帧点云经 $SE(3)$ 变换拼到当前坐标系，能否提前发现刚滚入脚底盲区的动态球体？
2. 某复述称“DreamWaQ++ 用本体编码与视觉编码做标准 InfoNCE 对比学习，因此相机坏掉也能无缝等价行走”。对照式 (7) 与 §4 指出三处错误。
3. 式 (6) 中高度重建误差 $L_{\mathrm{rec}}$ 骤升远超阈值 $\tau_{\mathrm{rec}}$ 时，KL 正则系数 $\beta$ 变大还是变小？若 $\eta_\beta=2$、超阈值 $0.5$，乘性缩放因子是多少？
4. 相机支架俯仰偏斜 $2^\circ$，前方 $1.0\ \mathrm{m}$ 与 $2.0\ \mathrm{m}$ 处分别产生多大高程误判？要使 $1.0\ \mathrm{m}$ 处假台阶 $<1\ \mathrm{cm}$，俯仰误差须控在多少度内？

??? example "参考解析"
    1. 不能。HEM 隐含静态环境假设，只能搬运历史时刻已经采集到的点云，无法凭空观测掉帧窗口内新进入盲区的动态障碍。
    2. 三处错误：① 对比对象是融合特征 $z_t^{pe}$ 与停梯度的特权高度正锚点及随机负锚点，并非本体对视觉；② 损失是平方差加逐维铰链裕度，不含温度 Softmax 分母；③ 相机失效容错靠本体独立支路、看门狗衰减与安全回退护栏实现，论文仅证实在碰台阶后渐进降级（伴随接触增多），绝非等价安全。
    3. 变小（放宽正则约束，腾出容量优先降重建误差）。当 $\tau_{\mathrm{rec}}-L_{\mathrm{rec}}=-0.5$ 且 $\eta_\beta=2$ 时，乘性因子为 $\exp(-1)\approx 0.368$。
    4. 由式 (8)，$1.0\ \mathrm{m}$ 处偏差约 $3.49\ \mathrm{cm}$，$2.0\ \mathrm{m}$ 处约 $6.98\ \mathrm{cm}$；要求 $1.0\ \mathrm{m}$ 处假台阶 $<1\ \mathrm{cm}$，须 $\Delta\theta < 0.01\ \mathrm{rad}\approx 0.57^\circ$。

## 7. 参考资料

- Nahrendra, I. M. A., et al. *DreamWaQ++: Learning Versatile Quadrupedal Locomotion via Implicit Multi-Modal Imagination*, arXiv:2409.19709v2.
- Kingma, D. P., & Welling, M. *Auto-Encoding Variational Bayes*, ICLR 2014.
- Qi, C. R., et al. *PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation*, CVPR 2017.
