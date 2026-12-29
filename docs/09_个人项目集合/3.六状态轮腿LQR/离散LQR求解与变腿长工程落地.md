# 六状态轮腿机器人：离散 LQR 求解与变腿长工程落地

!!! abstract "本章定位"
    - **核心问题**：将[第 2 篇](静态平衡兼容线与误差动力学.md)的连续误差动力学 $\dot e=Ae+B\delta u$ 落地为 1 kHz 数字控制器：涵盖 Bryson 权重尺度、$8\times 8$ 增广矩阵指数精确 ZOH 离散、DARE 极点与多通道裕度验收、变腿长调度 $K_d(L)$ 与虚腿 VMC 映射。
    - **前置依赖**：[第 1 篇](系统构型与拉格朗日动力学建模.md) ｜ [第 2 篇](静态平衡兼容线与误差动力学.md) ｜ **双精度验证**：`code/projects/test_projects_and_eng.py`（教学参数离线验算，未绑定实机标定，装机前须重新辨识）。
    - **符号约定**：$e=x-x_d=[\delta\theta,\delta\dot\theta,\delta s,\delta\dot s,\delta\phi,\delta\dot\phi]^{\mathrm T}$，$\delta u=[\delta T_w,\delta T_p]^{\mathrm T}$，实际下发 $u=u_d+\delta u$，$T_s=1\ \mathrm{ms}$。

在数字控制器上，一个极易酿成真机失稳的习惯是“在连续域解出一个 $K_c$，然后直接把系数抄进 50 Hz 或 1 kHz 的离散中断里”。当控制周期拉长到 20 ms（50 Hz）时，拍内零阶保持（ZOH）引起的信号冻结效应会直接把连续最优增益 $K_c$ 的闭环极点推出单位圆外（最大极点模高达 $1.880571$，发散）；而即便在 1 kHz 下运行，一旦发生变腿长起蹲、虚腿 VMC 雅可比方向定义颠倒，或因通信与估计耗时超期导致有效周期漂移，名义“最优控制器”同样会瞬间崩溃。

---

## 1. Bryson 权重尺度与精确零阶保持离散化

LQR 通过二次代价函数权衡状态误差与力矩消耗：

$$
\begin{aligned}
J_c &= \int_0^\infty\left(e^{\mathrm T}Q_ce+\delta u^{\mathrm T}R_c\delta u\right)dt \\
J_d &= \sum_{k=0}^{\infty}\left(e_k^{\mathrm T}Q_de_k+\delta u_k^{\mathrm T}R_d\delta u_k\right)
\end{aligned} \tag{1}
$$

针对六维混合量纲（rad 与 m 并存），采用 Bryson 法则按允许最大偏差给权重初值 $Q_{c,ii}\approx 1/e_{i,\max}^2,\; R_{c,jj}\approx 1/u_{j,\max}^2$。本篇取 $Q_c=\operatorname{diag}(300,20,80,10,400,20)$、$R_c=\operatorname{diag}(0.5,0.5)$（图 1）：$R=0.5$ 对应等效允许力矩 $1.414\ \mathrm{N\cdot m}$，但权重只是软惩罚，不代替硬件硬限幅（§2 算例轮力矩将达 $1.606\ \mathrm{N\cdot m}$）。离散化取 $Q_d=T_s Q_c,\; R_d=T_s R_c$（同乘正标量不改变最优增益 $K_d$）。

![Bryson 权重等效允许偏差](../../assets/figures/wheel_leg_lqr3_bryson.svg)

*图 1　算例权重 $(Q_c, R_c)$ 对应的 Bryson 等效允许偏差：机身角与腿角要求最严，$R$ 为软惩罚而非硬截断。*

数字控制器在每拍内将下发力矩 $\delta u_k$ 保持恒定（ZOH，图 2），连续状态在拍内按常数变易法演化：

$$
e_{k+1} = \underbrace{e^{AT_s}}_{A_d}e_k + \underbrace{\left(\int_0^{T_s}e^{A\sigma}B\,d\sigma\right)}_{B_d}\delta u_k \tag{2}
$$

![零阶保持采样演化](../../assets/figures/wheel_leg_lqr3_zoh.svg)

*图 2　零阶保持（ZOH）离散机理：控制输入整拍冻结，状态在拍内沿连续指数矩阵持续演化。*

由于轮腿的 $A$ 奇异（含双零积分根），不能直接用 $A^{-1}(A_d-I)B$，而应构造 $8\times 8$ 增广矩阵一次求矩阵指数同时提取 $(A_d, B_d)$：

$$
\exp\!\left(\begin{bmatrix}A&B\\0&0\end{bmatrix}T_s\right)
=\begin{bmatrix}A_d&B_d\\0&I_2\end{bmatrix} \tag{3}
$$

---

## 2. DARE 推导、周期敏感性与端到端算例

设最优值函数 $V(e)=e^{\mathrm T}P_d e$，对 Bellman 方程右端 $\min_{\delta u}[e^{\mathrm T}Q_de+\delta u^{\mathrm T}R_d\delta u+(A_de+B_d\delta u)^{\mathrm T}P_d(A_de+B_d\delta u)]$ 求梯度置零（$R_d+B_d^{\mathrm T}P_dB_d\succ 0$）并回代，即得最优反馈律与离散代数 Riccati 方程（DARE）：

$$
\begin{aligned}
K_d &= \left(R_d+B_d^{\mathrm T}P_dB_d\right)^{-1}B_d^{\mathrm T}P_dA_d \\
\delta u_k &= -K_d e_k \\
P_d &= A_d^{\mathrm T}P_dA_d + Q_d \\
    &\quad - A_d^{\mathrm T}P_dB_d\left(R_d+B_d^{\mathrm T}P_dB_d\right)^{-1}B_d^{\mathrm T}P_dA_d
\end{aligned} \tag{4}
$$

在 $(A_d,B_d)$ 可镇定、$(Q_d^{1/2},A_d)$ 可检测且 $R_d\succ 0$ 时，$P_d\succeq 0$ 唯一存在且闭环极点全部落入单位圆内。下表定量对比了连续增益 $K_c$ 直接套用到离散回路与真正 DARE 增益 $K_d$ 的天壤之别：

| $T_s$ | $\max\lvert K_c-K_d\rvert$ | 套用 $K_c$ 最大极点模 | DARE $K_d$ 最大极点模 | 结论 |
|---:|---:|---:|---:|---|
| 1 ms（1000 Hz） | 2.8175 | 0.998752 | 0.998752 | 极点几乎相同，但增益已差 2.82 |
| 20 ms（50 Hz） | 28.7695 | 1.880571（>1） | 0.975346（<1） | **套用 $K_c$ 直接发散** |

### 端到端数值算例与极点/裕度验收

代入第 1 篇教学参数（$T_s=1\ \mathrm{ms},\; x_d=0, u_d=0$）经式 (3) 精确离散得 $A_d(1,1)\approx 1.00011310$、$A_d(2,1)\approx 0.22620705$、$B_d(2,1)\approx -0.019719700$，解式 (4) 得（DARE 残差 $6.7\times 10^{-13}$）：

$$
\begin{aligned}
K_d &\approx \begin{bmatrix} k_w^{\mathrm T} \\ k_p^{\mathrm T} \end{bmatrix} \\
k_w &= \big[\,-50.325723,\; -8.142296,\; -11.780815, \\
    &\qquad\ -14.059375,\; -18.242661,\; -4.649377\,\big]^{\mathrm T} \\
k_p &= \big[\,13.813084,\; 1.906854,\; 1.073186, \\
    &\qquad\ 0.741066,\; -35.942516,\; -8.089034\,\big]^{\mathrm T}
\end{aligned} \tag{5}
$$

给定状态误差 $e_k=[0.01,0.10,0.02,0.03,-0.01,-0.04]^{\mathrm T}$，逐项计算得 $u_k = -K_d e_k \approx [1.606483,\; -1.055498]^{\mathrm T}\ \mathrm{N\cdot m}$（有偏置时必须加回 $u_d$）。闭环极点为 $0.873792$、$0.985517$、$0.995539$、$0.995829$、$0.998752\pm 0.001049i$（图 3）——注意 1 ms 下极点天然贴近单位圆，最大模 $0.998752$ 对应时间常数 $-T_s/\ln 0.998752 \approx 0.80\ \mathrm{s}$（慢位移模态），判断快慢必须换算时间常数。

![1 ms 离散闭环极点与单位圆](../../assets/figures/wheel_leg_lqr3_poles.svg)

*图 3　1 ms 离散闭环特征值分布（虚部放大）：六个极点全部落入单位圆内，最慢模态时间常数约 0.80 s。*

==MIMO 增益裕度取决于回路断开位置，绝不能将连续单输入 LQR 的 $(1/2, \infty)$ 裕度照搬至多输入通道==：数值扫掠本例发现，双通道同乘 $\alpha$ 时稳定区间为 $(0.243, 15.11)$，仅断开轮通道为 $(0.238, 16.68)$，仅断开髋通道为 $(0.243, 60.74)$；若存在整拍计算延迟 $u_k=-K_d e_{k-1}$，本例增广最大极点模为 $0.998753$。

---

## 3. 变腿长增益调度与虚腿 VMC 落地接口

真实轮腿起蹲越障时 $L(t)$ 变化引起 $M_0, K_{\mathrm{grav}}$ 漂移。保持 $a/L$ 比例不变在三个腿长点重解 1 ms DARE（图 4）：

| $L$ (m) | $A_{21}$ | $K_d(1,1)$ | $K_d(2,5)$ | 调度增益最大极点模 | 固定增益最大极点模 | 固定增益代价增幅 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.12 | 230.541 | -47.017 | -35.238 | 0.998805 | 0.998967 | +0.37% |
| 0.15 | 226.199 | -50.326 | -35.943 | 0.998752 | 0.998752 | 0 |
| 0.25 | 182.825 | -58.482 | -37.401 | 0.998641 | 0.997869 | +3.17% |

在此区间内固定增益虽不失稳，但 $L=0.25\ \mathrm{m}$ 时首拍轮力矩仅 $1.606\ \mathrm{N\cdot m}$（相对调度真值 $1.972\ \mathrm{N\cdot m}$ 明显欠增益），==因此变腿长调度的核心收益是全工作空间性能与力矩响应一致性==。工程上离线网格求解后，在线对 $K_d$ 全部 12 个元素按实时腿长 $L(t)$ 多项式插值（节点外严格钳位至端点，禁止多项式外推）；且必须谨记：**冻结腿长极点全稳不蕴含快速起蹲时变稳定**（反例与共同 Lyapunov 验证路线见[研究问题集 `RQ-005`](../研究问题集.md#_6-rq-005-六状态轮腿变腿长增益调度与-lqr-vmc-仲裁)）。

![轮力矩对腿角增益随等效腿长调度曲线](../../assets/figures/wheel_leg_lqr3_schedule.svg)

*图 4　轮力矩对腿角增益 $K_d(1,1)$ 随腿长的变化曲线：固定增益在伸腿位表现为明显欠增益。*

最终落地时，轴向高度环支撑力 $F_l$ 与 LQR 摆动力矩 $T_p$ 组成虚拟广义力 $w_v = [F_l,\; T_p]^{\mathrm T}$。取虚拟坐标 $y=[L,\theta]^{\mathrm T}$ 对真实关节 $q_a$ 的雅可比 $J_v = \partial y / \partial q_a$（若方向反了须换逆转置），由虚功对偶得：

$$
\tau_a = J_v^{\mathrm T}w_v = J_v^{\mathrm T}\begin{bmatrix}F_l\\T_p\end{bmatrix} \tag{6}
$$

图 5 给出在线闭环全链路：任何硬限幅触发都会使实际虚拟力方向偏离指令并伴随高度环积分饱和风险，且整条链（采样→估计→调度→LQR→映射→下发）的最坏耗时必须严格小于 $1\ \mathrm{ms}$ 方可守住 1 kHz 有效频率（若超期至 $1.3\ \mathrm{ms}$，有效频率仅约 769 Hz，须按实际保持周期重算离散与极点）。

![1 kHz 在线下发链与量测反馈闭环](../../assets/figures/wheel_leg_lqr3_deploy.svg)

*图 5　在线下发链：估计、增益调度、LQR、VMC 映射与硬限幅构成完整的 1 kHz 量测反馈闭环。*

---

## 4. 易混概念、工程红线与自测

| 误区 | 事实 |
|---|---|
| $Q$ 惩罚 $A$、$R$ 惩罚 $B$ | $Q$ 惩罚误差 $e$，$R$ 惩罚修正量 $\delta u$ |
| 欧拉离散在 1 ms 必然发散 | 本例误差仅 $3.8\times10^{-5}$ 量级；用精确 ZOH 是因离线免费且长周期下可靠 |
| 连续增益 $K_c$ 可直接烧进数字环路 | 20 ms 时极点模 1.880571 发散；数字环路一律用 DARE 的 $K_d$ |
| 离散稳定看特征值实部 | 看模长：全部 $\lvert\lambda_i\rvert<1$；快慢须换算时间常数 $-T_s/\ln\lvert\lambda_i\rvert$ |
| 增益裕度可逐通道套 $(1/2,\infty)$ | 多变量裕度取决于断开位置，三组扫掠区间各不相同 |
| 冻结腿长全稳 ⇒ 快速起蹲必稳 | 时变系统需另行验证，须限制 $\lvert\dot L\rvert$（`RQ-005`） |
| $u_k=-K_de_k$ 就是全部下发量 | 有偏置平衡时必须加回静态前馈 $u_d$ |

### 自测题

1. 为什么 $B_d$ 是积分 $\int_0^{T_s}e^{A\sigma}B\,d\sigma$ 而不是 $BT_s$？既然 1 ms 时差很小，为何仍用精确式 (3)？
2. 从 Bellman 方程出发写出 $K_d$ 与 DARE 的推导，并指出成立依赖的两个条件。
3. 闭环极点最大模 0.998752，能否说“收敛很快”？换算时间常数是多少？
4. 腿长伸到网格区间外的 0.28 m，增益应如何处理？还需要复算什么？
5. 整条下发链最坏耗时 1.3 ms，标称 1 kHz 还成立吗？

??? example "参考解析（点击展开核对）"
    1. 拍内力矩冻结但状态持续演化，输入通过 $e^{A\sigma}$ 整拍累积；增广矩阵指数式 (3) 离线零成本且可无痛处理奇异 $A$ 与更长周期。
    2. 对 $\delta u$ 求梯度置零得 $K_d$，回代消去 $e$ 得式 (4)；依赖 $R_d+B_d^T P_d B_d \succ 0$ 及 $(A_d,B_d)$ 可镇定、$(Q_d^{1/2},A_d)$ 可检测。
    3. 不能。时间常数 $-0.001/\ln 0.998752 \approx 0.80\ \mathrm{s}$，属慢位移模态；1 ms 采样下极点贴近单位圆是常态。
    4. 严格钳位在端点 $L=0.25\ \mathrm{m}$ 的增益，绝不外推多项式；同时须在钳位区重新复算冻结极点（本例 $0.998533$）与力矩裕度。
    5. 不成立，有效频率降至约 $769\ \mathrm{Hz}$；须按实际保持周期与通信延迟重新执行离散化与极点验收。

---

## 5. 核验入口与参考资料

- 双精度核验：`code/projects/test_projects_and_eng.py`（`test_wheel_leg_equilibrium_compatibility_and_lsq_residual`、`test_wheel_leg_full_model_zoh_dare_and_eigenvalues`）。
- 通用理论：[状态空间与 ZOH 离散化](../../01_数学基础/4.微分方程与动态系统/状态空间与ZOH离散化.md)、[连续 LQR 与 CARE](../../05_控制理论与算法/6.最优控制理论/连续LQR与CARE.md)、[离散 LQR 与 DARE](../../05_控制理论与算法/6.最优控制理论/离散LQR与DARE.md)。
- 后续研究：[个人研究问题集（RQ-005）](../研究问题集.md#_6-rq-005-六状态轮腿变腿长增益调度与-lqr-vmc-仲裁)、[研究前沿与跨范式融合专题](../研究前沿与跨范式融合专题.md)。
- Russ Tedrake, *Underactuated Robotics — Linear Quadratic Regulators*；Lynch & Park, *Modern Robotics*。
