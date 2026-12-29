# 全身控制 WBC 与分层优化 HQP

!!! abstract "本章定位"
    - **核心问题**：在当前瞬时控制帧内，如何把多刚体全身动力学、无滑移支撑约束、单边摩擦锥与电机硬力矩上限全部封装为物理硬可行域，并通过 **加权二次规划（Weighted QP）或严格字典序分层优化（HQP / `HoQp`）** 协调冲突任务，反演出物理自洽的关节力矩 $\tau^*$。
    - **前置基础**：[操作空间控制 OSC 与动态一致零空间](../3.机械臂模型控制/操作空间控制OSC与动态一致零空间.md)、[虚拟模型控制 VMC 与足力分配](../5.足式虚拟模型与足力分配/虚拟模型控制VMC与足力分配.md)、[凸模型预测控制 Convex MPC](../7.模型预测控制/Convex_MPC.md)、[浮动基座全身动力学](../../02_运动学与动力学/5.浮动基座与接触动力学/浮动基座全身动力学.md)、[标准 QP 与 KKT 条件](../../03_数值优化与求解器/2.凸优化与二次规划/标准QP与KKT条件.md)。
    - **下游去向**：[MPC 与 WBC 耦合架构及 OCS2 工程落地](MPC与WBC耦合架构及OCS2.md)。
    - **数值验证**：`code/control/test_control_algorithms.py`（`test_wbc_hqp_2r_and_quadruped`）。

站在[操作空间控制 OSC](../3.机械臂模型控制/操作空间控制OSC与动态一致零空间.md)与高层 MPC 的交汇处，机器人控制恰好留下了两道彼此互补的缺口：OSC 的动态一致零空间能完美隔离无约束次任务，却对电机电流天花板、关节限位和地面单边支撑束手无策——只要对无约束解做一把简单的后置截断 `clip()`，主任务等式瞬间崩塌；而另一边，高层 Convex MPC 与 NMPC 辛苦规划出的只是质心动量或足底地面反力，它们既没把沉重的大腿连杆惯量算进去，也没算出每个电机到底该出几牛米力矩。

<span class="ekf-key">全身控制（Whole-Body Control, WBC）</span>正是坐落在底层执行器门前（`500–1000 Hz`）的最后一道瞬时动力学仲裁官：它拒绝先求无约束解再做裁剪，而是先用刚体力学与硬件极限圈出一块严丝合缝的**物理硬可行域**，再在可行域内部通过单层加权或严格分层二次规划协调相互冲突的控制目标。

## 1. 为什么非得在可行域里做优化？一个速度级反例

用直角 2R 臂的一维任务反例即可一眼刺穿“零空间投影 + 后置裁剪”的致命缺陷：设主任务 $J_1 = [-0.4, -0.4],\; V_1 = 0.4$（要求 $\dot q_1 + \dot q_2 = -1$），次任务 $J_2 = [1, 0],\; V_2 = 0.2$。解析零空间公式 $\dot q = J_1^\dagger V_1 + N_1(J_2 N_1)^\dagger(V_2 - J_2 J_1^\dagger V_1)$ 算出无约束精准解 $\dot q = [0.2,\; -1.2]^T\ \mathrm{rad/s}$。如果电机转速硬极限是 $|\dot q_i| \le 1\ \mathrm{rad/s}$，直接截断会得到 $[0.2,\; -1.0]^T$——看似守住了速度边界，却瞬间打破了主任务等式（$0.2 - 1.0 = -0.8 \neq -1$）。

改写为在硬可行域内求解约束 QP（$\min \frac{1}{2}(\dot q_1 - 0.2)^2$ s.t. $\dot q_1 + \dot q_2 = -1,\; |\dot q_1|\le 1,\; |\dot q_2|\le 1$），消去 $\dot q_2$ 得可行段 $-1 \le \dot q_1 \le 0$，唯一边界最优解落在 $\dot q^* = [0,\; -1]^T$——它在**绝对不触碰硬界、绝对不牺牲主任务**的前提下把次任务逼近到极限。

文献中常混淆的五个概念按抽象层级厘清如下：

| 概念 | 所属抽象层级 | 核心职责边界 |
|---|---|---|
| **VMC** | 简化虚拟力映射 | 任务空间虚拟弹簧—阻尼经 $J^T$ 映射（可配 Grasp QP），不含全身 $M(q)$ 与 $\dot J\dot q$ |
| **OSC** | 无约束任务动力学解耦 | 显式计入操作空间惯量 $\Lambda(q)$ 与 $\eta$，配动态一致零空间，无不等式处理 |
| **TSID** | 加速度级逆动力学 QP | 在加速度层把任务与动力学约束写为凸 QP（可视作 WBC 的核心数学引擎之一） |
| **WBC** | 瞬时全身协调框架 | 联合全机动力学、接触/摩擦锥与电机限幅统筹多任务与力矩反演 |
| **QP / HQP** | 底层优化数学形式 | 单层加权二次规划（Weighted QP）vs 严格字典序分层二次规划（HQP） |

对任意线性最小二乘任务 $B_i z \approx b_i$（权重 $W_i \succeq 0$），展开 $\frac{1}{2}\sum_i (B_i z - b_i)^T W_i (B_i z - b_i)$ 即直出标准 QP 目标阵 $H = \sum_i B_i^T W_i B_i$ 与 $g = -\sum_i B_i^T W_i b_i$。

## 2. 固定基座 WBC 入门与 2R 触界主动退让

在步入 42 维浮动基座之前，先拿固定基座机械臂打磨装配骨架。取联合决策向量 $z = [\ddot q^T,\; \tau^T,\; \lambda_c^T]^T$（向外法向 $n_o = -n$，接触雅可比 $J_c = n_o^T J_v$，压力幅值 $\lambda_c \ge 0$），联立全身动力学与持续接触零加速度约束为硬等式：

$$
\begin{bmatrix} M & -I & -J_c^T \\ J_c & 0 & 0 \end{bmatrix} z = \begin{bmatrix} -h \\ -\dot J_c \dot q \end{bmatrix}
$$

硬不等式纳入关节力矩界 $\tau_{\min} \le \tau \le \tau_{\max}$、单边压力 $\lambda_c \ge 0$（三维接触加内切摩擦棱锥 $|f_{t1}|+|f_{t2}| \le \mu f_n$）以及控制周期 $T_s$ 下的一步速度与位置预测界：

$$
\begin{aligned}
\frac{\dot q_{\min} - \dot q_k}{T_s} &\le \ddot q_k \le \frac{\dot q_{\max} - \dot q_k}{T_s}, \\
\frac{2(q_{\min} - q_k - \dot q_k T_s)}{T_s^2} &\le \ddot q_k \le \frac{2(q_{\max} - q_k - \dot q_k T_s)}{T_s^2}
\end{aligned}
$$

**2R 打磨手臂受限算例**：沿用直角静止 2R 臂（$M = \begin{bsmallmatrix} 0.47 & 4/75 \\ 4/75 & 4/75 \end{bsmallmatrix},\; h = [9.81, 0]^T$），末端紧贴上方刚性面（$n_o = [0, -1]^T \implies J_c = [-0.5, 0]$）。优先保证法向压力 $\lambda_c = 5\ \mathrm{N}$，其次追踪切向加速 $a_x^* = 2\ \mathrm{m/s^2}$：
- 无力矩限幅时：接触等式迫使 $\ddot q_1 = 0$，切向任务 $-0.4\ddot q_2 = 2 \implies \ddot q_2 = -5\ \mathrm{rad/s^2}$，需力矩 $\tau = [12.0433,\; -0.2667]^T\ \mathrm{N\cdot m}$；
- 施加真实硬件限幅 $|\tau_2| \le 0.2\ \mathrm{N\cdot m}$：由第二行动力学 $\tau_2 = \frac{4}{75}\ddot q_2$ 立刻导出 $|\ddot q_2| \le 3.75\ \mathrm{rad/s^2}$。在严保 $\lambda_c = 5\ \mathrm{N}$ 下最小化切向残差 $\frac{1}{2}(-0.4\ddot q_2 - 2)^2$，唯一最优解为：

$$
\boxed{
\begin{aligned}
\ddot q^* &= [0,\; -3.75]^T\ \mathrm{rad/s^2}, \\
a_x^* &= 1.5\ \mathrm{m/s^2}, \\
\tau^* &= [12.11,\; -0.2000]^T\ \mathrm{N\cdot m}
\end{aligned}
}
$$

图 1 将速度级硬盒反例（左）与打磨臂触界退让（右）并排对比：一旦关节 2 撞上力矩墙，受限 WBC 绝不牺牲法向压力，而是主动将切向加速度由 $2.0$ 柔和退让至 $1.5\ \mathrm{m/s^2}$，精确停在安全边界上。

![2R 速度级硬盒最优与打磨手臂力矩触界主动退让](../../assets/figures/ctrl_wbc_2r_feasible_retreat.svg)

*图 1　2R 速度级反例可行域最优解（左）与打磨手臂触及 $|\tau_2| \le 0.2\ \mathrm{N\cdot m}$ 时的主动作业退让（右）*

## 3. 42 维浮动基座四足 WBC 与三模式数值对比 {: .derivation-heading }

推广至 12 自由度浮动基座四足机器人时，系统多了 6 维无直接电机的机身位姿——全机身线角加速度完全依靠地面反力经 $J_{\mathrm{contact}}^T F_c$ 间接驱动。定义当前瞬时帧的 **42 维联合决策向量**：

$$
\boxed{\xi = [\ddot q^T,\; F_c^T,\; \tau^T]^T \in \mathbb{R}^{42}} \tag{1}
$$

对应 18 维广义加速度 $\ddot q$（6 基座 + 12 关节）、12 维四足地面反力 $F_c$ 与 12 维电机力矩 $\tau$。硬可行域 $\mathcal{C} = \{\xi \mid l \le A_s \xi \le r\}$ 由四层约束围成：
**约束层 1｜18 行浮动基座全身动力学等式**（驱动选择阵 $S_a = [0_{12\times 6},\; I_{12}]$，前 6 行不含 $\tau$）：

$$
\boxed{\big[M \quad -J_{\mathrm{contact}}^T \quad -S_a^T\big]\xi = -h} \tag{2}
$$

**约束层 2｜接触运动学与摆动隔离**：支撑足零加速度 $[J_{\mathrm{st}},\; 0,\; 0]\xi = -\dot J_{\mathrm{st}}\dot q$，摆动足 $F_{\mathrm{sw}} = 0$；

**约束层 3｜单边支撑与摩擦棱锥 + 电机极限**：$F_{i,z} \ge 0,\; |F_{i,x}|, |F_{i,y}| \le \mu_f F_{i,z},\; |\tau| \le \tau_{\max}$；

**约束层 4｜一步关节速度/位置预测界**（按第 2 节式展开可选加入）。

在可行域内，典型的三大软任务矩阵为（注意任务加速度目标 $a^* = \ddot s_{\mathrm{ref}} + K_p e_s + K_d \dot e_s$ 中 $K_p, K_d$ 处于加速度域，姿态误差须用 $SO(3)$ 对数映射）：

| 软任务 | 维度 | 任务矩阵 $L_i$ | 期望右端 $b_i$ |
|---|---:|---|---|
| **机身加速度追踪** | 6 | $[I_6,\; 0_{6\times 12},\; 0_{6\times 12},\; 0_{6\times 12}]$ | $\ddot q_b^d$（由上层 CMM 求导反解） |
| **摆动腿加速度追踪** | $3 n_{\mathrm{sw}}$ | $[J_{\mathrm{sw}},\; 0,\; 0]$ | $a_{\mathrm{sw}}^d - \dot J_{\mathrm{sw}}\dot q$ |
| **接触力参考追踪** | 12 | $[0_{12\times 18},\; I_{12},\; 0_{12\times 12}]$ | $F_c^d$（来自上层 MPC / NMPC） |

**一维垂直伸缩腿四足三模式对比**：考虑机身 $3\ \mathrm{kg}$、伸缩腿 $1\ \mathrm{kg}$、$q = [z, l]^T$、$g = 10\ \mathrm{m/s^2}$、推力 $t$。由支撑接地等式将 4 维变量 $\xi = [a_z, a_l, F, t]^T$ 消元为单自由度可行线：$a_l = a_z = a,\; F = 40 + 3a,\; t = 30 + 3a$。设两个冲突任务：机身期望加速 $a_z \approx 1\ \mathrm{m/s^2}$（需 $F = 43\ \mathrm{N}$），同时接触力希望追踪 $F \approx 40\ \mathrm{N}$。如图 2 左栏所示，三种模式的解截然不同：
- **模式一（无硬界 Weighted QP）**：等权最小化 $\frac{1}{2}(a-1)^2 + \frac{1}{2}(3a)^2$ 得折中解 $a = 0.10\ \mathrm{m/s^2},\; F = 40.30\ \mathrm{N},\; t = 30.30\ \mathrm{N}$；
- **模式二（加硬界 $0 \le t \le 30.15\ \mathrm{N}$）**：可行段收紧为 $-10 \le a \le 0.05$，最优点触边界 $a^* = 0.05\ \mathrm{m/s^2},\; F^* = 40.15\ \mathrm{N},\; t^* = 30.15\ \mathrm{N}$（KKT 乘子 $\eta = 1/6 \ge 0$）；
- **模式三（严格字典序 HQP，机身加速第一优先）**：无界时第一级直达 $a^{(1)} = 1.00\ \mathrm{m/s^2}$（$F=43\ \mathrm{N}, t=33\ \mathrm{N}$）；有界时第一级守住边界最优 $a^{(1)} = 0.05\ \mathrm{m/s^2}$，第二级绝对禁止修改该结果。

![一维垂直四足 WBC 三模式数值对比与带硬盒约束 HQP 几何投影](../../assets/figures/ctrl_wbc_hqp_priority_nullspace.svg)

*图 2　一维垂直四足三模式数值对比（左）与带硬盒约束的字典序 HQP 几何投影（右）*

## 4. 严格优先级机理：为何不能靠拉大权重替代 HQP？ {: .derivation-heading }

看到“加权折中”与“严格分层”的差异，很容易产生一个侥幸念头：把 Weighted QP 里高优先级任务的权重 $w_1$ 调大一百万倍，不就近似等价于 HQP 了吗？这是数值优化里的经典误区。

对标量冲突任务 $w_1(u - 1)^2 + w_2(u + 1)^2$，最优解 $u^* = \frac{w_1 - w_2}{w_1 + w_2}$。即便取 $w_1 : w_2 = 100 : 1$，主任务仍有接近 $2\%$ 的误差泄漏（$0.9802$）；若强行拉大至 $10^8 : 1$，不仅理论泄漏永不为零，更会把 Hessian 矩阵条件数 $\kappa(H)$ 推向双精度浮点极限，使主动集求解器频繁误判甚至发散崩溃。

### 4.1 递归零空间投影（等式层）

对 $k$ 级线性等式任务 $\{J_i x \approx b_i\}_{i=1}^k$（$x^{(0)}=0,\; N_0=I$），把第 $i$ 级修正严格锁死在前 $i-1$ 级的共同零空间内（$\Delta x_i = N_{i-1} v_i$），即得经典递归零空间更新律：

$$
\boxed{
\begin{aligned}
x^{(i)} &= x^{(i-1)} + N_{i-1}(J_i N_{i-1})^\dagger\big(b_i - J_i x^{(i-1)}\big) \\
N_i &= N_{i-1} - (J_i N_{i-1})^\dagger J_i N_{i-1}
\end{aligned}
} \tag{3}
$$

由于 $\operatorname{range}((J_i N_{i-1})^\dagger) \subseteq \operatorname{range}(N_{i-1})$，对所有历史高级任务 $j < i$ 严格成立 $J_j \Delta x_i = 0$（绝对零泄漏）。在 3 维算例（$J_1=[1,-1,0], b_1=0;\; J_2=[1,0,0], b_2=2;\; J_3=[1,0,-1], b_3=1$）中，逐级无泄漏算出 $x^{(1)} = 0 \to x^{(2)} = [2,2,0]^T \to x^{(3)} = [2,2,1]^T$ 且 $N_3 = 0$（见 `test_wbc_hqp_2r_and_quadruped`）。

### 4.2 带硬不等式约束的 HQP 与 `HoQp` 传递律

将零空间递归搬进物理硬可行域 $\mathcal{C} = \{\xi \mid l \le A_s \xi \le r\}$：第 1 级解出 $\xi^{(1)} = \arg\min_{\xi \in \mathcal{C}} \|L_1 \xi - b_1\|^2$；第 2 级==绝不是强迫可能不可行的原始目标 $L_1 \xi = b_1$，而是保护第 1 级已取得的实际最优输出 $L_1 \xi^{(1)}$==，经零空间参数化 $\xi = \xi^{(1)} + N_1 v$ 降维求解（图 2 右栏展示的 $(1.5, 2.5)$ 即是此机制）。

在工业级分层主动集求解器 **`HoQp`** 中，每层不等式任务带松弛变量 $C_k \xi \le d_k + w_k$ 并极小化 $\frac{1}{2}\|w_k\|_2^2$。由 KKT 互补松弛条件自动给出两条传递律（图 3 左栏）：
- **紧/越界约束（$w_{j,i}^* > 0$）**：其对偶乘子必为正，表明已顶死最优边界，在所有后续低层级中**冻结为硬等式 $C_{j,i}\xi = d_{j,i} + w_{j,i}^*$**，绝不允许低层任务把上级结果顶退一步；
- **松边界约束（$w_{j,i}^* = 0$）**：保留为不等式继续下传，留出自由空间供低优先级任务寻优。

![HoQp 紧松边界传递律与 Pinocchio 零堆分配实时装配流水线](../../assets/figures/ctrl_wbc_hoqp_realtime_pipeline.svg)

*图 3　`HoQp` 紧松边界传递律（左）与 Pinocchio 零堆分配实时装配流水线（右）*

## 5. 500–1000 Hz 实时装配流水线与工程防护

要让 42 维 WBC 稳稳跑进 `1–2 ms` 硬实时线程（见图 3 右栏），必须把三类退化防护与零堆分配（Zero-Heap Allocation）流水线固化成规范：
1. **触地权重斜坡（Weight Ramping）**：足端着地与离地瞬间严禁在 $0 \leftrightarrow 1$ 间硬阶跃切换权重，须叠加 $15\text{–}25\ \mathrm{ms}$ 的平滑斜坡因子 $\alpha(t) \in [0, 1]$ 防止力矩爆震；
2. **奇异构型自适应阻尼伪逆（DLS）**：腿接近伸直 $\sigma_{\min} < \epsilon$ 时注入平滑阻尼 $\lambda_d^2 = \lambda_{\max}^2(1 - (\sigma_{\min}/\epsilon)^2)$ 防止伪逆指令发散；
3. **量纲归一化与 Pinocchio 四步免分配装配**：构建任务矩阵前先用 $1/(mg)$ 对足力归一化并加微正则 $\varepsilon I$；每拍严格按以下固定顺序就地覆盖预分配矩阵缓冲：
   - 调用 `computeAllTerms` 与 `forwardKinematics(..., zero_a)` 更新 $M$ 与 $h$；
   - 在 `LOCAL_WORLD_ALIGNED` 下读取雅可比 $J_f$ 与 $\ddot q = 0$ 时的经典空间加速度直接获得 $\dot J_f \dot q$（省去昂贵的三阶雅可比张量）；
   - 原地填充预分配的 $(H, g, A_s, l, r)$；
   - 接触模式未变时调用 `qpOASES::hotstart()` 复用上一帧主动集（`2–5` 步即收敛，耗时 `< 200 μs`）；若求解报错则瞬间切入低刚度高阻尼安全降级态。

## 6. 易混概念与工程红线

| 易混点 / 红线 | 常见错误做法 | 严格结论与工程处理 |
|---|---|---|
| 任务空间 PD 与关节 PD | 把 WBC 软任务里的 $K_p, K_d$ 当成力矩增益 | WBC 任务中输出的是期望加速度 $a^*$（单位 $\mathrm{m/s^2}$），不是电机力矩 |
| 残差权重与二次权重 | 把残差行乘 $100$ 以为二次代价放大 100 倍 | $H = L^T L$ 使平方权重放大 $w_i^2 = 10000$ 倍，跨度过大极易撕裂条件数 |
| HQP 保护目标 | 在第 2 级强迫满足原始目标 $L_1 \xi = b_1$ | 当 $b_1$ 超出硬边界时强迫等式直接无解；必须保护第 1 级实际最优输出 $L_1 \xi^{(1)}$ |
| 求解失败后置处理 | QP 报不可行或超时仍下发上一帧大力矩 | 陈旧动态力矩加速倾覆，必须立刻触发安全降级与阻尼保护 |

## 7. 自测题

1. 在 2R 速度级反例和 2R 打磨手臂力矩算例中，为什么绝对不能先求无约束解析解再对越界通道做后置截断 `clip()`？
2. 在 42 维四足动力学等式 $[M,\; -J_{\mathrm{contact}}^T,\; -S_a^T]\xi = -h$ 中，前 6 行和后 12 行的物理约束机理有何本质不同？
3. 为什么把 Weighted QP 里第一任务的权重设到 $10^8$ 倍也无法真正替代严格字典序 HQP？
4. 在 `HoQp` 多层不等式求解中，某约束在第 1 层解出正松弛量 $w_{1,i}^* > 0$，传入第 2 层时该如何处理？

??? example "参考解析"
    1. 后置截断仅单独压低越界关节分量，却没按系统耦合关系同步调整其余自由度，结果必然破坏主任务等式（如 $\dot q_1 + \dot q_2 = -1$）或法向接触平衡；约束 QP 则在可行域内重新调度各自由度，以低优先级任务的可控退让严格守住硬边界与高优先级目标。
    2. 前 6 行对应无直接驱动电机的浮动基座（$S_a^T$ 前 6 行全零），基座加速度只能通过足底反力 $J_{\mathrm{contact}}^T F_c$ 产生；后 12 行对应驱动关节，直接关联关节电机力矩 $\tau$。
    3. 一是有限权重比下的加权平均永远存在非零误差泄漏（如 $100:1$ 仍有近 2% 泄漏）；二是 $10^8$ 的巨大权重跨度会使 Hessian 条件数突破双精度极限，造成主动集振荡或崩溃。
    4. 由 KKT 互补松弛条件可知，出现正松弛量的约束必然对应紧贴边界的严格正乘子；传入第 2 层时必须将该不等式冻结为硬等式 $C_{1,i}\xi = d_{1,i} + w_{1,i}^*$，以严防低层优化破坏第 1 层的最优成果。

## 8. 参考资料

- Alexander Herzog et al., "A Hierarchical Approach to Whole-Body Control", *Autonomous Robots*, 2016（`HoQp` 字典序分层 WBC）
- Oscar E. Ramos et al., "Whole-Body Motion Integrating the Capture Point in the Operational Space Inverse Dynamics Control", *IEEE/RSJ IROS*, 2011（TSID）
- Luis Sentis, Oussama Khatib, *Synthesis of Whole-Body Behaviors through Hierarchical Control of Behavioral Primitives*, *IEEE-RAS Humanoids*, 2005
