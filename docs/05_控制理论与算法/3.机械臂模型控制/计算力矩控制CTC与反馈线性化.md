# 计算力矩控制 CTC 与反馈线性化

!!! abstract "本章定位"
    - **核心问题**：将误差反馈从力矩层整体抬升至加速度层并左乘质量阵 $M(q)$，利用 **计算力矩控制（Computed Torque Control, CTC）** 彻底消除 $M^{-1}(q)$ 交叉耦合与构型极点漂移，同时界定惯量失配、电机饱和与浮动基座欠驱动的适用红线。
    - **前置基础**：[PD、重力补偿与动力学前馈](PD重力补偿与动力学前馈.md)。
    - **下游去向**：[操作空间控制 OSC 与动态一致零空间](操作空间控制OSC与动态一致零空间.md)、[连续 LQR 与 CARE](../6.最优控制理论/连续LQR与CARE.md)。
    - **数值验证**：`code/control/test_control_algorithms.py`（`test_2r_pdg_and_ctc`）。

上一章的方案 B 虽然不辞辛劳地用实时状态算清了重力和科氏力，可到了闭环误差方程里依然逃不出 $\ddot e + M^{-1}(q)K_d\dot e + M^{-1}(q)K_p e = 0$ 的诅咒——1 号关节只要动一下，2 号关节就按 $-M_{12}/\det M$ 的比例寄生甩动，手臂伸直和收回时同一套增益的响应带宽能相差超过一倍。

拆解方程立刻发现病根出奇地单纯：**问题从来不在动力学偏置 $h(q,\dot q)$ 没消干净，而在于 PD 反馈没有乘上质量矩阵 $M(q)$**，导致代回物理方程左乘 $M^{-1}(q)$ 时质量矩阵消不掉。<span class="ekf-key">计算力矩控制（CTC）</span>用一记极简却深刻的架构重构彻底解决了这道死结：先把外环线性控制器算出的指令降维定义为**虚拟关节加速度 $u$**，再整体送入内环逆动力学做 $\tau = M(q)u + h(q,\dot q)$ 变换，从而把多连杆强耦合非线性对象一举化为 $n$ 个互不干涉的线性双积分器！

## 1. 反馈线性化机理：外环定加速度、内环算力矩 {: .derivation-heading }

### 1.1 双环解耦架构与 $\mathcal{O}(n)$ RNEA 落地

CTC 将复杂的非线性多刚体控制拆解为职责正交的内外两环（图 1）：
- **外环（加速度层线性控制）**：在解耦后的单位双积分器 $\ddot q = u$ 上，直接按期望误差方程 $\ddot e + K_d \dot e + K_p e = 0$（约定 $e = q_d - q$）输出虚拟加速度指令：

$$
u = \ddot q_d + K_p e + K_d \dot e
$$

- **内环（逆动力学反馈线性化）**：读入当前实测状态 $(q, \dot q)$，把虚拟加速度 $u$ 换算为物理关节力矩 $\tau = M(q)u + C(q,\dot q)\dot q + G(q)$。在工程代码里，根本无需先花 $\mathcal{O}(n^3)$ 算力拼出质量矩阵 $M(q)$ 再做矩阵乘法，只需把当前状态和虚拟加速度 $u$ 一起喂给 $\mathcal{O}(n)$ 递归牛顿—欧拉逆动力学算子即可一步出数：

$$
\boxed{\tau = \operatorname{RNEA}(q, \dot q, u)} \tag{1}
$$

![CTC 内外环：外环定加速度，内环算力矩](../../assets/figures/ctrl_ctc_inner_outer_loop.svg)

*图 1　CTC 内外环分工：外环在加速度层线性纠偏，内环借当前状态逆动力学换算力矩*

### 1.2 全局线性化验证与指数稳定证明

在模型精确（$\hat M = M,\; \hat h = h$）、无外扰且电机未饱和的理想条件下，将 $\tau = M(q)u + h(q,\dot q)$ 代入真实动力学 $M(q)\ddot q + h(q,\dot q) = \tau$，两端消去 $h(q,\dot q)$ 并左乘可逆正定矩阵 $M^{-1}(q)$，构型时变的惯量矩阵**严格对消**：

$$
\ddot q = u = \ddot q_d + K_p e + K_d \dot e \implies \boxed{\ddot e + K_d \dot e + K_p e = 0} \tag{2}
$$

与 PD+G 必须依赖含 $M(q)$ 的机械能函数不同，式 (2) 已经是一个干净的**常系数线性时不变系统**。取常矩阵二次 Lyapunov 函数 $V(e,\dot e) = \frac{1}{2}\dot e^T \dot e + \frac{1}{2}e^T K_p e$（$K_p, K_d \succ 0$），沿闭环求导得 $\dot V = -\dot e^T K_d \dot e \le 0$；结合线性系统全部特征根位于左半平面，平衡点 $(e=0, \dot e=0)$ **全局指数稳定**，收敛速率与机械臂姿态完全无关。

## 2. 加速度域极点配置、量纲陷阱与方案横向对照

选取对角增益矩阵 $K_p = \operatorname{diag}(k_{p,1},\dots,k_{p,n})$、$K_d = \operatorname{diag}(k_{d,1},\dots,k_{d,n})$，各关节完全解耦为独立二阶特征方程 $s^2 + k_{d,i} s + k_{p,i} = 0$。对照标准二阶型 $s^2 + 2\zeta_i \omega_{n,i} s + \omega_{n,i}^2 = 0$，调参只需两行闭式公式：

$$
\boxed{k_{p, i} = \omega_{n, i}^2, \qquad k_{d, i} = 2\zeta_i \omega_{n, i}} \tag{3}
$$

例如要求临界阻尼 $\zeta = 1.0$、带宽 $\omega_n = 8\ \mathrm{rad/s}$（调节时间约 $0.5\ \mathrm{s}$），直接设 $k_p = 64,\; k_d = 16$ 即可。从力矩视角看，CTC 的反馈项 $M(q)(K_p e + K_d \dot e)$ 等价于==随构型自适应缩放的刚度矩阵 $M(q)K_p$ 与阻尼矩阵 $M(q)K_d$==：机械臂伸长惯量变大时它自动加力，收回时自动减力，从而死死锁住全工作空间一致的闭环极点。

!!! warning "CTC 加速度增益与力矩 PD 增益量纲严禁混用"
    CTC 外环的 $K_p, K_d$ 处在**加速度误差域**，物理单位是 $\mathrm{s^{-2}}$ 与 $\mathrm{s^{-1}}$；而普通力矩 PD 或方案 A/B 的增益处在**力矩域**，单位是 $\mathrm{N\cdot m/rad}$ 与 $\mathrm{N\cdot m\cdot s/rad}$。两者中间隔着一层质量矩阵 $M(q)$，把力矩环的 `Kp=500` 直接抄进 CTC 外环会让等效刚度瞬间乘以 $M$（若 $M$ 偏大则带宽暴涨自激；若小腿 $M=0.05$ 则等效刚度只剩 25），务必先按 $\omega_n^2$ 换算量纲。

| 对比维度 | 方案 A（参考轨迹前馈+PD） | 方案 B（状态补偿+PD） | CTC 计算力矩控制 |
|---|---|---|---|
| 动力学计算基准 | 参考轨迹 $(q_d, \dot q_d, \ddot q_d)$ | 实时状态 $(q, \dot q)$ | 实时状态 $(q, \dot q)$ |
| 反馈最先输出的物理量 | 关节力矩修正 $\Delta\tau$ | 关节力矩修正 $\Delta\tau$ | 虚拟加速度修正 $u$ |
| 反馈是否乘 $M(q)$ | 否 | 否 | **是**（$M(q)(K_p e + K_d\dot e)$） |
| 理想闭环误差形式 | 含 $\Delta M\ddot q_d + \Delta h$ 残差 | $M(q)\ddot e + K_d\dot e + K_p e = 0$ | **$\ddot e + K_d\dot e + K_p e = 0$（全解耦）** |

## 3. 模型失配、饱和截断与惯量高估风险

CTC 完美的线性解耦完全建立在“$\hat M = M,\; \hat h = h$ 精确抵消”之上。一旦抓取未知质量物体、遭遇外部接触力 $F_{\mathrm{ext}}$ 或触及电机限幅截断 $\Delta\tau = \tau_{\mathrm{act}} - \tau_{\mathrm{cmd}}$，将控制律 $\tau_{\mathrm{cmd}} = \hat M u + \hat h$ 代回真实动力学 $M\ddot q + h = \tau_{\mathrm{cmd}} + \Delta\tau + J^T F_{\mathrm{ext}}$，全部未抵消项会统一化为等效加速度扰动残差 $d$：

$$
\begin{aligned}
d &= M^{-1}\Big[\big(\hat M - M\big)u + \big(\hat h - h\big) \\
&\qquad\qquad + J^T F_{\mathrm{ext}} + \Delta\tau\Big], \\
\boxed{\ddot e + K_d \dot e + K_p e = -d}
\end{aligned} \tag{4}
$$

图 2 在 2R 机械臂正弦跟踪误差相平面 $(e_1, \dot e_1)$ 上直观揭示了参数失配的后果：模型精确时（青绿线），相轨线从初始偏差出发无超调单调直指原点 $(0,0)$；一旦将质量参数低估 `12%`（紫色虚线），正弦运动产生的残差 $d(t)$ 便将误差困在原点附近一个无法彻底收缩的闭合振荡环中。

![CTC 误差相平面：精确模型指数收敛与 12% 惯量/偏置低估极限环对比](../../assets/figures/ctrl_ctc_mismatch_phase_plane.svg)

*图 2　CTC 误差相平面：精确模型直达原点 vs 12% 惯量低估诱发的受迫残差环*

展开残差 $d$ 中的 $(\hat M - M)u$ 项还能看清三道隐藏的实机暗礁：
1. **惯量高估 ($\hat M > M$) 直接威胁稳定性**：因为 $u$ 里包含了反馈项 $K_p e + K_d\dot e$，展开后真实闭环等效刚度阵变为 $M^{-1}\hat M K_p$。如果机器人刚放掉重物而控制器忘了更新负载质量（严重高估 $\hat M$），等效带宽会被成倍抬高，在通讯延迟与柔性谐振下瞬间触发高频自激振荡。
2. **常值重力误差留下稳态偏移**：未知静态负载 $d_0$ 产生常值静差 $e_* = -K_p^{-1}d_0$，可在外环小心加入带抗饱和的加速度级积分（构成加速度 PID：$u = \ddot q_d + K_p e + K_d \dot e + K_i \int e\,dt$）。
3. **饱和截断摧毁解耦假设**：只要有一台电机顶到电流上限（$\Delta\tau \ne 0$），截断误差就会通过 $M^{-1}$ 重新把耦合甩回所有关节；必须保证规划轨迹在硬件扭矩包络内，或升级到受约束 QP/MPC。

## 4. 2R 直角构型手算验算与 LQR / MPC 接口

沿用上一章同一平面 2R 刚体模型（$L_1=0.5\ \mathrm{m},\; L_2=0.4\ \mathrm{m},\; m_1=2\ \mathrm{kg},\; m_2=1\ \mathrm{kg}$，均质细杆），在直角静止姿态 $q = [0, \pi/2]^T$ 下：

$$
\begin{aligned}
M(q) &= \begin{bmatrix} 0.47 & 0.0533333 \\ 0.0533333 & 0.0533333 \end{bmatrix}, \\
M^{-1}(q) &= \begin{bmatrix} 2.4 & -2.4 \\ -2.4 & 21.15 \end{bmatrix}
\end{aligned}
$$

设定关节 1 单轴误差 $e = [0.1, 0]^T\ \mathrm{rad},\; \dot e = 0,\; \ddot q_d = 0$（已补偿 $h$）：
- **力矩 PD（$K_p = 10 I\ \mathrm{N\cdot m/rad}$）**：净力矩 $\tau_{\mathrm{net}} = [1, 0]^T\ \mathrm{N\cdot m}$，经过 $M^{-1}$ 后得到 $\ddot q_{\mathrm{PD}} = [2.4,\; -2.4]^T\ \mathrm{rad/s^2}$——关节 2 在无任何误差时被迫反向加速 $-2.4\ \mathrm{rad/s^2}$；
- **加速度 CTC（$K_p = 10 I\ \mathrm{s^{-2}}$）**：先算期望加速度 $u = 10 e = [1, 0]^T\ \mathrm{rad/s^2}$，再左乘 $M(q)$ 得净驱动力矩与真实加速度：

$$
\begin{aligned}
\tau_{\mathrm{CTC,net}} &= M\begin{bmatrix} 1 \\ 0 \end{bmatrix} = \begin{bmatrix} 0.47 \\ 0.0533333 \end{bmatrix}\ \mathrm{N\cdot m}, \\
\ddot q_{\mathrm{CTC}} &= M^{-1}\tau_{\mathrm{CTC,net}} = \begin{bmatrix} 1 \\ 0 \end{bmatrix}\ \mathrm{rad/s^2}
\end{aligned}
$$

图 3 把两套加速度按同一比例尺并排对比：CTC 之所以能把关节 2 加速度精准按死在 $0.00\ \mathrm{rad/s^2}$，靠的正是通过非对角项 $M_{21}$ 提前在关节 2 上主动输出 $0.0533\ \mathrm{N\cdot m}$ 的抵消力矩，把关节 1 加速传递过来的惯性反力矩当场吞掉。

![平面 2R 直角构型单轴误差激励：方案 B 惯性耦合与 CTC 精确解耦对比](../../assets/figures/ctrl_2r_scheme_b_vs_ctc_coupling.svg)

*图 3　2R 直角构型单轴误差激励对照：力矩 PD 引发关节 2 甩动，CTC 主动出力抵消耦合*

完成内环反馈线性化 $\ddot q = u$ 后，外环可直接无缝对接最优控制：令虚拟加速度修正 $v = u - \ddot q_d$，状态取 $x = [e^T, \dot e^T]^T$（在 $e = q_d - q$ 约定下 $\ddot e = -v$，故状态矩阵 $B = [0;\; -I]$），调用[连续 LQR 与 CARE](../6.最优控制理论/连续LQR与CARE.md)解出增益 $K$ 令 $v = -Kx$ 再喂入 RNEA 即可。但若要接入带硬限幅的 MPC，务必注意原始电机矩形盒约束 $\tau_{\min} \le \tau \le \tau_{\max}$ 映射到加速度空间后已变形为随构型时变的线性多面体约束 $\tau_{\min} - h \le M(q)u \le \tau_{\max} - h$。

## 5. Lie 导数视角与浮动基座适用边界

在更一般的非线性控制理论中，CTC 只是控制仿射系统 $\dot x = f_0(x) + g(x)u$ **输入—输出反馈线性化**在相对阶 $r = 2$ 机械系统上的特例。沿输出 $y = h(x)$ 求时间导数：一阶导 $\dot y = L_{f_0}h(x) + L_g h(x)u$ 对位置输出通常满足 $L_g h \equiv 0$，继续求二阶导得 $\ddot y = L_{f_0}^2 h(x) + L_g L_{f_0} h(x) u$。只要解耦矩阵 $L_g L_{f_0} h(x)$ 非奇异可逆即可反演线性化，但同时必须核查被隐藏的 **内部零动态（Zero Dynamics）** 是否稳定——对倒立摆强行把小车位置输出线性化，小车走得再准，摆杆依然会倒下。

更重要的是，CTC 依赖于**全驱动、无单边约束的固定基座**假设。一旦遇到四足、双足或人形机器人，广义动力学方程变成：

$$
M(q)\dot\nu + h(q,\nu) = S^T \tau + J_c^T F_c
$$

机身 6 自由度欠驱动（$S^T \in \mathbb{R}^{(6+n_a)\times n_a}$ 不满秩），必须依靠满足单边非负（$F_{c,z} \ge 0$）与库仑摩擦锥约束的地面接触力 $F_c$ 协同驱动，因此**严禁直接把 $\tau = M u + h$ 套用在浮动基座机器人上**，必须转交第 8 分目录的[全身控制 WBC 与 HQP](../8.全身控制WBC/全身控制WBC与HQP.md)。

而回到全驱动机械臂本身，CTC 解决了“关节空间”解耦之后，紧接着的下一关就是把这套反馈线性化能力直接搬到机械臂末端的笛卡尔任务空间中——即下一章的[操作空间控制 OSC 与动态一致零空间](操作空间控制OSC与动态一致零空间.md)。

## 6. 易混概念与工程红线

| 易混点 / 红线 | 常见错误理解 | 严格结论与工程处理 |
|---|---|---|
| RNEA 算子 vs CTC 控制器 | 误以为只要调用了 `RNEA` 就是 CTC | RNEA 只是求值算法；必须在外部先构造加速度指令 $u = \ddot q_d + K_p e + K_d\dot e$ 再调用 RNEA |
| 加速度域增益 vs 力矩域增益 | 把力矩环调好的 $(K_p, K_d)$ 直接填进 CTC | 单位分别为 $\mathrm{s^{-2}}, \mathrm{s^{-1}}$（即 $\omega_n^2, 2\zeta\omega_n$），隔着惯量矩阵 $M(q)$，混用必崩 |
| 惯量高估风险 | 认为惯量估计偏大一点只会反应慢一点 | 高估 $\hat M > M$ 会直接把闭环等效刚度抬高成 $M^{-1}\hat M K_p$，极易诱发高频振颤 |

## 7. 自测题

1. 为什么 CTC 中的对角增益 $K_p = \omega_n^2 I$ 单位是 $\mathrm{s^{-2}}$ 而不是 $\mathrm{N\cdot m/rad}$？从等效关节刚度视角看，$M(q)K_p$ 相比固定力矩 PD 产生了什么自适应效果？
2. 存在惯量失配 $\hat M - M$、外力 $F_{\mathrm{ext}}$ 与饱和截断 $\Delta\tau$ 时，CTC 的闭环误差方程是什么？为什么把未知负载卸载后忘记调小模型里的 $\hat M$，反而可能让机械臂高频剧烈抖动？
3. 在 2R 直角算例中，仅要求关节 1 以 $1\ \mathrm{rad/s^2}$ 加速而关节 2 保持静止（$\ddot q_2 = 0$），为什么关节 2 必须主动输出 $0.0533\ \mathrm{N\cdot m}$ 的力矩？
4. 为什么不能把 $\tau = M(q)u + h(q,\dot q)$ 直接用于四足机器人？

??? example "参考解析"
    1. 因为 CTC 外环将 $K_p e + K_d\dot e$ 与参考加速度 $\ddot q_d$ 相加生成虚拟加速度 $u$，故单位必为 $\mathrm{s^{-2}}$ 与 $\mathrm{s^{-1}}$。再经内环左乘 $M(q)$ 后，折算到力矩层的刚度矩阵成为随构型实时自适应缩放的 $M(q)K_p$，从而保证全工作空间维持一致的自然频率与阻尼比。
    2. 误差方程为 $\ddot e + K_d\dot e + K_p e = -M^{-1}[(\hat M - M)u + (\hat h - h) + J^T F_{\mathrm{ext}} + \Delta\tau]$。卸掉重物后 $\hat M > M$，展开 $u$ 中的反馈项使实际等效刚度变成 $M^{-1}\hat M K_p > K_p$，等于被动拉高了闭环带宽，在采样延迟和柔性模态下极易激发自激振荡。
    3. 期望加速度向量 $[1, 0]^T$ 乘以含非对角耦合元 $M_{21} = 0.0533333$ 的质量阵给出 $\tau_2 = 0.0533333\ \mathrm{N\cdot m}$——关节 2 必须出这部分力矩去精准抵消关节 1 加速传导过来的惯性反作用力矩，否则就会甩起来。
    4. 四足机器人属于浮动基座欠驱动系统（机身 6 个自由度无直驱电机），其动力学依赖受单边非负 $F_{c,z} \ge 0$ 与摩擦锥约束的地面接触力 $J_c^T F_c$ 联合产生加速度，无法通过全驱动直接求逆满足，必须采用 WBC/HQP 求解约束 QP。

## 8. 参考资料

- Hassan K. Khalil, *Nonlinear Systems*（反馈线性化与零动态稳定性）
- Jean-Jacques E. Slotine, Weiping Li, *Applied Nonlinear Control*（计算力矩控制）
- Bruno Siciliano et al., *Robotics: Modelling, Planning and Control*（机械臂动力学线性化）
