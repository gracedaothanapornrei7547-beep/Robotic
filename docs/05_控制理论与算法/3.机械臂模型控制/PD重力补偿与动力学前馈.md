# PD、重力补偿与动力学前馈

!!! abstract "本章定位"
    - **核心问题**：在全驱动多连杆刚体动力学下，沿“纯 PD 垂坠静差 $\to$ PD+G 能量镇定 $\to$ 参考轨迹/实时状态动力学前馈”逐层消去重力与非线性偏置，并精准定位力矩层反馈因遗留 $M^{-1}(q)$ 而产生的多轴惯性耦合与极点漂移瓶颈。
    - **前置基础**：[串级、并联、多变量解耦与控制谱系](../2.经典控制与前馈/串级并联多变量解耦与控制谱系.md)、[拉格朗日动力学](../../02_运动学与动力学/4.刚体动力学与递归算法/拉格朗日动力学.md)。
    - **下游去向**：[计算力矩控制 CTC 与反馈线性化](计算力矩控制CTC与反馈线性化.md)（借加速度层反馈彻底消去 $M^{-1}(q)$）。
    - **数值验证**：`code/control/test_control_algorithms.py`（`test_2r_pdg_and_ctc`）。

把单关节上调得极稳定的独立 PD 控制器直接搬到多连杆准直驱机械臂上，工程师往往立刻迎来两个尴尬的物理现象：让机械臂水平悬停时，大臂总会无力地下垂十来度，死活停不到零位；更离谱的是，一旦加快运动速度，明明只给 1 号肩关节下了一个微小的纠偏指令，2 号肘关节却自己猛地向反方向甩了一把！

这种“下垂”和“串轴乱甩”不是电机坏了，也不是参数没拧到位，而是多刚体动力学的两重本质在作祟：无处不在的**构型依赖重力矩 $G(q)$**，以及满阵耦合的**惯量逆矩阵 $M^{-1}(q)$**。本章沿着“逐层剥离动力学负担”的路线，先用机械能 Lyapunov 方法证明加上重力补偿的 PD+G 如何在不线性化的前提下实现定姿全局渐近稳定，再对比两类动力学前馈方案在高速跟踪时的性能边界，看清力矩层反馈的最终天花板。

## 1. 全驱动刚体动力学的控制仿射透视

对于无外部接触力、驱动器个数等于独立关节自由度数 $n$ 的固定基座刚体机械臂，欧拉—拉格朗日动力学方程为：

$$
\boxed{M(q)\ddot q + C(q, \dot q)\dot q + G(q) = \tau + d_\tau} \tag{1}
$$

其中质量矩阵 $M(q) \in \mathbb{R}^{n\times n}$ 对称正定且上下界有界（$\lambda_{\min} I \preceq M(q) \preceq \lambda_{\max} I$），非对角元刻画相邻连杆加速度引发的惯性反作用力矩；$C(q, \dot q)\dot q$ 为与速度呈二次关系的科氏/离心力项（常与重力项合并记为非线性偏置 $h(q, \dot q) = C(q,\dot q)\dot q + G(q)$）；$G(q)$ 为仅依赖姿态的广义重力矩；$d_\tau$ 汇总关节摩擦与未建模外载扰动。

两侧左乘 $M^{-1}(q)$ 显式解出广义加速度，立刻暴露出多连杆机械臂控制的两大根源难题：

$$
\ddot q = \underbrace{-M^{-1}(q)\big(C(q,\dot q)\dot q + G(q)\big)}_{a(q,\dot q)} + \underbrace{M^{-1}(q)}_{b(q)} \tau + M^{-1}(q) d_\tau
$$

第一，系统时刻承受非线性漂移项 $a(q,\dot q)$ 的拖累；第二，输入矩阵 $b(q) = M^{-1}(q)$ 是随关节角剧烈变化的满阵——力矩转化为加速度时天然存在跨轴交叉耦合。（注：推导用 $M^{-1}$ 揭示结构，实时代码应使用 Cholesky 分解或 $\mathcal{O}(n)$ 递归牛顿—欧拉算子 `RNEA`，避免直接矩阵求逆。）

## 2. 定姿调节：纯 PD 垂坠静差与 PD+G 能量稳定证明 {: .derivation-heading }

针对固定构型调节任务（目标角 $q_d$ 常值，$\dot q_d = \ddot q_d = 0$，跟踪误差 $e = q_d - q$），首先定量看清纯 PD 为什么必然下垂。

### 2.1 纯 PD 的重力垂坠与高增益死胡同

施加纯 PD 控制律 $\tau = K_p e + K_d \dot e$，在稳态平衡点 $q_*$ 处（$\dot q = \ddot q = 0,\; d_\tau = 0$），关节力矩被迫恰好等于当前重力矩：

$$
G(q_*) = K_p (q_d - q_*) \implies e_* \approx K_p^{-1} G(q_d)
$$

只要目标姿态广义重力非零，==纯 PD 就必须依靠非零下垂静差产生的虚拟弹簧力来托住连杆重量==。以水平单连杆为例（$q_d = 0,\; G(q) = 9.81\cos q\ \mathrm{N\cdot m},\; K_p = 50\ \mathrm{N\cdot m/rad}$）：线性估算 $e_* \approx 9.81/50 = 0.1962\ \mathrm{rad}\ (11.24^\circ)$，精确解 $50 e_* = 9.81\cos(-e_*)$ 亦达 $0.1926\ \mathrm{rad}\ (11.03^\circ)$。试图靠无限制把 $K_p$ 拧大来压小垂坠只会导致三大灾祸：闭环自然频率 $\omega_n \propto \sqrt{K_p/M}$ 迅速撞穿数字采样与结构柔性极限引发振颤、成倍放大测速噪声、以及小偏差即触发力矩饱和。

### 2.2 PD+G 控制律与 Lyapunov / LaSalle 全局渐近稳定证明

既然重力矩可由精确几何参数算清，最干净的消除静差办法就是依据实测关节角 $q$ 实时计算重力矩并叠加 PD 反馈（<span class="ekf-key">PD+G 控制</span>）：

$$
\boxed{\tau = K_p e + K_d \dot e + G(q)} \tag{2}
$$

代回无扰动力学方程后，两侧 $G(q)$ 严格抵消（固定目标点下 $\dot e = -\dot q$），闭环化为：

$$
M(q)\ddot q + C(q,\dot q)\dot q + K_d \dot q - K_p e = 0
$$

由于 $M(q)$ 与 $C(q,\dot q)$ 依然强非线性且时变，线性特征值判据在此无效，必须依靠基于无源性的机械能 Lyapunov 证明：

**步骤 1｜构造总机械能候选函数**：取常值对称正定增益 $K_p, K_d \succ 0$，将真实动能与虚拟弹簧势能相加：

$$
W(e, \dot q) = \frac{1}{2}\dot q^T M(q)\dot q + \frac{1}{2} e^T K_p e
$$

该标量函数严格正定且径向无界，仅在平衡点 $(e=0,\; \dot q=0)$ 取零。

**步骤 2｜沿闭环轨线求时间导数并消去交叉项**：利用 $\dot e = -\dot q$ 与闭环动力学替换 $M(q)\ddot q$：

$$
\begin{aligned}
\dot W &= \dot q^T M(q)\ddot q + \frac{1}{2}\dot q^T \dot M(q)\dot q + e^T K_p \dot e \\
&= \dot q^T \big(K_p e - K_d \dot q - C\dot q\big) + \frac{1}{2}\dot q^T \dot M \dot q - \dot q^T K_p e \\
&= \frac{1}{2}\dot q^T \big(\dot M(q) - 2 C(q,\dot q)\big) \dot q - \dot q^T K_d \dot q
\end{aligned}
$$

依据[拉格朗日动力学](../../02_运动学与动力学/4.刚体动力学与递归算法/拉格朗日动力学.md)的核心性质，按 Christoffel 符号选取的 $C(q,\dot q)$ 满足 $\dot M(q) - 2 C(q,\dot q)$ 严格斜对称——物理上等价于科氏力与离心力仅在连杆间重新搬运能量而绝不做净功，代数上二次型恒为零，于是：

$$
\boxed{\dot W = -\dot q^T K_d \dot q \le 0} \tag{3}
$$

**步骤 3｜借 LaSalle 不变集定理完成全局收敛证明**：$\dot W \le 0$ 本身只是半负定（不含 $e$），尚不能排除系统停在 $\dot q = 0,\; e \ne 0$ 处不动。考察最大不变集 $\dot W \equiv 0 \implies \dot q \equiv 0 \implies \ddot q \equiv 0$，代回闭环动力学立即强迫 $K_p e \equiv 0$；因 $K_p \succ 0$ 可逆，唯一不变点正是 $e = 0$。

这一证明揭示了一项惊人的工程稳健性：**定姿调节时，PD+G 对任意正定增益 $(K_p, K_d)$ 均可全局渐近稳定，且完全不依赖对惯量阵 $M(q)$ 与科氏矩阵 $C(q,\dot q)$ 的精确建模！**（前提是模型 $G(q)$ 准确且无饱和死区；仅施加 $\tau = G(q)$ 的 G-only 模式只做零刚度浮动示教，不能定位。）

## 3. 时变轨迹跟踪：方案 A 与方案 B 的结构演进 {: .derivation-heading }

当控制目标从静止定姿升级为高速正弦或样条轨迹跟踪（$\dot q_d \ne 0,\; \ddot q_d \ne 0$）时，把 PD+G 直接代回动力学方程会发现右端冒出了未抵消的参考加速激励项：

$$
M(q)\ddot e + C(q,\dot q)\dot e + K_d \dot e + K_p e = M(q)\ddot q_d + C(q,\dot q)\dot q_d
$$

图 1 在同一平面 2R 机械臂正弦轨迹跟踪仿真中（$q_1(0) = 0.25\ \mathrm{rad},\; q_{d1}(t) = 0.5\sin(2t)$）清晰展现了三者的阶梯差距：红色纯 PD 整条曲线因重力下沉明显；琥珀色 PD+G 消除了单边下沉，却在加减速波峰波谷处因缺少动态前馈始终拖着一条相位滞后尾巴；唯有加入完整加速度前馈与惯量解耦（青绿线，即下一章 CTC）才能在约 `0.6 s` 内贴合参考曲线。

![平面 2R 机械臂正弦跟踪：纯 PD、PD+G 与 CTC 轨迹响应对比](../../assets/figures/ctrl_2r_pdg_vs_ctc_tracking.svg)

*图 1　平面 2R 机械臂关节 1 正弦跟踪对照：纯 PD 重力下沉、PD+G 消除静差但仍动态滞后、CTC 精确重合*

要在保持力矩层 PD 反馈的框架下引入动态前馈，工程上有两种代表性构造：

### 3.1 方案 A：基于参考轨迹的逆动力学前馈

完全使用无噪声的上游光滑参考 $(q_d, \dot q_d, \ddot q_d)$ 调用逆动力学 $\operatorname{RNEA}$ 计算前馈力矩，再叠加力矩 PD：

$$
\tau = M(q_d)\ddot q_d + C(q_d,\dot q_d)\dot q_d + G(q_d) + K_p e + K_d \dot e
$$

其闭环误差方程为：

$$
M(q)\ddot e + K_d \dot e + K_p e = \big[M(q) - M(q_d)\big]\ddot q_d + h(q, \dot q) - h(q_d, \dot q_d)
$$

方案 A 的优势是前馈可离线预计算且完全不放大编码器测速噪声；局限在于一旦初始偏差较大，右端残余状态差项 $[M(q)-M(q_d)]\ddot q_d + [h(q,\dot q)-h(q_d,\dot q_d)]$ 会拖累瞬态收敛。

### 3.2 方案 B：基于实时状态的模型补偿与力矩层天花板

为了扫除方案 A 右端的状态差残余，方案 B 改用实时估计状态 $(q, \dot q)$ 计算惯性前馈与非线性偏置补偿，仅把 PD 反馈留在了力矩层（==注意只有 $\ddot q_d$ 乘上了 $M(q)$，而反馈项 $K_p e + K_d \dot e$ 未乘 $M(q)$==）：

$$
\boxed{\tau = M(q)\ddot q_d + C(q,\dot q)\dot q + G(q) + K_p e + K_d \dot e} \tag{4}
$$

代回真实受扰动力学后，$h(q,\dot q)$ 严格抵消，整理并左乘 $M^{-1}(q)$（令 $d_\tau = 0$）：

$$
\boxed{
\begin{aligned}
M(q)\ddot e + K_d \dot e + K_p e &= -d_\tau \\
\implies \ddot e + M^{-1}(q) K_d \dot e + M^{-1}(q) K_p e &= 0
\end{aligned}
} \tag{5}
$$

虽然非线性偏置已全部清除，但==力矩层反馈在变成加速度之前仍须穿过构型相关的满阵 $M^{-1}(q)$==，直接引爆两大顽疾（图 2）：
1. **跨轴惯性串扰**：哪怕 $K_p, K_d$ 取成严格对角矩阵，乘积 $M^{-1}(q)K_p$ 依然非对角。对 2R 惯量阵（$M_{11}=2.5,\; M_{22}=0.8,\; M_{12}=0.6 \implies (M^{-1})_{21} = -0.3659$），仅在关节 1 上施加 $10\ \mathrm{N\cdot m}$ 纠偏力矩，产生 $+4.88\ \mathrm{rad/s^2}$ 本轴加速的同时，竟会在零误差的关节 2 上寄生激发出 $-3.66\ \mathrm{rad/s^2}$ 的反向甩动！
2. **闭环频带随构型剧烈漂移**：当固定 $K_p = 20 I$ 的 2R 臂把肘关节从完全伸直（$0^\circ$）收拢到 $150^\circ$ 时，$M^{-1}(q)K_p$ 对应的最小闭环固有频率从 $5.32\ \mathrm{rad/s}$ 攀升至 $8.15\ \mathrm{rad/s}$（抬高 $53\%$），最大固有频率则从 $34.0\ \mathrm{rad/s}$ 跌落至 $20.2\ \mathrm{rad/s}$。一套固定增益根本无法在全工作空间维持一致带宽。

![方案 B 两大固有瓶颈：多轴惯性交叉耦合与构型相关闭环频带漂移](../../assets/figures/ctrl_pdg_scheme_b_inertia_coupling.svg)

*图 2　方案 B 的两类结构瓶颈：左为单轴误差在关节 2 寄生的 $-3.66\ \mathrm{rad/s^2}$ 耦合加速度，右为特征频率随肘角漂移*

## 4. 四方案对照与实机落地工程边界

| 控制方案 | 控制律表达式 $\tau$ | 理想闭环误差方程 | 消重力垂坠 | 消动态滞后 | 消惯性耦合 |
|---|---|---|---|---|---|
| **纯 PD** | $K_p e + K_d \dot e$ | 平衡点残留 $e_* \approx K_p^{-1} G(q_*)$ | 否 | 否 | 否 |
| **PD + G** | $K_p e + K_d \dot e + G(q)$ | $M\ddot q + C\dot q + K_d\dot q - K_p e = 0$ | **是** | 否 | 否 |
| **方案 A（轨迹 ID+PD）** | $M(q_d)\ddot q_d + h(q_d,\dot q_d) + \mathrm{PD}$ | 右端残留 $\Delta M \ddot q_d + \Delta h$ | 轨线终点是 | 贴轨线时是 | 否 |
| **方案 B（状态补偿+PD）** | $M(q)\ddot q_d + h(q,\dot q) + \mathrm{PD}$ | $M(q)\ddot e + K_d \dot e + K_p e = 0$ | **是** | **是** | 否（受 $M^{-1}$ 耦合） |

部署到真实机械臂硬件时，减速比与负载特征直接决定了“到底需不需要往上升级到 CTC”：
- **高减速比工业臂（$N \approx 80\sim 120$）**：电机转子自身惯量 $I_{m,i}$ 折算到关节侧被放大 $N_i^2$ 倍，有效惯量阵 $M_{\mathrm{eff}}(q) = M_{\mathrm{link}}(q) + \operatorname{diag}(N_1^2 I_{m,1}, \dots, N_n^2 I_{m,n})$ 由对角反射惯量主导，非对角耦合微弱，因此方案 A 或单轴独立伺服已表现优异。
- **准直驱臂与足式关节（$N \approx 6\sim 10$）**：连杆质量矩阵 $M_{\mathrm{link}}(q)$ 占主导，方案 B 遗留的 $M^{-1}(q)$ 串扰与极点漂移非常致命。要彻底切断这道结构瓶颈，唯一出路是把误差反馈从力矩层抬升到加速度层并整体左乘 $M(q)$——这正是下一章[计算力矩控制 CTC 与反馈线性化](计算力矩控制CTC与反馈线性化.md)的核心。

## 5. 易混概念与工程红线

| 易混点 / 红线 | 常见错误理解 | 严格结论与工程处理 |
|---|---|---|
| G-only 补偿 vs PD+G | 认为 $\tau = G(q)$ 自身就能把机械臂定在目标角度 | $\tau = G(q)$ 仅实现零刚度拖动平衡，须叠加正定 $K_p e + K_d\dot e$ 才能渐近镇定 |
| 方案 A vs 方案 B | 认为两者仅仅代码写法不同、动态性能完全一致 | 方案 A 用无噪参考轨迹可离线算但大偏差残留状态差；方案 B 瞬态恢复好但传导测速噪声 |
| 方案 B vs CTC | 认为方案 B 消了 $h(q,\dot q)$ 就实现了多轴动力学解耦 | 方案 B 的 PD 反馈仍在力矩层，受 $M^{-1}(q)$ 耦合；唯有反馈左乘 $M(q)$ 才能真解耦 |

## 6. 自测题

1. 在用机械能 Lyapunov 函数 $W = \frac{1}{2}\dot q^T M\dot q + \frac{1}{2}e^T K_p e$ 证明 PD+G 定姿稳定性时，为什么 $\frac{1}{2}\dot q^T (\dot M - 2C)\dot q$ 恒为零？为什么有了 $\dot W = -\dot q^T K_d \dot q \le 0$ 之后还必须调用 LaSalle 不变集定理？
2. 某 2R 臂在直角静止构型下 $G(q) = [9.81, 0]^T\ \mathrm{N\cdot m}$，用纯 PD（$K_p = \operatorname{diag}(50, 20)\ \mathrm{N\cdot m/rad}$）悬停时，关节 1 的近似下垂角度是多少度？
3. 为什么在高减速比（如 $N = 100$）的工业机械臂上，单轴独立 PD 往往就能取得不错的效果，而在准直驱（$N = 6$）机械臂上方案 B 的串轴甩动问题却异常突出？

??? example "参考解析"
    1. 因为按 Christoffel 符号构造的科氏矩阵满足 $\dot M - 2C$ 严格斜对称（科氏力不做净功），任何实向量对其二次型必为零。由于 $\dot W = -\dot q^T K_d\dot q \le 0$ 仅能保证速度归零（半负定，不含 $e$），须通过 LaSalle 原理说明在 $\dot q \equiv 0, \ddot q \equiv 0$ 的不变集上闭环方程强迫 $K_p e \equiv 0 \implies e = 0$。
    2. 线性近似垂坠误差 $e_{1,*} \approx 9.81 / 50 = 0.1962\ \mathrm{rad} \approx 11.24^\circ$（关节 2 广义重力为零，故 $e_{2,*}=0$）。
    3. 电机转子反射惯量以 $N^2$ 倍（$100^2 = 10000$ 倍 vs $6^2 = 36$ 倍）叠加在对角线上。高减速比下对角反射惯量淹没了连杆非对角耦合元，使 $M_{\mathrm{eff}}(q)$ 趋近对角解耦；准直驱下连杆交叉惯量占比极高，$M^{-1}(q)$ 交叉耦合效应暴露无遗。

## 7. 参考资料

- Mark W. Spong, Seth Hutchinson, M. Vidyasagar, *Robot Modeling and Control*（PD+G 能量证明）
- Bruno Siciliano et al., *Robotics: Modelling, Planning and Control*（关节空间动力学控制）
- Kevin M. Lynch, Frank C. Park, *Modern Robotics*（机械臂动力学结构）
