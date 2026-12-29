# 迭代 LQR 与微分动态规划 iLQR / DDP

!!! abstract "本章定位"
    - **核心问题**：当机器人动力学非线性不可忽略、单次工作点线性化失效时，如何把离散 LQR 的 Bellman 后向配方法推广为沿名义轨线迭代改进的 **iLQR / DDP** 算法，实现带二次正则化与 Armijo 线搜索的非线性最优轨迹求解。
    - **前置基础**：[离散 LQR 与离散 Riccati 方程 DARE](离散LQR与DARE.md)、[矩阵求导与泰勒展开](../../01_数学基础/2.微积分与矩阵求导/矩阵求导与泰勒展开.md)、[高斯牛顿与 LM 方法](../../03_数值优化与求解器/1.无约束优化与非线性最小二乘/高斯牛顿与LM方法.md)。
    - **下游去向**：[非线性模型预测控制 NMPC 与 SQP](../7.模型预测控制/NMPC与SQP.md) 及 [MPC 与 WBC 耦合架构及 OCS2](../8.全身控制WBC/MPC与WBC耦合架构及OCS2.md)（SLQ-MPC 核心求解器）。
    - **数值验证**：`code/control/test_control_algorithms.py`（`test_ilqr_ddp_2step_and_pendulum`）。

离散 LQR 为线性系统给出了一步到位的解析最优控制律，但把它直接套用到单摆摆起、机械臂大范围高速机动或全质心腿足跳跃上时，立刻会撞上一堵墙：在平衡点（比如倒立顶点 $\theta=\pi$）处做的单次线性化，在离目标还很远的起始状态（比如自然下垂 $\theta=0$）完全是错的，线性模型甚至以为重力斜率符号相反！

反过来，如果直接把所有状态与输入全部丢进通用非线性规划（NLP），不仅决策变量成百上千，求解器还可能因中间迭代违背动力学而吐出“物理上根本走不通的轨迹”。<span class="ekf-key">微分动态规划（DDP）与迭代线性二次调节器（iLQR）</span>提供了一条极其优雅的折中之路：它始终保持轨迹在真实非线性动力学下**严格可行（单重打靶零缺陷）**，同时沿当前名义轨线把最优控制问题逐拍展开为局部二阶模型，借用 Riccati 反向递推算出“前馈修正 + 时变局部反馈”，再沿着真实动力学推演一条更优的新轨线，周而复始直至收敛。

## 1. 从离散 LQR 到非线性轨迹优化的 Bellman 展开

考察有限时域 $N$ 步离散非线性最优控制问题：给定初态 $x_0$ 与非线性离散动力学 $x_{k+1} = f(x_k, u_k)$，极小化总代价

$$
\boxed{J(x_0, U) = \Phi(x_N) + \sum_{k=0}^{N-1} \ell(x_k, u_k)} \tag{1}
$$

其中 $U = \{u_0, u_1, \dots, u_{N-1}\}$ 为控制序列，$\ell(x_k, u_k)$ 为阶段代价，$\Phi(x_N)$ 为终端代价。假设当前已有一条动力学可行的名义轨线 $(\bar X, \bar U)$（满足 $\bar x_{k+1} = f(\bar x_k, \bar u_k)$）。

定义第 $k$ 步起的最优剩余价值函数 $V_k(x_k)$，由 Bellman 最优性原理：

$$
\begin{aligned}
V_k(x_k) &= \min_{u_k} \Big\{ \ell(x_k, u_k) + V_{k+1}\big(f(x_k, u_k)\big) \Big\}, \\
V_N(x_N) &= \Phi(x_N)
\end{aligned}
$$

记名义轨线邻域内的偏差为 $\delta x_k = x_k - \bar x_k$ 与 $\delta u_k = u_k - \bar u_k$。将总代价展开至二阶，先把花括号内的状态—动作值变化量定义为局部二次 $Q$ 函数：

$$
\begin{aligned}
Q_k(\delta x, \delta u) &\triangleq \ell(\bar x_k + \delta x, \bar u_k + \delta u) - \ell(\bar x_k, \bar u_k) \\
&\quad + V_{k+1}\big(f(\bar x_k + \delta x, \bar u_k + \delta u)\big) - V_{k+1}(\bar x_{k+1}) \\
&\approx \frac{1}{2} \begin{bmatrix} 1 \\ \delta x \\ \delta u \end{bmatrix}^T
\begin{bmatrix}
0 & Q_{x}^T & Q_{u}^T \\
Q_{x} & Q_{xx} & Q_{xu} \\
Q_{u} & Q_{ux} & Q_{uu}
\end{bmatrix}
\begin{bmatrix} 1 \\ \delta x \\ \delta u \end{bmatrix}
\end{aligned}
$$

> **与线性 LQR 的关键区别**：在线性 LQR 中，阶段代价和动力学都在原点处完全齐次，一阶梯度项 $Q_x, Q_u$ 恒为零，因此只需传播二阶矩阵 $P_k$。而在非线性名义轨线 $(\bar x_k, \bar u_k)$ 处，它通常还不是最优轨线，梯度 $(V_x, Q_x, Q_u)$ 均非零，因此反向递推必须**同时维护一阶梯度向量与二阶 Hessian 矩阵**！

## 2. 后向传播推导：DDP 二阶张量 vs Gauss–Newton iLQR {: .derivation-heading }

记动力学一阶雅可比为 $f_x = \frac{\partial f}{\partial x}\big|_{\bar x_k, \bar u_k}$、$f_u = \frac{\partial f}{\partial u}\big|_{\bar x_k, \bar u_k}$，阶段代价梯度与 Hessian 为 $(\ell_x, \ell_u, \ell_{xx}, \ell_{ux}, \ell_{uu})$，以及下一拍价值函数的局部二阶近似 $V_{k+1}(\bar x_{k+1} + \delta x') \approx V_{k+1} + V_x^T \delta x' + \frac{1}{2}\delta x'^T V_{xx}\delta x'$（此处省略时间下标 $k+1$ 以免版面臃肿）。

### 2.1 $Q$ 函数展开系数与 DDP / iLQR 的本质差异

对复合项 $V_{k+1}(f(\bar x_k + \delta x, \bar u_k + \delta u))$ 应用二阶链式求导，立即得到 $Q$ 函数的全部一阶与二阶展开系数：

$$
\boxed{
\begin{aligned}
Q_x &= \ell_x + f_x^T V_x \\
Q_u &= \ell_u + f_u^T V_x \\
Q_{xx} &= \ell_{xx} + f_x^T V_{xx} f_x + \underbrace{V_x \cdot f_{xx}}_{\text{DDP 二阶项}} \\
Q_{ux} &= \ell_{ux} + f_u^T V_{xx} f_x + \underbrace{V_x \cdot f_{ux}}_{\text{DDP 二阶项}} \\
Q_{uu} &= \ell_{uu} + f_u^T V_{xx} f_u + \underbrace{V_x \cdot f_{uu}}_{\text{DDP 二阶项}}
\end{aligned}
} \tag{2}
$$

其中 $V_x \cdot f_{xx} \triangleq \sum_{i=1}^{n_x} (V_x)_i \frac{\partial^2 f_i}{\partial x^2}$ 表示价值梯度与动力学三阶张量 Hessian 的缩并。

- **完整 DDP（Differential Dynamic Programming）**：保留全部三项 $V_x \cdot f_{xx}, V_x \cdot f_{ux}, V_x \cdot f_{uu}$，具备严格的**局部二次收敛速率**；但需要计算动力学二阶张量（对 24 维四足系统极其昂贵），且当 $V_x \cdot f_{uu}$ 为负时可能破坏 $Q_{uu}$ 的正定性；
- **Gauss–Newton iLQR**：==直接舍去全部动力学二阶张量项（只保留一阶雅可比 $f_x, f_u$）==。这样不仅免去了高维三阶导数计算，而且只要阶段代价与终端代价本身是凸二次型（$\ell_{uu} \succ 0,\; \ell_{xx} \succeq 0$），$Q_{uu} = \ell_{uu} + f_u^T V_{xx} f_u$ 就天然保持对称正定，与非线性最小二乘中的高斯—牛顿法完全同源！

??? derivation "完整推导：Q 函数二阶链式展开与张量缩并项 Vx·fxx"
    **步骤 1｜状态转移偏差的二阶 Taylor 展开**：

    在名义点 $(\bar x_k, \bar u_k)$ 邻域内施加扰动 $(\delta x, \delta u)$，记：

    $$
    \delta x' = f(\bar x_k + \delta x, \bar u_k + \delta u) - \bar x_{k+1}
    $$

    对第 $i$ 个状态分量按 $(\delta x, \delta u)$ 展开至二阶：

    $$
    \begin{aligned}
    \delta x'_i &= \big(f_x \delta x + f_u \delta u\big)_i
    + \frac{1}{2}\delta x^T (\nabla_{xx}^2 f_i)\,\delta x \\
    &\quad + \delta u^T (\nabla_{ux}^2 f_i)\,\delta x
    + \frac{1}{2}\delta u^T (\nabla_{uu}^2 f_i)\,\delta u
    + o(\|\delta z\|^2)
    \end{aligned}
    $$

    其中 $\delta z = [\delta x^T, \delta u^T]^T$。

    **步骤 2｜复合值函数 $V_{k+1}(f)$ 的二阶链式求和**：

    将 $\delta x'$ 代入下一拍值函数二阶增量 $\Delta V_{k+1} \approx V_x^T \delta x' + \frac{1}{2}\delta x'^T V_{xx}\delta x'$。仅保留至 $(\delta x, \delta u)$ 二阶项时，二次型 $\frac{1}{2}\delta x'^T V_{xx}\delta x'$ 只需代入一阶部分 $\delta x' \approx f_x\delta x + f_u\delta u$，而一阶梯度项 $V_x^T \delta x'$ 则必须保留 $\delta x'$ 的二阶项：

    $$
    \begin{aligned}
    V_x^T \delta x' &\approx V_x^T f_x \delta x + V_x^T f_u \delta u \\
    &\quad + \frac{1}{2}\delta x^T(V_x \cdot f_{xx})\delta x
    + \delta u^T(V_x \cdot f_{ux})\delta x \\
    &\quad + \frac{1}{2}\delta u^T(V_x \cdot f_{uu})\delta u \\
    \frac{1}{2}\delta x'^T V_{xx}\delta x' &\approx \frac{1}{2}\delta x^T(f_x^T V_{xx} f_x)\delta x
    + \delta u^T(f_u^T V_{xx} f_x)\delta x \\
    &\quad + \frac{1}{2}\delta u^T(f_u^T V_{xx} f_u)\delta u
    \end{aligned}
    $$

    其中张量缩并记号定义为 $V_x \cdot f_{xx} \triangleq \sum_i (V_x)_i \nabla_{xx}^2 f_i$，$V_x \cdot f_{ux}$ 与 $V_x \cdot f_{uu}$ 同理。

    **步骤 3｜合并阶段代价并解释 Gauss–Newton 截断原理**：

    将阶段代价二阶展开：

    $$
    \begin{aligned}
    \Delta\ell &\approx \ell_x^T\delta x + \ell_u^T\delta u + \frac{1}{2}\delta x^T\ell_{xx}\delta x \\
    &\quad + \delta u^T\ell_{ux}\delta x + \frac{1}{2}\delta u^T\ell_{uu}\delta u
    \end{aligned}
    $$

    与步骤 2 相加，按二次型矩阵逐块对比即得式 (2)。Gauss–Newton iLQR 舍去 $V_x \cdot f_{\cdot\cdot}$ 相当于把动力学在局部视为仿射映射（恰如非线性最小二乘略去 $\sum r_i \nabla^2 r_i$），只要 $\ell_{uu} \succ 0,\; \ell_{xx} \succeq 0$ 且终端 $V_{xx} \succeq 0$，通过归纳即全程保 $Q_{uu} \succ 0$ 与 $V_{xx} \succeq 0$。

### 2.2 局部最优反馈律与价值函数更新

假定 $Q_{uu} \succ 0$，对二次型 $Q_k(\delta x, \delta u)$ 关于控制修正量 $\delta u$ 求导并置零：

$$
\nabla_{\delta u} Q_k = Q_u + Q_{ux}\delta x + Q_{uu}\delta u = 0
$$

解出第 $k$ 步由“前馈偏移 $k_k$ + 时变局部线性反馈 $K_k \delta x$”组成的仿射控制修正律：

$$
\boxed{
\begin{aligned}
\delta u_k^* &= k_k + K_k \delta x, \\
k_k &= -Q_{uu}^{-1} Q_u, \\
K_k &= -Q_{uu}^{-1} Q_{ux}
\end{aligned}
} \tag{3}
$$

将 $\delta u_k^* = k_k + K_k \delta x$ 代回 $Q_k(\delta x, \delta u_k^*)$，并按 $\delta x$ 的零次、一次与二次项合并（严格保留一般形式，不预先假定 $k_k = -Q_{uu}^{-1}Q_u$ 消去一阶项，因为下一节引入正则化后 $k_k$ 与 $Q_{uu}$ 不再完全抵消！），得到价值函数跨步回传公式：

$$
\boxed{
\begin{aligned}
\Delta V_{1,k} &= k_k^T Q_u, \\
\Delta V_{2,k} &= \frac{1}{2} k_k^T Q_{uu} k_k \\
V_x &\leftarrow Q_x + K_k^T Q_{uu} k_k + K_k^T Q_u + Q_{ux}^T k_k \\
V_{xx} &\leftarrow Q_{xx} + K_k^T Q_{uu} K_k + K_k^T Q_{ux} + Q_{ux}^T K_k
\end{aligned}
} \tag{4}
$$

每拍反向完成后对 $V_{xx} \leftarrow \frac{1}{2}(V_{xx} + V_{xx}^T)$ 做对称化消除浮点舍入不对称，从终端 $V_x = \Phi_x(x_N),\; V_{xx} = \Phi_{xx}(x_N)$ 逆推至 $k = 0$，并累加期望代价下降预测 $\Delta V_1 = \sum_k \Delta V_{1,k}$ 与 $\Delta V_2 = \sum_k \Delta V_{2,k}$。

## 3. Levenberg–Marquardt 正则化与 Armijo 线搜索

局部二阶展开只在名义轨线小邻域内近似准确。在强非线性系统或 DDP 迭代中，盲目按照式 (3)–(4) 推演极易遇到两个现实问题：$Q_{uu}$ 非正定导致逆矩阵爆炸，或者大步长跳过泰勒有效区导致新轨线总代价反而上升。

### 3.1 正则化加在 $Q_{uu}$ 还是 $V_{xx}$ 上？

在工程实现中，当 $Q_{uu}$ 存在非正特征值或条件数过差时，需要通过 Levenberg–Marquardt 阻尼 $\mu > 0$ 稳定反向传播，有两种经典注入位置（参见 Tassa et al. 2012）：

- **方式一（直接加在输入 Hessian 上：$\tilde Q_{uu} = Q_{uu} + \mu I$）**：等价于直接惩罚控制修正步长 $\frac{1}{2}\mu \|\delta u_k\|^2$。虽然它能保证 $\tilde Q_{uu}$ 可逆，但在长时域传播中，由于后续所有步的价值矩阵 $V_{xx}$ 没受到约束，若前面几步控制变化引发状态剧烈发散，局部线性反馈 $K_k$ 依然可能产生偏大修正。
- **方式二（加在价值函数二阶阵上：$\tilde V_{xx} = V_{xx} + \mu I$）**：将正定阻尼直接注入状态—价值通道：

$$
\begin{aligned}
\tilde Q_{ux} &= \ell_{ux} + f_u^T \big(V_{xx} + \mu I\big) f_x + V_x \cdot f_{ux} \\
\tilde Q_{uu} &= \ell_{uu} + f_u^T \big(V_{xx} + \mu I\big) f_u + V_x \cdot f_{uu}
\end{aligned}
$$

这种方式相当于在每步动力学目标处施加虚拟二次吸引子，当 $\mu$ 足够大时，不仅确保 $\tilde Q_{uu} \succ 0$，同时令前馈步长 $k_k \to 0$ 且反馈增益 $K_k$ 被稳健地束缚在可信域内，将整条轨迹柔和地拉向名义轨迹附近（退化为梯度下降方向），极大增强强非线性摆起与接触切换的收敛鲁棒性。

需要特别注意：一旦使用了带 $\mu > 0$ 的正则表达式，式 (4) 必须使用上述未消元版本（将真实未正则化的 $Q_u, Q_{uu}, Q_{ux}$ 与正则化算出的 $k_k, K_k$ 代入计算 $V_x, V_{xx}$ 与 $\Delta V_1, \Delta V_2$），否则期待下降量会失真。

??? derivation "完整推导：含正则化未消元回传式 (4) 与 ΔV1 / ΔV2 期望下降"
    **步骤 1｜不预先消元代入任意仿射律 $\delta u = k_k + K_k\delta x$**：

    设本拍实际采用的修正律为 $\delta u = k_k + K_k\delta x$（此时并不假定 $k_k = -Q_{uu}^{-1}Q_u$）。将其代入 $Q_k(\delta x, \delta u)$：

    $$
    \begin{aligned}
    Q_k(\delta x, k_k + K_k\delta x)
    &= Q_x^T\delta x + Q_u^T(k_k + K_k\delta x)
    + \frac{1}{2}\delta x^T Q_{xx}\delta x \\
    &\quad + (k_k + K_k\delta x)^T Q_{ux}\delta x \\
    &\quad + \frac{1}{2}(k_k + K_k\delta x)^T Q_{uu}(k_k + K_k\delta x)
    \end{aligned}
    $$

    按 $\delta x$ 的零次、一次与二次项合并（利用 $Q_{uu}^T = Q_{uu}$ 与标量转置不变性）：

    $$
    \begin{aligned}
    \text{常数项} &= k_k^T Q_u + \frac{1}{2} k_k^T Q_{uu} k_k = \Delta V_{1,k} + \Delta V_{2,k} \\
    \text{一次项} &= \delta x^T\big(Q_x + K_k^T Q_{uu} k_k + K_k^T Q_u + Q_{ux}^T k_k\big) \\
    \text{二次项} &= \frac{1}{2}\delta x^T\big(Q_{xx} + K_k^T Q_{uu} K_k + K_k^T Q_{ux} + Q_{ux}^T K_k\big)\delta x
    \end{aligned}
    $$

    即导出式 (4) 的全部未消元回传公式。

    **步骤 2｜为什么 $\mu > 0$ 时禁止套用消元简式**：

    仅当 $\mu = 0$ 时才有 $Q_u + Q_{uu}k_k = 0$ 与 $Q_{ux} + Q_{uu}K_k = 0$，从而使式 (4) 简并成 $V_x = Q_x + K_k^T Q_u$、$V_{xx} = Q_{xx} + K_k^T Q_{ux}$ 与 $\Delta V_{2,k} = -\frac{1}{2}\Delta V_{1,k}$。一旦注入 $\mu > 0$，则有 $Q_u + Q_{uu}k_k = -\mu k_k \neq 0$（对 $\tilde Q_{uu} = Q_{uu} + \mu I$），强行套用消元简式会丢失残差项从而扭曲 $V_x, V_{xx}$ 与 Armijo 期待下降预测（该差异已在 `test_ilqr_ddp_2step_and_pendulum` 中通过方向导数有限差分验证）。

    **步骤 3｜$\tilde V_{xx} = V_{xx} + \mu I$ 对反馈阵 $K_k$ 的有界约束机理**：

    若仅向输入 Hessian 注入 $\tilde Q_{uu} = Q_{uu} + \mu I$，当 $\mu \to \infty$ 时 $K_k \to 0$，前向滚动中的偏差按开环 $\delta x_{k+1} \approx f_x\delta x_k$ 自由放大。而当改为在状态通道注入 $\tilde V_{xx} = V_{xx} + \mu I$ 时：

    $$
    \tilde Q_{uu} = Q_{uu} + \mu f_u^T f_u, \qquad
    \tilde Q_{ux} = Q_{ux} + \mu f_u^T f_x
    $$

    不仅 $\|k_k\| = \|\tilde Q_{uu}^{-1}Q_u\| \to 0$，而且当 $f_u$ 列满秩、$\mu$ 增大时，$K_k = -\tilde Q_{uu}^{-1}\tilde Q_{ux}$ 趋近于 $-(f_u^T f_u)^{-1} f_u^T f_x$（即最小化 $\|f_x\delta x + f_u\delta u\|^2$ 的局部轨道追踪增益），从而在抑制步长的同时积极把偏离状态拉回名义轨迹，避免长时域发散。

### 3.2 前向非线性推演与 Armijo 线搜索

拿到反向传播输出序列 $\{k_k, K_k\}_{k=0}^{N-1}$ 后，固定初态 $\hat x_0 = x_0$，沿真实非线性动力学从 $k = 0$ 向 $N-1$ 做带局部闭环的前向滚动（Forward Rollout），并引入步长衰减因子 $\alpha \in (0, 1]$（典型回溯序列 $\{1, 0.5, 0.25, \dots\}$）：

$$
\boxed{
\begin{aligned}
\hat u_k &= \bar u_k + \alpha k_k + K_k (\hat x_k - \bar x_k) \\
\hat x_{k+1} &= f(\hat x_k, \hat u_k)
\end{aligned}
} \tag{5}
$$

注意，==前向推演中必须同时保留反馈项 $K_k(\hat x_k - \bar x_k)$==：如果只用开环修正 $\bar u_k + \alpha k_k$ 向前积分，任何一点非线性偏离都会在后续步数中无人纠偏地越滚越大；加入 $K_k \delta x$ 后，一旦实际状态偏离名义轨线，局部反馈立刻把状态拉回二阶展开有效邻域内。

令预期代价变化为 $\Delta J_{\mathrm{exp}}(\alpha) = \alpha \Delta V_1 + \alpha^2 \Delta V_2$（在有效下降方向下严格为负）。当真实非线性代价变化 $\Delta J = J(x_0, \hat U) - J(x_0, \bar U)$ 满足纯 Armijo 充分下降条件（取 $c_1 \approx 10^{-4}$；由于 $\Delta J_{\mathrm{exp}}(\alpha) < 0$，等价于实际下降比值 $\Delta J / \Delta J_{\mathrm{exp}}(\alpha) \ge c_1$，不对超额下降设上界）：

$$
\Delta J \le c_1 \big(\alpha \Delta V_1 + \alpha^2 \Delta V_2\big) = c_1 \Delta J_{\mathrm{exp}}(\alpha)
$$

即接受新轨迹 $(\hat X, \hat U)$ 并按策略减小阻尼 $\mu$；若所有候选 $\alpha$ 均未通过检验，则增大 $\mu$（缩小可信域）重做后向传播。

图 1 完整展示了反向传播、LM 正则化与 Armijo 前向推演的双向闭环结构：

![iLQR / DDP 双向迭代架构：Bellman 后向传播与 Armijo 线搜索前向推演](../../assets/figures/ilqr_backward_forward_pass.svg)

*图 1　iLQR / DDP 双向迭代架构：Bellman 后向传播（$k=N \to 0$）与 Armijo 线搜索前向推演（$k=0 \to N$）*

## 4. 完整数值算例：两步标量解析对照与非线性单摆摆起

### 4.1 两步标量手算算例：iLQR vs DDP 差异的逐行透视

为了在草稿纸上一次看清 iLQR 与 DDP 的每一个数字差异，考察一维两步非线性系统（$N = 2$）：

$$
x_{k+1} = f(x_k, u_k) = x_k + u_k - 0.2 x_k^2, \qquad x_0 = 1.0
$$

总代价为 $J = \frac{1}{2}(x_0^2 + x_1^2 + u_0^2 + u_1^2) + 2 x_2^2$。令初始名义控制 $\bar u = [0, 0]^T$，前向推出名义状态 $\bar x_0 = 1.0,\; \bar x_1 = 0.8,\; \bar x_2 = 0.8 - 0.2(0.64) = 0.672$，初始总代价 $J_0 = 1.723168$。

在任意 $(x_k, u_k)$ 处，一阶与二阶导数为 $f_x = 1 - 0.4 x_k,\; f_u = 1,\; f_{xx} = -0.4,\; f_{ux} = f_{uu} = 0$。终端边界为 $V_x(2) = 4 \bar x_2 = 2.688,\; V_{xx}(2) = 4.0$。现在分别执行第 1 轮后向传播（$k = 1 \to 0$）：

- **第 $k = 1$ 步**（$\bar x_1 = 0.8,\; A_1 = 0.68,\; B_1 = 1.0$）：
  - 公共项：$Q_x = 0.8 + 0.68\times 2.688 = 2.62784$，$Q_u = 0 + 1\times 2.688 = 2.688$，$Q_{ux} = 1\times 4\times 0.68 = 2.72$，$Q_{uu} = 1 + 1\times 4\times 1 = 5.0$；
  - 于是 $k_1 = -2.688 / 5.0 = -0.5376$，$K_1 = -2.72 / 5.0 = -0.544$，回传梯度 $V_x(1) = 1.165568$；
  - **关键分岔**：Gauss–Newton iLQR 忽略 $V_x f_{xx}$，得 $Q_{xx}^{\mathrm{GN}} = 1 + 0.68^2\times 4 = 2.8496$，故回传二阶阵 $V_{xx}^{\mathrm{GN}}(1) = 1.36992$；而完整 DDP 计入 $V_x(2) f_{xx} = 2.688\times(-0.4) = -1.0752$，将曲率拉低至 $Q_{xx}^{\mathrm{DDP}} = 1.7744$，回传 $V_{xx}^{\mathrm{DDP}}(1) = 0.29472$。
- **第 $k = 0$ 步**（$\bar x_0 = 1.0,\; A_0 = 0.60,\; B_0 = 1.0$）：
  - **iLQR（$\alpha = 1$）**：$Q_{uu} = 2.36992,\; Q_u = 1.165568 \implies k_0 = -0.4918,\; K_0 = -0.3468$。前向推演得 $\hat u = [-0.4918,\; -0.2701]^T$、$\hat x = [1.0,\; 0.3082,\; 0.0191]^T$，仅 1 轮迭代总代价便从 $1.7232$ 骤降至 **$J_1^{\mathrm{GN}} = 0.705627$**（已极其逼近全局最优解 $u^* = [-0.4994,\; -0.2260]^T,\; J^* = 0.701809$）。
  - **DDP（$\alpha = 1$）**：由于负二阶动力学项 $V_x f_{xx} < 0$ 压低了 $V_{xx}(1)$，导致 $Q_{uu}$ 缩水至 $1.29472$，激进地算出 $k_0 = -0.9002$，全步长 $\alpha=1$ 直接过冲至负状态 $\hat x = [1.0,\; -0.1002,\; -0.1501]^T$，代价反而劣于 iLQR（$J_1^{\mathrm{DDP}} = 0.956466 > 0.705627$）。这一对比清晰解释了：**为什么工业实时控制（如 OCS2 SLQ-MPC）普遍宁愿放弃二阶动力学张量而采用天然半正定的 Gauss–Newton iLQR，并始终搭配 Armijo 线搜索与 LM 阻尼。**

### 4.2 非线性单摆摆起数值实验

将上述完全相同的 iLQR 流水线推广到二维非线性倒立摆摆起问题（$m = 1\ \mathrm{kg},\; l = 1\ \mathrm{m},\; g = 9.81\ \mathrm{m/s^2}$，采样步长 $\Delta t = 0.05\ \mathrm{s}$，时域 $N = 50$ 共 $2.5\ \mathrm{s}$）：从自然下垂静止状态 $x_0 = [0, 0]^T$ 出发，目标稳定在竖直倒立顶点 $x_{\mathrm{goal}} = [\pi, 0]^T$，代价权重 $Q = \operatorname{diag}(2.0, 0.2),\; Q_f = \operatorname{diag}(80.0, 8.0),\; R = 0.05$，正则阻尼 $\mu = 10^{-4}$。

图 2 展示了摆角轨迹从初始零输入静止线逐步演变为平滑摆起曲线、以及总代价沿 Armijo 线搜索单调下降的过程（对应 `test_ilqr_ddp_2step_and_pendulum`）：

![非线性单摆摆起 iLQR 数值实验：摆角轨迹演化与总代价单调下降](../../assets/figures/ilqr_pendulum_swingup_convergence.svg)

*图 2　非线性单摆摆起 iLQR 数值实验：摆角轨迹 $\theta(t)$ 演化与总代价 $J$ 收敛曲线（$N=50,\; \Delta t = 0.05\ \mathrm{s}$）*

初始零控制轨迹在重力谷底静止不动，总代价 $J_0 = 888.3$；第 1 轮 iLQR 后迅速拉起但末态仍大幅过冲；到第 5 轮总代价即收敛至最优平台 $J^* = 142.3$，末端角度达到 $3.138\ \mathrm{rad}$（距 $\pi = 3.1416$ 偏差仅 $0.004\ \mathrm{rad}$）、角速度收敛至 $0.008\ \mathrm{rad/s}$。

## 5. 从 iLQR 到全约束 NMPC 与 OCS2 SLQ-MPC 的衔接

理解了 iLQR 的双向递推骨架后，就彻底打通了从离散 LQR 通往现代足式 [NMPC 与 SQP](../7.模型预测控制/NMPC与SQP.md) 的最后一道逻辑桥梁：

| 算法范式 | 动力学处理 | 反向 / 线性求解复杂度 | 硬不等式约束处理 | 典型工程定位 |
|---|---|---|---|---|
| **离散 LQR (DARE)** | 平衡点定常线性化 | 离线稳态 Schur / 迭代 | 无硬约束 | 平衡镇定（如轮腿倒立摆） |
| **iLQR / DDP** | 单重打靶前向积分，逐拍线性化 | 每轮 $O(N(n_x+n_u)^3)$ | 须靠投影/松弛障碍或 AL-iLQR 近似处理 | 非线性无约束快速轨迹优化、OCS2 SLQ |
| **Multiple Shooting SQP (NMPC)** | 相邻节点缺陷约束显式铆合 | HPIPM $O(N)$ Riccati 消元 | 原生支持摩擦锥/盒子不等式与障碍罚函数 | 高动态全质心足式 NMPC（RTI 100 Hz） |

1. **连续时间 SLQ 与 OCS2 的直接血缘**：将本章离散 iLQR 的步长推向连续极限（并借助 Gauss–Newton 近似与投影处理等式约束），即得到连续时间序列线性二次算法 **SLQ（Sequential Linear Quadratic）**——这正是知名开源框架 OCS2 中无硬不等式默认 NMPC 求解器的核心，其前向推演不仅产生名义轨迹 $(X^*, U^*)$，还免费附带供中层 WBC 高频插值反馈的时变增益矩阵 $K_k$（即 MRT 反馈闭环 $u = u^* + K_{\mathrm{fb}}\delta x$）。
2. **何时必须从 iLQR 切换为 Multiple Shooting SQP？** 当系统强不稳定且初值猜测极差时，单重打靶的前向积分会在前几步就指数发散使线性化毫无意义；此外，若必须在优化内部**严格满足硬不等式边界**（而非仅靠二次惩罚或增广拉格朗日 AL-iLQR 外层迭代近似），就需要转向下一节的 Multiple Shooting + HPIPM / SQP。

## 6. 易混概念与工程红线

| 易混点 / 红线 | 常见错误做法 | 严格结论与工程处理 |
|---|---|---|
| 前向滚动省略 $K_k \delta x$ | 前向推演直接写 $\hat u_k = \bar u_k + \alpha k_k$ | 省略反馈项使滚动变成开环发散积分，必须保留局部反馈 $K_k(\hat x_k - \bar x_k)$ |
| 正则化直接套用消元公式 | 加了 $\mu I$ 仍按简化公式写 $V_x \leftarrow Q_x - Q_{ux}^T Q_{uu}^{-1} Q_u$ | 正则化后 $k_k \neq -Q_{uu}^{-1}Q_u$，必须使用式 (4) 完整未消元公式回传 $V_x, V_{xx}$ |
| 盲目保留 DDP 二阶张量 | 以为完整 DDP 一定比 iLQR 收敛更快 | $V_x \cdot f_{xx}$ 非负定且计算代价极高，无恰当 LM 阻尼时容易破坏正定性导致过冲 |
| iLQR 当作强硬约束求解器 | 把物理力矩极限简单加个 `clip()` 塞进前向推演 | 直接裁剪会破坏 $Q_u$ 驻点与期望下降量一致性；须采用 Box-QP（Control-Limited DDP）、AL-iLQR 或松弛障碍 |

## 7. 自测题

1. 为什么离散 LQR 的 Bellman 反向递推只需要传播二次阵 $P_k$，而 iLQR 沿非最优名义轨线展开时却必须同时传播一阶向量 $V_x$ 与二阶矩阵 $V_{xx}$？
2. 在式 (2) 的 $Q$ 函数二阶展开中，Gauss–Newton iLQR 相比完整 DDP 省去了哪些导数项？这样做在正定性与计算复杂度上带来了哪两项核心好处？
3. 为什么在前向非线性推演 $\hat u_k = \bar u_k + \alpha k_k + K_k(\hat x_k - \bar x_k)$ 中绝不能省去反馈项 $K_k(\hat x_k - \bar x_k)$？
4. 比较 Levenberg–Marquardt 正则化注入 $Q_{uu} + \mu I$ 与注入 $V_{xx} + \mu I$ 在长时域强非线性问题中的行为差异；为什么使用任意正则化后必须改用完整未消元形式计算 $V_x, V_{xx}$ 与 $\Delta V_1, \Delta V_2$？

??? example "参考解析"
    1. 线性 LQR 围绕满足最优性条件的零平衡点展开，一阶梯度天然为零，故价值函数只含纯二次项 $x^T P_k x$。iLQR 的名义轨线一般不是最优解，沿该轨线存在非零残余代价梯度（$\ell_x, \ell_u \neq 0$），因此展开后必须同步追踪一次项 $V_x^T \delta x$ 与二次项 $\frac{1}{2}\delta x^T V_{xx} \delta x$。
    2. Gauss–Newton iLQR 省去了价值梯度与动力学二阶偏导张量缩并项 $V_x \cdot f_{xx},\; V_x \cdot f_{ux},\; V_x \cdot f_{uu}$。好处一是彻底免去 $O(n_x^3)$ 级别的高维三阶导数运算；二是只要阶段代价满足 $\ell_{uu} \succ 0,\; \ell_{xx} \succeq 0$，就能无条件保证 $Q_{uu}$ 对称正定，避免出现负曲率导致的矩阵奇异或步长反指。
    3. 名义控制修正 $k_k$ 是在名义状态 $\bar x_k$ 的一阶线性化下算出的；沿着真实非线性动力学滚动时，实际状态 $\hat x_k$ 必然偏离 $\bar x_k$。保留 $K_k(\hat x_k - \bar x_k)$ 能在前向积分过程中实时纠偏，将轨迹锁定在局部泰勒展开有效的邻域内，防止开环误差滚雪球式发散。
    4. 把 $\mu I$ 直接加在 $V_{xx}$ 上相当于向每一步后续状态施加二次吸引惩罚，不仅能确保 $Q_{uu}$ 可逆，还能同步抑制 $K_k$ 幅值并防止长时域前向状态发散，比仅对 $Q_{uu}$ 加 $\mu I$ 更稳健。一旦引入 $\mu I$，实际执行的 $k_k$ 不再满足未正则化的驻点等式 $Q_u + Q_{uu}k_k = 0$，若套用消元公式会导致 $V_x, V_{xx}$ 与期望下降量计算错误，破坏 Armijo 线搜索判据。

## 8. 参考资料

- Yuval Tassa, Tom Erez, Emanuel Todorov, "Synthesis and Stabilization of Complex Behaviors Through Online Trajectory Optimization", *IEEE/RSJ IROS*, 2012（iLQR 与 $V_{xx} + \mu I$ 正则化）
- David Mayne, "A Second-order Gradient Method for Determining Optimal Trajectories of Non-linear Discrete-time Systems", *International Journal of Control*, 1966（DDP 奠基论文）
- Markus Giftthaler et al., "A Family of Iterative Gauss-Newton Shooting Methods for Nonlinear Optimal Control", *IEEE/RSJ IROS*, 2018（SLQ / iLQR 与 OCS2 框架）
