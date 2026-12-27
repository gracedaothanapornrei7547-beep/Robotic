# 六状态轮腿机器人：建模、静态平衡前馈与离散 LQR 控制

> **归档说明（2026-12-26）**：本文为旧汇总页，内容已拆分至 `docs/09_个人项目集合/3.六状态轮腿LQR/` 下的三篇现行专题。本文仅保留备查，不再发布或计入学习进度；文内相对链接按原位置编写，可能无法直接跳转。

!!! abstract "本章定位"
    - **核心工程目标**：面向矢状面内具备 3 个自由度（车轮平动、腿部摆动、机身俯仰）而仅有 2 个执行器（轮电机与髋电机）的强耦合欠驱动轮腿系统，从机械几何与惯量参数出发，严密求解重心偏置下的**静态平衡前馈 $u_d$** 与 **1 ms 离散最优反馈矩阵 $K_d$**。
    - **学习收获**：贯通“能量建模 $T, V$ $\to$ 质量阵消耦 $M_0^{-1}$ $\to$ 欠驱动平衡兼容线 $\to$ 相减消偏化归齐次误差方程 $\to$ 1 ms 精确 ZOH 与 DARE”完整因果链，并能依托同仓单元测试脚本独立复算全部矩阵与闭环单位圆极点。
    - **前置衔接**：依赖 [状态空间模型与零阶保持离散化 ZOH](../../01_数学基础/4.微分方程与动态系统/状态空间与ZOH离散化.md)、[连续 LQR 与代数 Riccati 方程 CARE](../../05_控制理论与算法/6.最优控制理论/连续LQR与CARE.md) 与 [离散 LQR 与离散 Riccati 方程 DARE](../../05_控制理论与算法/6.最优控制理论/离散LQR与DARE.md)。

> **本节核心主线**：轮腿系统在矢状面内具有 3 个自由度却仅有 2 个驱动电机，属于典型的强耦合欠驱动对象。全篇围绕单一目标层层推进——**严密求取 1 kHz 控制律 $u_k = u_d - K_d(x_k - x_d)$ 中的两项核心量：抗重心偏置的静态前馈 $u_d$ 与 1 ms 离散最优增益 $K_d$**；每一小节均为下一环节提供精确的数学输入。

## 1. 四层次建模与控制因果全景

展开推导之前，先建立全局架构视图。实践中常见的失误是将“物理建模”与“控制器求解”混为一谈；将其严格划分为四个层级，原因在于**每一层均承担明确的输入—输出转换，前一层正是后一层不可或缺的数学前提**：

1. **第一层：三自由度二阶动力学**（$M_0\ddot q = K_{\mathrm{grav}} q + B_u u + b_0$）——刻画两台电机施力后，车轮、摆腿与机身加速度之间的惯性耦合关系；
2. **第二层：六状态线性误差模型**（$\delta\dot x = A\delta x + B\delta u$）——由于 LQR 仅适用于一阶线性齐次系统，本层负责消去质量阵耦合，并通过与平衡点作差消除常值重心偏置 $b_0$；
3. **第三层：离线离散控制器求解**——由于嵌入式控制器以 $T_s = 1\ \mathrm{ms}$ 零阶保持方式输出力矩，本层将 $(A, B)$ 精确离散化为 $(A_d, B_d)$，进而求解离散 Riccati 方程（DARE）得到最优增益阵 $K_d$；
4. **第四层：在线 1 kHz 力矩合成**（$u_k = u_d - K_d(x_k - x_d)$）——以静态前馈 $u_d$ 抵消稳态重心偏置，再叠加动态反馈 $-K_d(x_k - x_d)$ 抑制微小倾倒偏差。

![六状态轮腿建模与 1 ms 离散 LQR 四层次因果主线](../../assets/figures/wheel_leg_lqr_pipeline.svg)

看清这四层地图后，我们就从第一层的起点出发：要想写动力学方程，必须先回答第 2 节的问题——用哪几个坐标描述机器人，状态向量该按什么顺序排？

## 2. 广义坐标定义、六状态次序与模型边界

本节的目标是**将轮腿的几何位形映射为无歧义的数学变量**，同时固定状态排列次序与模型适用边界，避免后续组装 $A, B, Q, K_d$ 时出现行列错位。

在矢状面内固定腿长 $L$ 时，系统仅需 3 个独立广义坐标即可唯一确定位形（轮轴位移 $s$、等效腿倾角 $\theta$、机身绝对俯仰角 $\phi$）。由于动力学本身为二阶微分方程（含加速度 $\ddot q$），而 LQR 要求一阶状态空间形式 $\dot x = Ax + Bu$，因此需将广义位置与速度按**全程固定的次序组合为 6 维状态向量 $x$**：

$$
\begin{aligned}
q &= \begin{bmatrix} s \\ \theta \\ \phi \end{bmatrix} && \text{（3 维广义位置：用于拉格朗日建模）} \\
x &= \begin{bmatrix} \theta & \dot\theta & s & \dot s & \phi & \dot\phi \end{bmatrix}^T && \text{（6 维状态向量：用于状态空间与 LQR）}
\end{aligned}
$$

此处刻意将 $\phi$ 定义为机身相对大地竖直轴的**绝对 Pitch 角**（而非相对腿部的髋关节角），兼具两项优势：其一，机载 IMU 直接输出机身绝对俯仰角，无需额外坐标换算；其二，机身重力势能直接表示为 $m_b g b \cos\phi$，避免了 $\cos(\theta + \phi_{\mathrm{rel}})$ 形式的交叉耦合，使后续重力刚度阵 $K_{\mathrm{grav}}$ 保持简洁的对角结构。

| 变量 | 物理含义 | 单位 | 正方向 / 定义基准 |
|---|---|---|---|
| $s,\; \dot s$ | 轮轴中心水平位移与线速度 | $\mathrm{m},\; \mathrm{m/s}$ | 向前为正 |
| $\theta,\; \dot\theta$ | 等效虚拟腿相对竖直向上的倾角与角速度 | $\mathrm{rad},\; \mathrm{rad/s}$ | 前倾为正 |
| $\phi,\; \dot\phi$ | 机身绝对 Pitch 角（非相对腿关节角）与角速度 | $\mathrm{rad},\; \mathrm{rad/s}$ | 抬头前倾为正 |
| $T_w$ | 双轮等效驱动力矩 | $\mathrm{N\cdot m}$ | 驱动车轮向前滚为正 |
| $T_p$ | 髋关节等效转矩 | $\mathrm{N\cdot m}$ | 作用于腿使 $\theta$ 增大为正；反作用作用于机身取负 |
| $r, L, a, b$ | 轮半径、轮轴至髋长、轮轴至腿质心距、髋至机身质心距 | $\mathrm{m}$ | 本章固定 $L$，质心假设落在杆参考轴上 |

![六状态轮腿坐标系、受力与状态定义](../../assets/figures/wheel_leg_kinematics_fbd.svg)

> **核心结论**：状态向量次序全程锁死为 **$x = [\theta, \dot\theta, s, \dot s, \phi, \dot\phi]^T$**，且 $\phi$ 取机身**绝对 Pitch 角**（直连 IMU 且让 $K_{\mathrm{grav}}$ 保持对角阵）；第 6 节教学参数**未经实机标定绝不能直接烧进真机**。

坐标与符号体系固定后，下一步即需导出惯量阵 $M_0$ 与重力刚度阵 $K_{\mathrm{grav}}$。若对车轮、摆腿与机身分别列写牛顿—欧拉方程，轮轴与髋关节处的内部约束力会令代数消元异常繁琐；第 3 节转而采用拉格朗日能量法，直接通过标量动能 $T$ 与势能 $V$ 绕开全部内约束力。

## 3. 拉格朗日能量建模：总动能与重力势能

本节目标清晰单一：**仅通过标量总动能 $T$ 与总势能 $V$ 刻画轮腿系统的惯性耦合与重力效应**，为第 4 节系统化提取 $M_0$ 与 $K_{\mathrm{grav}}$ 奠定基础。

### 3.1 各部件质心速度与惯性耦合来源

算动能 $\frac{1}{2}mv^2$ 必须先知道腿质心和机身质心的线速度。以轮轴 $W$ 为基准写出坐标并求时间导数：

$$
\begin{aligned}
x_H &= s + L\sin\theta, & z_H &= L\cos\theta \\
x_l &= s + a\sin\theta, & z_l &= a\cos\theta \\
x_b &= s + L\sin\theta + b\sin\phi, & z_b &= L\cos\theta + b\cos\phi
\end{aligned}
$$

$$
\begin{aligned}
\dot x_l &= \dot s + a\cos\theta\,\dot\theta, & \dot z_l &= -a\sin\theta\,\dot\theta \\
\dot x_b &= \dot s + L\cos\theta\,\dot\theta + b\cos\phi\,\dot\phi, & \dot z_b &= -L\sin\theta\,\dot\theta - b\sin\phi\,\dot\phi
\end{aligned}
$$

观察 $\dot x_b$ 即可直观理解轮腿强耦合的物理本质：机身质心的水平速度同时受车轮平动 $\dot s$、腿部摆动 $\dot\theta$ 与机身俯仰 $\dot\phi$ 共同驱动。计算动能平方项时，必然衍生出交叉乘积项 $\dot s\dot\theta$、$\dot s\dot\phi$ 与 $\dot\theta\dot\phi$，这正是后续质量阵 $M_0$ 出现显著非对角耦合元素的根源。写明腿与机身的质心速度后，3.2 节补齐车轮的平动与自转能量，汇总整机总动能 $T$ 与总势能 $V$。

### 3.2 车轮等效质量折算与总能量汇总

计算车轮动能时，车轮同时存在水平平动（$\dot s$）与绕轴自转（$\omega_w$），但无需为此引入第四个独立坐标。在纯滚动无滑移假设下，满足运动学约束 $\omega_w = \dot s/r$，可直接将车轮转动惯量折算为**等效平移质量 $m_e$**：

$$
T_w = \frac{1}{2}m_w\dot s^2 + \frac{1}{2}I_w\left(\frac{\dot s}{r}\right)^2 = \frac{1}{2}\underbrace{\left(m_w + \frac{I_w}{r^2}\right)}_{m_e}\dot s^2
$$

接着写出腿和机身的动能（平动 + 绕质心转动）以及系统总势能（轮轴平跑高度不变，势能差为零）：

$$
\begin{aligned}
T_l &= \frac{1}{2}m_l\dot s^2 + m_l a\cos\theta\,\dot s\dot\theta + \frac{1}{2}(m_l a^2 + I_l)\dot\theta^2 \\
T_b &= \frac{1}{2}m_b\dot s^2 + m_b L\cos\theta\,\dot s\dot\theta + m_b b\cos\phi\,\dot s\dot\phi \\
&\quad + \frac{1}{2}m_b L^2\dot\theta^2 + m_b L b\cos(\theta-\phi)\dot\theta\dot\phi + \frac{1}{2}(m_b b^2 + I_b)\dot\phi^2 \\
V &= g(m_l a + m_b L)\cos\theta + m_b g b\cos\phi
\end{aligned}
$$

> **核心结论**：用拉格朗日能量法绕开全部内约束力；车轮纯滚动折算为**等效质量 $m_e = m_w + I_w/r^2$** 省掉多余自由度，机身水平速度交叉项 $\dot s\dot\theta, \dot s\dot\phi, \dot\theta\dot\phi$ 正是质量阵 **$M_0$ 强非对角耦合**的根源。

总动能 $T$ 与总势能 $V$ 虽已完备，但仍包含 $\cos\theta$、$\sin\theta$ 等非线性项，无法直接用于线性最优控制。第 4 节在直立平衡点附近将其线性化为常系数矩阵，引入广义力输入，最终组装出标准六状态空间矩阵 $(A, B)$。

## 4. 线性化、虚功输入与六状态矩阵组装

本节的核心目标是**导出连续状态空间矩阵 $(A, B)$**，按三个递进步骤完成：提取线性化质量阵与重力刚度阵（4.1）、由虚功原理导出广义力输入矩阵（4.2）、消去质量阵耦合并填装 6 维状态阵（4.3）。

### 4.1 直立点线性化：质量阵与重力刚度阵

在直立附近（$\theta \approx 0,\; \phi \approx 0$）取 $\cos(\cdot)\approx 1,\; \sin(\cdot)\approx(\cdot)$ 并略去速度二次小量（科氏离心项），动能化为二次型 $T \approx \frac{1}{2}\dot q^T M_0 \dot q$，势能负梯度化为重力刚度阵 $-\frac{\partial V}{\partial q} \approx K_{\mathrm{grav}} q$：

$$
\boxed{
M_0 = \begin{bmatrix}
m_e + m_l + m_b & m_l a + m_b L & m_b b \\
m_l a + m_b L & I_l + m_l a^2 + m_b L^2 & m_b L b \\
m_b b & m_b L b & I_b + m_b b^2
\end{bmatrix}
}
$$

$$
\boxed{
K_{\mathrm{grav}} = \begin{bmatrix}
0 & 0 & 0 \\
0 & g(m_l a + m_b L) & 0 \\
0 & 0 & m_b g b
\end{bmatrix}
}
$$

下表逐项对应 $M_0$ 各元素的动能来源与物理耦合含义：

| $M_0$ 矩阵元素 | 动能来源 | 物理耦合含义 |
|---|---|---|
| $M_{11}$ | $\dot s^2$ | 全车水平方向总等效平移惯量 |
| $M_{22}$ | $\dot\theta^2$ | 摆腿同时驱动腿质心与机身质心的等效转动惯量 |
| $M_{33}$ | $\dot\phi^2$ | 机身绕髋轴俯仰的转动惯量 |
| $M_{12}=M_{21},\; M_{13},\; M_{23}$ | 交叉速度乘积 | 平移—摆腿、平移—Pitch、摆腿—Pitch 强惯性耦合（非对角） |

得到刻画系统惯性与重力发散特性的 $M_0$ 与 $K_{\mathrm{grav}}$ 后，方程还缺少驱动输入项：轮电机力矩 $T_w$ 与髋电机力矩 $T_p$ 如何映射至三个广义坐标？4.2 节借助虚功原理导出广义力输入矩阵。

### 4.2 虚功原理导出广义力输入矩阵

轮电机力矩 $T_w$ 与髋电机力矩 $T_p$ 均属于作用在相邻构件之间的**内部反作用力矩**，凭直觉易混淆它们在 $s, \theta, \phi$ 三个方程中的符号与比例。借助**虚功原理**，只需写出各电机转子相对定子的虚位移并按广义虚位移合并同类项，即可无歧义地读出输入矩阵 $B_u$。

轮电机相对腿部的转角为 $s/r - \theta$，髋电机相对机身的转角为 $\theta - \phi$，总虚功为：

$$
\delta W = T_w\,\delta\!\left(\frac{s}{r} - \theta\right) + T_p\,\delta(\theta - \phi) = \frac{T_w}{r}\delta s + (-T_w + T_p)\delta\theta + (-T_p)\delta\phi
$$

由此直接读出广义力输入矩阵 $B_u$，并汇总三自由度二阶线性动力学（$b_0$ 表示可能存在的重心偏置常值广义力，理想对称模型取 $b_0 = 0$）：

$$
\boxed{
\begin{aligned}
\begin{bmatrix} Q_s \\ Q_\theta \\ Q_\phi \end{bmatrix} &= \underbrace{\begin{bmatrix} 1/r & 0 \\ -1 & 1 \\ 0 & -1 \end{bmatrix}}_{B_u} \begin{bmatrix} T_w \\ T_p \end{bmatrix}, \\
M_0\ddot q &= K_{\mathrm{grav}}q + B_u u + b_0
\end{aligned}
}
$$

至此，三自由度二阶动力学方程已完整建立。然而该方程仍为二阶形式，且左端存在非对角耦合质量阵 $M_0$，无法直接用于状态空间控制；4.3 节通过消去 $M_0$ 耦合将其转化为标准六状态一阶方程。

### 4.3 消去质量阵耦合与六状态矩阵填装

需严格区分 $B_u$ 与状态空间矩阵 $B$ 的物理量纲：$B_u$ 描述“电机力矩 $\to$ 广义力”，而状态空间方程需要“电机力矩 $\to$ 广义加速度”。由于 $M_0$ 为非对角耦合矩阵，任一电机施力都会同时激励三个自由度的加速度，因此必须先求解线性方程（数值实现推荐使用 `np.linalg.solve` 而非显式求逆）消去质量阵耦合：

$$
\begin{aligned}
D &= M_0^{-1}K_{\mathrm{grav}} \in \mathbb{R}^{3\times 3} && \text{（倾角偏移到广义加速度的重力放大阵）} \\
E &= M_0^{-1}B_u \in \mathbb{R}^{3\times 2} && \text{（电机力矩到广义加速度的控制效能阵）}
\end{aligned}
$$

由于 $K_{\mathrm{grav}}$ 第一列全零（水平位置 $s$ 不生重力矩），$D$ 第一列也全零。严格按锁死的六状态顺序 $x = [\theta, \dot\theta, s, \dot s, \phi, \dot\phi]^T$ 把位置导数恒等式放奇数行、加速度方程放偶数行，得到最终连续状态阵 $(A, B)$：

$$
\boxed{
\begin{aligned}
A &= \begin{bmatrix}
0 & 1 & 0 & 0 & 0 & 0 \\
d_{22} & 0 & 0 & 0 & d_{23} & 0 \\
0 & 0 & 0 & 1 & 0 & 0 \\
d_{12} & 0 & 0 & 0 & d_{13} & 0 \\
0 & 0 & 0 & 0 & 0 & 1 \\
d_{32} & 0 & 0 & 0 & d_{33} & 0
\end{bmatrix}, \\
B &= \begin{bmatrix}
0 & 0 \\
e_{21} & e_{22} \\
0 & 0 \\
e_{11} & e_{12} \\
0 & 0 \\
e_{31} & e_{32}
\end{bmatrix}
\end{aligned}
}
$$

> **核心结论**：$B_u$ 只是“力矩 $\to$ 广义力”，必须先解 **$M_0 D = K_{\mathrm{grav}}$、$M_0 E = B_u$** 消去惯性耦合，再把 $D, E$ 嵌入偶数行，才能组装出 LQR 所需的六状态 $(A, B)$。

获得连续线性模型 $(A, B)$ 后，若真机因重心偏置存在 $b_0 \ne 0$，绝对状态方程右侧仍保留常值强迫项 $g_0 = M_0^{-1}b_0$；此时直接套用标准 LQR 将引发持续稳态漂移。如何合法消除 $b_0$ 并求取静态前馈 $u_d$，正是第 5 节要解决的核心问题。

## 5. 重心偏置平衡：静态兼容线与相减消偏

本节的目标是**严密求解控制律 $u_k = u_d - K_d(x_k - x_d)$ 中的静态平衡工作点 $(x_d, u_d)$**，同时从数学上澄清一个典型工程误区：当重心存在偏置时，为何无法强行指定绝对竖直 $q_d = 0$ 并用最小二乘构造前馈力矩。

### 5.1 欠驱动静力平衡与静态兼容直线

令机器人绝对静止（$\dot q_d = 0,\; \ddot q_d = 0$），代入二阶动力学得到平衡前馈方程 $B_u u_d = -K_{\mathrm{grav}}q_d - b_0$。设 $K_{\mathrm{grav}} = \operatorname{diag}(0, k_\theta, k_\phi)$、$b_0 = [F_0, T_{\theta,0}, T_{\phi,0}]^T$，展开三行：

$$
\boxed{
\begin{aligned}
T_{w,d}/r + F_0 &= 0 && \text{（水平力平衡：平地 } F_0=0 \text{ 锁死 } T_{w,d}=0\text{）} \\
-T_{w,d} + T_{p,d} + k_\theta\theta_d + T_{\theta,0} &= 0 && \text{（腿部力矩平衡）} \\
-T_{p,d} + k_\phi\phi_d + T_{\phi,0} &= 0 && \text{（机身力矩平衡）}
\end{aligned}
}
$$

**三条方程却只有两个电机输入**：平地上车轮不能持续出力（否则车会加速跑掉，故 $T_{w,d} = 0$），后两式相加消去髋力矩 $T_{p,d}$ 后，强制要求静态平衡的腿角 $\theta_d$ 与机身角 $\phi_d$ 必须落在一条**静态平衡兼容直线**上：

$$
\boxed{k_\theta\theta_d + k_\phi\phi_d = -T_{\theta,0} - T_{\phi,0}}
$$

!!! info "独立算例隔离声明"
    本小节偏置算例专用于演示平衡兼容线与最小二乘残差（与第 6 节无偏置全模型独立，数值不可混用）。取 $r = 1,\; F_0 = 0,\; k_\theta = 10,\; k_\phi = 20,\; T_{\theta,0} = -2,\; T_{\phi,0} = 1$，得兼容线 $10\theta_d + 20\phi_d = 1$（即 $\phi_d = 0.05 - 0.5\theta_d,\; T_{p,d} = 2 - 10\theta_d$），以下三组严格静止解（$r_{\mathrm{eq}} = 0$）已由 `code/projects/test_projects_and_eng.py` 验算：

| 平衡方案 | $\theta_d$ (rad) | $\phi_d$ (rad) | $T_{w,d}$ (N·m) | $T_{p,d}$ (N·m) | 物理直观意义 |
|---|---:|---:|---:|---:|---|
| **A：腿竖直** | `0` | `0.05` | `0` | `2.0` | 腿立直，机身前倾用重力矩抵偏置 |
| **B：机身竖直** | `0.10` | `0` | `0` | `1.0` | 机身摆平，腿前探借重力分配补偿 |
| **C：居中平衡** | `0.06` | `0.02` | `0` | `1.4` | 腿与机身共同微小倾斜协同分担 |

从上表可见，只要工作点落在兼容线上，无论选取 A、B 还是 C 均可实现严格零残差静止。实践中常产生一个疑问：既然重心偏置不大，能否忽略兼容线约束，强行指定绝对竖直 $q_d = 0$ 并通过最小二乘求解近似前馈力矩 $u_{\mathrm{lsq}}$？5.2 节通过直接验算说明该方案不可行。

### 5.2 强取绝对竖直的最小二乘残差陷阱

若无视兼容线强行指定 $q_d = 0$，引入量纲平衡阵 $W = \operatorname{diag}(r, 1, 1)$ 做最小二乘拟合 $\min_{u_d}\frac{1}{2}\|W B_u u_d - W(-b_0)\|_2^2$，可求得 $u_{\mathrm{lsq}} = [-1/3,\; 4/3]^T\ \mathrm{N\cdot m}$。表面上得到了一组前馈力矩，但代回原平衡方程校验残差即可发现其根本缺陷：

$$
r_{\mathrm{eq}} = W B_u u_{\mathrm{lsq}} - W(-b_0) = \begin{bmatrix} -1/3 \\ -1/3 \\ -1/3 \end{bmatrix} \ne 0
$$

残差非零表明三个自由度上的合外力与合力矩并未抵消，静态加速度 $\ddot q \ne 0$，物理上系统无法保持静止。若将这一非平衡工作点送入纯状态反馈 LQR，残余强迫项将导致系统持续漂移，或迫使车体自发倾斜回兼容线上重新寻找平衡。下图直观对比了 5.1 节兼容线上的严格静止解 A/B/C 与 5.2 节强取 $q_d=0$ 产生的非零残差几何：

![静态平衡兼容线 A/B/C 与不兼容最小二乘残差几何](../../assets/figures/wheel_leg_equilibrium_line.svg)

认清“强取竖直必留残差”的物理边界后，5.3 节展示如何在合法的兼容平衡点上精确消去偏置 $b_0$。

### 5.3 兼容点相减消偏与 LQR 齐次误差方程

唯有选定**严格落在兼容线上（$r_{\mathrm{eq}} = 0$）的平衡点 $(q_d, u_d)$**，将真实动力学与静态平衡方程相减，才能合法、干净地消去常值偏置项：

$$
M_0\ddot q = K_{\mathrm{grav}}(q - q_d) + B_u(u - u_d) + (b_0 - b_0)
$$

常值偏置 $b_0$ 至此精确抵消。定义状态误差 $e = x - x_d$ 与控制修正量 $\delta u = u - u_d$，即可得到标准 LQR 所需的齐次误差方程 $\dot e = Ae + B\delta u$，最终下发给执行器的总力矩由“静态前馈 + 动态反馈”共同构成：

$$
\boxed{u_k = u_d - K_d(x_k - x_d)}
$$

> **核心结论**：3 方程 2 电机强制平衡姿态必须落在**静态平衡兼容线 $k_\theta\theta_d + k_\phi\phi_d = -T_{\theta,0} - T_{\phi,0}$** 上；强取 $q_d=0$ 做最小二乘必留非零残差导致漂移，唯有在兼容点作差才能精确消去 $b_0$ 得到 **$u_k = u_d - K_d(x_k - x_d)$**。

至此，连续模型 $(A, B)$ 与静态平衡点 $(x_d, u_d)$ 均已确定，最后一步是在 1 ms 嵌入式控制周期下求解稳定的离散增益 $K_d$。第 6 节结合一组完整参数给出端到端数值算例。

## 6. 1 ms 精确 ZOH 离散化与 DARE 数值算例

本节围绕**从物理参数到单拍电机力矩的全链路数值验证**展开，阐明嵌入式控制必须采用 $8\times 8$ 增广矩阵指数精确 ZOH 离散化与离散 DARE 的原因，并给出基于单位圆极点的稳定性验收判据。

### 6.1 1 ms 精确 ZOH 离散化与全链路算例

嵌入式控制器每个周期 $T_s = 1\ \mathrm{ms}$ 内通过零阶保持器（ZOH）维持力矩不变，输入在整个周期里经 $e^{A\tau}$ 持续累积。将 $A\in\mathbb{R}^{6\times 6}$ 与 $B\in\mathbb{R}^{6\times 2}$ 拼成 $8\times 8$ 增广块矩阵并求一次矩阵指数，即可同时得到精确 $(A_d, B_d)$：

$$
\exp\!\left(\begin{bmatrix} A & B \\ 0 & 0 \end{bmatrix} T_s\right) = \begin{bmatrix} A_d & B_d \\ 0 & I_2 \end{bmatrix}
$$

再用 $(A_d, B_d)$ 解离散 Riccati 方程（DARE），能彻底避免一阶欧拉近似与连续增益 $K_c$ 在采样周期变大时退化失稳。

取理想对称无偏置教学参数（$b_0 = 0,\; x_d = 0,\; u_d = 0$，均为标准 SI 单位 $\mathrm{kg},\; \mathrm{kg\cdot m^2},\; \mathrm{m},\; \mathrm{m/s^2}$）：
$m_w = 0.6,\; I_w = 0.016,\; r = 0.06$；$m_l = 4.0,\; I_l = 0.06,\; a = 0.11$；$m_b = 20.0,\; I_b = 0.5,\; L = 0.15,\; b = 0.05$；$g = 9.8,\; T_s = 0.001\ \mathrm{s}$。以下全部结果经 `test_wheel_leg_full_model_zoh_dare_and_eigenvalues` 复核（误差 $< 10^{-5}$）：

**（1）轮等效质量与二阶核心阵**：$m_e = 5.044444\ \mathrm{kg}$；

$$
\begin{aligned}
M_0 &\approx \begin{bmatrix} 29.044444 & 3.44 & 1.00 \\ 3.44 & 0.5584 & 0.15 \\ 1.00 & 0.15 & 0.55 \end{bmatrix}, \\
K_{\mathrm{grav}} &= \begin{bmatrix} 0 & 0 & 0 \\ 0 & 33.712 & 0 \\ 0 & 0 & 9.8 \end{bmatrix}, \\
B_u &= \begin{bmatrix} 16.666667 & 0 \\ -1 & 1 \\ 0 & -1 \end{bmatrix}
\end{aligned}
$$

**（2）连续六状态阵关键项**：$A_{21} \approx 226.198509$、$A_{65} \approx 19.254495$、$B_{21} \approx -19.718957$、$B_{62} \approx -2.375483$；

**（3）1 ms 精确 ZOH 离散化**：$A_d(1,1) \approx 1.00011310$、$A_d(2,1) \approx 0.22620705$、$B_d(2,1) \approx -0.019719700$；

**（4）DARE 离散最优增益 $K_d$**（$Q_c = \operatorname{diag}(300,20,80,10,400,20),\; R_c = \operatorname{diag}(0.5,0.5),\; Q_d = T_s Q_c,\; R_d = T_s R_c$）：

$$
\boxed{
K_d \approx \begin{bmatrix}
-50.325723 & -8.142296 & -11.780815 & -14.059375 & -18.242661 & -4.649377 \\
13.813084 & 1.906854 & 1.073186 & 0.741066 & -35.942516 & -8.089034
\end{bmatrix}
}
$$

**（5）单拍出力与单位圆极点验收**：当测量误差 $e_k = [0.01,\; 0.10,\; 0.02,\; 0.03,\; -0.01,\; -0.04]^T$，本拍输出控制力矩：

$$
\boxed{u_k = -K_d e_k \approx \begin{bmatrix} 1.606483 \\ -1.055498 \end{bmatrix}\ \mathrm{N\cdot m}}
$$

检验离散闭环阵 $(A_d - B_d K_d)$ 的六个特征值：$0.873792,\; 0.985517,\; 0.998752\pm 0.001049i,\; 0.995829,\; 0.995539$，模长全部严格小于 $1$（最大模 $0.998752 < 1$），全部落在 $z$ 平面单位圆内，证明 1 ms 离散闭环渐近稳定。

![1ms 离散 LQR 闭环极点分布与单位圆稳定检验](../../assets/figures/wheel_leg_lqr_poles.svg)

> **核心结论**：单片机 1 ms 周期必须用 **$8\times 8$ 增广矩阵指数精确 ZOH + 离散 DARE** 求解 $K_d$，且验收唯一硬判据是 $(A_d - B_d K_d)$ **全部 6 个特征值模严格小于 1**（本算例最大模 $0.998752 < 1$）。

### 6.2 变腿长增益调度与底层 VMC 分工接口

至此，固定腿长 $L$ 下的 $u_k = u_d - K_d(x_k - x_d)$ 已完成端到端数值求解并通过单位圆极点验收。在将该控制律部署至具备起蹲与越障能力的实体轮腿机器人前，还需衔接两项关键工程接口：

- **变腿长增益调度 $K(L)$**：由于质量阵 $M_0$ 显式包含 $L$ 与 $L^2$，腿部伸缩会引起 $A(L), B(L)$ 显著漂移，单一固定增益 $K_d$ 在高腿位易阻尼不足、在低腿位易产生高频振荡。工程标准做法是在离线阶段按离散腿长 $L_j$ 批量求解 $K_d(L_j)$，在线依据实时腿长进行多项式拟合或查表插值；同时需注意，各冻结腿长单点特征值位于单位圆内并不自动保证快速切换稳定，剧烈起蹲时须限制腿长变化率或开展共同 Lyapunov 稳定性验证。
- **LQR 与底层腿部 VMC 的分工映射**：六状态 LQR 工作在“虚拟等效倒立摆”降维空间中，负责确定宏观平衡广义力 $[T_w, T_p]^T$；将轴向支撑力 $F_l$（控制机身高度）与摆动力矩 $T_p$（控制俯仰平衡）组成的虚拟广义力 $w_v = [F_l,\; T_p]^T$ 分配至真实髋/膝关节物理电机时，需交由底层腿部虚拟模型控制 $\tau_a = J_v^T w_v$（其中 $J_v$ 为虚腿极坐标雅可比）完成执行器映射。

## 7. 易混概念与工程红线

| 常见误区 | 工程与数学事实纠偏 |
|---|---|
| 导出 $A, B$ 就等于做完 LQR | 只完成了被控对象建模；还需设 $(Q, R)$ 求解 Riccati 与检查闭环特征值 |
| $Q$ 惩罚状态矩阵 $A$，$R$ 惩罚输入矩阵 $B$ | $Q$ 惩罚状态误差向量 $e$，$R$ 惩罚控制修正量 $\delta u$ |
| 误差 $e=0$ 电机肯定输出 $0$ | 反馈修正 $-Ke = 0$，但静态支撑前馈 $u_d$ 在偏心或倾角平衡时非零 |
| 最小二乘算出的 $u_d$ 一定能让机器人静止 | 不兼容工作点下残差 $r_{\mathrm{eq}} \ne 0$，会遗留持续强迫漂移项 |
| 静态可平衡就意味着动态稳定 | 静态均衡仅保证 $\ddot q = 0$ 的平衡点存在性，动态稳定须看闭环极点实部或模 |
| $M_0$ 是三个部件质量排成的对角阵 | 平移与摆腿/俯仰共有非对角强耦合元素 |
| $B_u$ 与六状态 $B$ 是同一个矩阵 | $B_u$ 是 $3\times 2$ 广义力映射阵，需左乘 $M_0^{-1}$ 并嵌入 $6\times 2$ 状态阵 $B$ |
| $A_d = I + AT_s$ 是精确离散化 | 它仅是一阶前向欧拉近似；精确 ZOH 为 $A_d = e^{AT_s}$ |
| $B_d = BT_s$ 总是准确 | 输入在整个周期内持续作用，精确 ZOH 为 $B_d = \int_0^{T_s} e^{A\tau}B\,d\tau$ |
| 连续增益 $K_c$ 能直接替换离散增益 $K_d$ | CARE 与 DARE 方程不同，尤其低频或大采样周期控制中存在明显偏差 |
| 离散闭环稳定检查特征值实部 $< 0$ | 离散稳定判据是全部特征值模 $|\lambda_i| < 1$（位于单位圆内） |
| $\delta u$ 就是下发给电机的总力矩 | $\delta u$ 是相对平衡前馈的偏离修正，总力矩是 $u = u_d + \delta u$ |
| 把 $R$ 调大就可以保证力矩永不超硬件极限 | $R$ 只是二次代价软惩罚；电机物理安全限幅仍需硬饱和钳位 |
| 任何姿态都能用两个电机静止保持 | 三个自由度平衡与两个输入之间存在线性兼容约束 |

## 8. 自测题

1. 在固定次序 $x = [\theta, \dot\theta, s, \dot s, \phi, \dot\phi]^T$ 下，为什么 $A$ 矩阵第一行第二列恒为 `1` 且完全不依赖任何电机或连杆物理参数？
2. 为什么质量矩阵 $M_0$ 中会出现 $M_{12} = m_l a + m_b L$ 这样的非对角项？
3. 由 $M_0\ddot q = K_{\mathrm{grav}}q + B_u u$，为什么要先求解 $M_0 D = K_{\mathrm{grav}}$、$M_0 E = B_u$ 才能组装 $A, B$？
4. 若在偏置教学算例 $10\theta_d + 20\phi_d = 1$ 中取 $\theta_d = 0.06\ \mathrm{rad}$，对应的唯一兼容机身倾角 $\phi_d$ 与前馈转矩 $T_{p,d}$ 是多少？
5. 当机器人精确停在兼容平衡点 $x = x_d$ 时，控制律 $u = u_d - K(x - x_d)$ 中的反馈修正量与总电机输出分别是多少？
6. 为什么从实际动力学减去严格平衡点方程后常值偏置 $b_0$ 消失？若静态前馈残差非零，还能直接删去吗？
7. 为什么零阶保持（ZOH）离散化中的输入矩阵 $B_d$ 必须通过积分计算，而不是简单写为 $B T_s$？
8. 若 1 ms 离散闭环极点中出现 $1.02$，这个数字控制系统还渐近稳定吗？为什么？
9. 离散增益 $K_d$ 与连续增益 $K_c$ 分别由什么方程求得？二者有何核心差异？

??? info "自测参考解析（点击展开核对）"
    1. 因为第一行对应运动学恒等式 $\frac{d\theta}{dt} = \dot\theta$，与任何动力学参数无关。
    2. 轮轴平移速度 $\dot s$ 与等效腿摆动角速度 $\dot\theta$ 共同贡献腿质心和机身质心的水平速度，总动能平方展开后必然出现 $\dot s\dot\theta$ 交叉项。
    3. 六状态矩阵 $B$ 描述的是“力矩到状态导数（加速度）”的映射，而 $B_u$ 仅描述“力矩到广义力”的映射；必须左乘 $M_0^{-1}$（通过线性方程求解）消去惯性耦合才能得到状态空间方程。
    4. 由兼容线解得 $\phi_d = (1 - 10\times 0.06)/20 = 0.02\ \mathrm{rad}$；对应前馈髋关节转矩 $T_{p,d} = 2 - 10\times 0.06 = 1.4\ \mathrm{N\cdot m}$。
    5. 反馈修正量 $\delta u = -K(x - x_d) = 0$，但总控制输出为静态支撑前馈 $u = u_d$（上例中需持续输出 $1.4\ \mathrm{N\cdot m}$ 抵消重心偏置）。
    6. 原动力学与严格平衡方程含有完全相同的常值偏置项 $b_0$，作差后精确抵消；若前馈残差 $r_{\mathrm{eq}} \ne 0$，作差后会遗留常值强迫漂移项，不能直接删除。
    7. 零阶保持下控制输入在一个采样周期 $T_s$ 内保持常值持续作用，其对状态的影响经系统矩阵指数 $e^{A\tau}$ 持续传播与累积，因此精确表达式为 $B_d = \int_0^{T_s} e^{A\tau}B\,d\tau$，$B T_s$ 仅为一阶欧拉近似。
    8. 不稳定：离散系统渐近稳定要求全部特征值模严格小于 $1$，而 $|1.02| > 1$ 位于单位圆外，对应模态将随采样步数指数发散。
    9. $K_d$ 由离散代数 Riccati 方程（DARE）求得，$K_c$ 由连续代数 Riccati 方程（CARE）求得；两者的系统模型、代价函数形式与增益解析式均不同，采样周期较大时不可直接混用。

## 9. 数值核验入口与参考资料

### 9.1 同仓数值单元测试入口

第 6 节理想六状态教学模型与第 5 节偏置兼容线算例（生成的教学数值不可直接用于真机控制）均已归档至独立测试脚本 `code/projects/test_projects_and_eng.py`，直接运行对应测试用例即可复算全部矩阵与单位圆极点：

- `test_wheel_leg_equilibrium_compatibility_and_lsq_residual`：核验静态平衡兼容线 A/B/C 三组零残差解与不兼容最小二乘非零残差；
- `test_wheel_leg_full_model_zoh_dare_and_eigenvalues`：核验 $M_0, K_{\mathrm{grav}}, B_u$、连续 $(A, B)$、1 ms $8\times 8$ 精确 ZOH $(A_d, B_d)$、CARE/DARE 增益 $K_c/K_d$、单拍力矩 $u_k$ 与闭环特征值模长。

### 9.2 公开参考资料与后续学习路线

后续按顺序推进：变腿长下的 $A(L), B(L), K(L)$ 与增益调度 $\to$ 六状态与传感器融合状态估计接口 $\to$ 机构 VMC / 实际关节力矩映射 $\to$ MPC 约束控制。

- 原学习底稿：个人早期运动控制原始笔记《LQR》（第 1–9、11、14–19 章及附录 A）
- Russ Tedrake, *Underactuated Robotics — Linear Quadratic Regulators*：[underactuated.mit.edu/lqr.html](https://underactuated.mit.edu/lqr.html)
- Russ Tedrake, *Underactuated Robotics — Acrobots, Cart-Poles, and Quadrotors*：[underactuated.mit.edu/acrobot.html](https://underactuated.mit.edu/acrobot.html)
- MathWorks `lqr` / `dlqr` 文档：[lti.lqr.html](https://www.mathworks.com/help/control/ref/lti.lqr.html)、[lti.dlqr.html](https://www.mathworks.com/help/control/ref/lti.dlqr.html)
- SciPy `solve_continuous_are` / `solve_discrete_are` 文档：[solve_continuous_are](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.solve_continuous_are.html)、[solve_discrete_are](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.solve_discrete_are.html)
- Lynch & Park, *Modern Robotics — Statics of Open Chains*：[5-2-statics-of-open-chains](https://modernrobotics.northwestern.edu/nu-gm-book-resource/5-2-statics-of-open-chains/)
