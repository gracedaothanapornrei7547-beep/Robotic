# 正运动学与 DH 参数

!!! abstract "本章定位"
    - **解决什么问题**：把电机编码器读出的关节角 $q \in \mathbb{R}^n$，沿着“**旋转矩阵按列投影 → $SE(3)$ 齐次连乘与求逆 → 标准 DH / Craig MDH 四参数建系 → 2R 与 UR5e 数值手算验证**”这条链条，稳定换算成末端三维位姿 $T_{0,\mathrm{TCP}} \in SE(3)$ 与各级关节轴 $(z_{i-1}, p_{i-1})$。
    - **范围与前置**：前置 [SO(3)/SE(3) 与李代数扰动](../../01_数学基础/3.空间数学与李群李代数/SO3与SE3李代数扰动.md)；正文限定刚体串联正运动学（FK）纯几何递推（闭链五杆见 [闭链动力学与 MPC+WBC 核心算法](../../09_个人项目集合/2.十二自由度并联腿四足/闭链动力学与MPC_WBC核心算法.md)），数值算例均在 `code/kinematics/test_fk_ik.py` 通过双精度核验。
    - **下游衔接**：FK 同步递推出的每级转轴 $z_{i-1}$、原点 $p_{i-1}$ 与姿态 $R_{0i}$，直接输入 [逆运动学与奇异性](逆运动学与奇异性.md)、[雅可比矩阵 Jacobian](../2.微分运动学与静力学/雅可比矩阵Jacobian.md) 与 [拉格朗日动力学](../4.刚体动力学与递归算法/拉格朗日动力学.md)。

## 1. 全章主线：为什么正运动学是运动控制的底层输入

电机编码器只能读出关节空间角度 $q \in \mathbb{R}^n$，而抓取位姿、避障点云与足端接触法向全定义在三维任务空间 $SE(3)$ 中。正运动学（Forward Kinematics, FK）不仅要回答“末端在哪、朝向哪方”，还必须同步递推出每一级转轴 $z_{i-1}$ 与关节原点 $p_{i-1}$——它们是后续雅可比矩阵、数值 IK 与动力学质心计算的共同起点。

围绕“如何把 $n$ 个关节角组装成一套可写进代码的标准化连乘公式 $T_{0,n} = A_1 A_2 \cdots A_n$”，全章分三步递进：

- **§3.1 旋转矩阵按列读取**：先解决单根连杆“朝向怎么表达、局部向量怎么投影到父系”，记住“第 $j$ 列即子系第 $j$ 轴”即可免背公式。
- **§3.2 $SE(3)$ 齐次连乘与求逆**：再把旋转和平移打包进 $4\times 4$ 矩阵，解决多连杆串联的嵌套平移 $p_1 + R_1 p_2$ 与逆变换 $-R^T p$。
- **§3.3 标准 DH 与 Craig MDH 建系**：最后用两条公法线约束把 6 自由度压缩为 4 参数，消除多人建系不统一的问题，并在 **§4** 用 2R 和 UR5e 零位手算验算。

## 2. 符号与维度约定

| 符号 | 维度 | 物理或几何含义 | 单位 |
|---|---|---|---|
| $q$ | $n\times 1$ | 关节空间位置向量 | $\mathrm{rad}$ 或 $\mathrm{m}$ |
| ${}^A R_B$ | $3\times 3$ | $B$ 系相对 $A$ 系的旋转矩阵（属于 $SO(3)$） | 无量纲 |
| ${}^A p_B$ | $3\times 1$ | $B$ 系原点在 $A$ 系下的平移向量 | $\mathrm{m}$ |
| ${}^A T_B$ | $4\times 4$ | $B$ 系相对 $A$ 系的齐次变换矩阵（属于 $SE(3)$） | 混合 |
| $\theta_i, d_i, a_i, \alpha_i$ | 标量 | 连杆偏角、偏距、连杆长、扭角 | $\mathrm{rad}, \mathrm{m}$ |

## 3. 核心推导与参数化建模

### 3.1 旋转矩阵：列的物理意义

要描述串联连杆在三维空间中的位姿，第一步必须解决“朝向如何表示、局部向量如何换算到基座系”。**旋转矩阵**正是用来表达刚体姿态并完成坐标轴对齐的基础工具；理解其“按列读取”的几何含义后，无需死背公式就能直接写出或读懂任意姿态变换。设 $B$ 系三根单位坐标轴在 $A$ 系下的列向量分别为 ${}^A e_{Bx}, {}^A e_{By}, {}^A e_{Bz}$，则旋转矩阵直接由这三列拼成：

$$
\begin{aligned}
{}^A R_B &= \begin{bmatrix} {}^A e_{Bx} & {}^A e_{By} & {}^A e_{Bz} \end{bmatrix} \\
{}^A v &= {}^A R_B\, {}^B v
\end{aligned}
$$

其中<span class="ekf-key">第 $j$ 列是子系 $B$ 第 $j$ 根单位轴在父系 $A$ 下的坐标表达</span>，第 $i$ 行则是各 $B$ 系轴在 $A$ 系第 $i$ 根轴上的投影。旋转矩阵满足正交群约束 $R^T R = I_3,\; \det R = +1,\; R^{-1} = R^T$。

例如取 $R = \begin{bmatrix}0&0&1\\1&0&0\\0&1&0\end{bmatrix}$ 作用在 ${}^B v = [2,3,4]^T$ 上，逐列读取可知 $B$ 系局部 $X, Y, Z$ 轴分别指向 $A$ 系的 $Y, Z, X$ 轴，因此结果为 $2[0,1,0]^T + 3[0,0,1]^T + 4[1,0,0]^T = [4,2,3]^T$。下图直观展示了“按列读取”如何将子系三轴投影与矩阵列向量一一对应：

![旋转矩阵按列读取：B 系三轴在 A 系下的坐标投影](../../assets/figures/rot_matrix_columns_basis.svg)

绕基本坐标轴旋转角度 $\theta$（记 $c=\cos\theta,\; s=\sin\theta$）的基本旋转矩阵为：

$$
\begin{aligned}
R_x(\theta) &= \begin{bmatrix} 1 & 0 & 0 \\ 0 & c & -s \\ 0 & s & c \end{bmatrix} \\[6pt]
R_y(\theta) &= \begin{bmatrix} c & 0 & s \\ 0 & 1 & 0 \\ -s & 0 & c \end{bmatrix} \\[6pt]
R_z(\theta) &= \begin{bmatrix} c & -s & 0 \\ s & c & 0 \\ 0 & 0 & 1 \end{bmatrix}
\end{aligned}
$$

### 3.2 齐次变换与链式递推

仅有 $3\times 3$ 旋转矩阵只能描述连杆朝向，无法表达相邻关节原点之间的平移偏移；若将旋转与平移分开写作 $R_1(R_2 p + p_2) + p_1$，串联 6 轴时括号嵌套将极难维护。为此引入 $4\times 4$ **齐次变换矩阵**，将旋转与平移统一封装为一次线性矩阵乘法，使多级连杆的位姿传递简化为直接连乘 $T_{0n} = A_1 A_2 \cdots A_n$。将三维点补 $1$ 写成齐次坐标 $\tilde p = [p^T, 1]^T$：

$$
\begin{aligned}
{}^A T_B &= \begin{bmatrix} {}^A R_B & {}^A p_B \\ 0_{1\times 3} & 1 \end{bmatrix} \\[6pt]
\begin{bmatrix} {}^A p \\ 1 \end{bmatrix}
&= \begin{bmatrix} {}^A R_B & {}^A p_B \\ 0_{1\times 3} & 1 \end{bmatrix}
\begin{bmatrix} {}^B p \\ 1 \end{bmatrix} \\
&= \begin{bmatrix} {}^A R_B\, {}^B p + {}^A p_B \\ 1 \end{bmatrix}
\end{aligned}
$$

对连续两段变换 $T_1 = {}^0 T_1$ 与 $T_2 = {}^1 T_2$ 按分块矩阵规则相乘：

$$
\begin{aligned}
T_1 T_2
&= \begin{bmatrix} R_1 & p_1 \\ 0 & 1 \end{bmatrix}
\begin{bmatrix} R_2 & p_2 \\ 0 & 1 \end{bmatrix} \\
&= \begin{bmatrix} R_1 R_2 + p_1 \cdot 0 & R_1 p_2 + p_1 \cdot 1 \\ 0\cdot R_2 + 1\cdot 0 & 0\cdot p_2 + 1\cdot 1 \end{bmatrix} \\
&= \begin{bmatrix} R_1 R_2 & p_1 + R_1 p_2 \\ 0_{1\times 3} & 1 \end{bmatrix}
\end{aligned}
$$

右乘下一级连杆变换时，前一段累积姿态 $R_1$ 决定了局部平移 $p_2$ 在基座系下的真实方向；因此<span class="ekf-key">复合平移是 $p_1 + R_1 p_2$ 而非简单叠加 $p_1 + p_2$</span>。

同理，<span class="ekf-key">$SE(3)$ 逆变换的平移分量不是 $-p$，而是反解出的 $-R^T p$</span>（满足 $R p_{\mathrm{inv}} + p = 0$）。直接分块相乘并利用正交性 $R R^T = I_3$ 验证 $T T^{-1} = I_4$：

$$
\begin{aligned}
T^{-1} &= \begin{bmatrix} R^T & -R^T p \\ 0_{1\times 3} & 1 \end{bmatrix} \\[6pt]
T T^{-1}
&= \begin{bmatrix} R & p \\ 0 & 1 \end{bmatrix}
\begin{bmatrix} R^T & -R^T p \\ 0 & 1 \end{bmatrix} \\
&= \begin{bmatrix} R R^T & -R R^T p + p \\ 0 & 1 \end{bmatrix} \\
&= \begin{bmatrix} I_3 & 0_{3\times 1} \\ 0_{1\times 3} & 1 \end{bmatrix}
\end{aligned}
$$

![SE(3) 链式复合平移与逆变换平移 -R^T p 几何来源](../../assets/figures/se3_composition_and_inverse.svg)

### 3.3 标准 DH 与 Craig MDH 参数化

有了 $T_1 T_2$ 链式复合与 $T^{-1}$ 逆变换，还剩最后一个工程问题：一般三维刚体位姿有 $6$ 个自由度，若每级连杆都自由建系并手写 $4\times 4$ 矩阵，参数既冗余又不统一。**DH 参数化**通过相邻关节轴线及其公法线施加两条几何约束（$x_i \perp z_{i-1}$ 且两轴相交），<span class="ekf-key">仅用 $4$ 个参数即可唯一确定相邻连杆变换</span>。

| 参数 | 标准 DH（Standard DH）几何含义 |
|---|---|
| $\theta_i$ | 绕 $z_{i-1}$ 轴的旋转角（旋转关节对应变量） |
| $d_i$ | 沿 $z_{i-1}$ 轴的平移偏距（移动关节对应变量） |
| $a_i$ | 沿 $x_i$ 轴的平移长度（两相邻关节轴公法线长） |
| $\alpha_i$ | 绕 $x_i$ 轴的扭角（$z_{i-1}$ 到 $z_i$ 的转角） |

对任意串联机械臂从零建立标准 DH 坐标系只需按四步执行：先沿第 $i$ 关节运动轴确定 $z_{i-1}$；再取 $z_{i-1}$ 与 $z_i$ 的公法线交点为新原点 $O_i$（两轴相交则取交点，平行则取过 $O_{i-1}$ 的垂足）；接着令 $x_i$ 沿公法线由 $z_{i-1}$ 指向 $z_i$；最后由右手定则补齐 $y_i = z_i \times x_i$。正因标准 DH 把 $\{i\}$ 固连在连杆 $i$ 远端（关节 $i+1$ 处），而 Craig MDH 把 $\{i\}$ 固连在关节 $i$ 近端，两套约定的连杆长度与扭角下标恰好相差 $1$ 位（$a_i,\alpha_i$ 对应 $a_{i-1},\alpha_{i-1}$）。

标准 DH 相邻变换矩阵按“先绕/沿旧 $z_{i-1}$ 变换，再沿/绕新 $x_i$ 变换”即 $A_i^{\mathrm{DH}} = R_z(\theta_i) T_z(d_i) T_x(a_i) R_x(\alpha_i)$ 分两步连乘展开（记 $c_\theta = \cos\theta_i,\; s_\theta = \sin\theta_i,\; c_\alpha = \cos\alpha_i,\; s_\alpha = \sin\alpha_i$）：

$$
\begin{aligned}
R_z(\theta_i) T_z(d_i)
&= \begin{bmatrix}
c_\theta & -s_\theta & 0 & 0 \\
s_\theta & c_\theta & 0 & 0 \\
0 & 0 & 1 & d_i \\
0 & 0 & 0 & 1
\end{bmatrix} \\[6pt]
T_x(a_i) R_x(\alpha_i)
&= \begin{bmatrix}
1 & 0 & 0 & a_i \\
0 & c_\alpha & -s_\alpha & 0 \\
0 & s_\alpha & c_\alpha & 0 \\
0 & 0 & 0 & 1
\end{bmatrix}
\end{aligned}
$$

绕同一坐标轴的旋转与沿该轴的平移相互独立，故同轴螺旋对满足可交换律 $R_z(\theta_i) T_z(d_i) = T_z(d_i) R_z(\theta_i)$ 与 $T_x(a_i) R_x(\alpha_i) = R_x(\alpha_i) T_x(a_i)$；但 $z$ 轴螺旋对与 $x$ 轴螺旋对一般**不可交换**（当 $a_i \neq 0$ 或 $\alpha_i \neq 0$ 时交换顺序会改变连杆坐标系所在端）。将两个 $4\times 4$ 矩阵右乘合并，得到标准 DH 相邻变换闭式：

$$
\begin{aligned}
A_i^{\mathrm{DH}}
&= \left[R_z(\theta_i) T_z(d_i)\right]\left[T_x(a_i) R_x(\alpha_i)\right] \\
&= \boxed{
\begin{bmatrix}
c_\theta & -s_\theta c_\alpha & s_\theta s_\alpha & a_i c_\theta \\
s_\theta & c_\theta c_\alpha & -c_\theta s_\alpha & a_i s_\theta \\
0 & s_\alpha & c_\alpha & d_i \\
0 & 0 & 0 & 1
\end{bmatrix}
}
\end{aligned}
$$

Craig 改进 DH（MDH）则将坐标系 $\{i\}$ 固连在关节 $i$ 轴线近端，按 $A_i^{\mathrm{MDH}} = R_x(\alpha_{i-1}) T_x(a_{i-1}) R_z(\theta_i) T_z(d_i)$ 右乘展开（记 $c_\alpha = \cos\alpha_{i-1},\; s_\alpha = \sin\alpha_{i-1}$）：

$$
\begin{aligned}
A_i^{\mathrm{MDH}}
&= \left[R_x(\alpha_{i-1}) T_x(a_{i-1})\right]\left[R_z(\theta_i) T_z(d_i)\right] \\
&= \boxed{
\begin{bmatrix}
c_\theta & -s_\theta & 0 & a_{i-1} \\
c_\alpha s_\theta & c_\alpha c_\theta & -s_\alpha & -d_i s_\alpha \\
s_\alpha s_\theta & s_\alpha c_\theta & c_\alpha & d_i c_\alpha \\
0 & 0 & 0 & 1
\end{bmatrix}
}
\end{aligned}
$$

当相邻两关节轴线平行（$z_{i-1} \parallel z_i$，如 UR5e 的第 2、3 关节）时，公法线不唯一；工程上通常选取经过前一坐标系原点 $O_{i-1}$ 的公法线，使 $d_i = 0$ 以简化参数表。

![标准 DH 与 Craig 改进 DH 建系位置与变换顺序对照](../../assets/figures/sdh_vs_mdh_frames.svg)

整机末端位姿由逐级右乘得到：

$$
\begin{aligned}
T_{0i} &= T_{0,i-1} A_i \\
T_{0,\mathrm{TCP}} &= T_{0,\mathrm{flange}}\, T_{\mathrm{flange},\mathrm{TCP}}
\end{aligned}
$$

从左到右读 $T_{0n} = A_1 A_2 \cdots A_n$，等价于每次<span class="ekf-key">相对于当前随体局部坐标系右乘旋转与平移</span>；从最终矩阵结果读，则是把所有子连杆矢量先旋转对齐再在基座系下叠加。

至此整条正运动学计算链完全闭合：只需填入一张 $n\times 4$ 的 DH 参数表，循环连乘即可同步输出末端位姿与各级关节轴 $(z_{i-1}, p_{i-1})$，作为后续逆运动学与雅可比矩阵的直接输入。

!!! derivation "核心推导结论 · 正运动学连乘与 DH 建系要点"
    1. **复合与求逆法则**：$T_1 T_2$ 的平移分量为 $p_1 + R_1 p_2$，$T^{-1}$ 的旋转与平移分别为 $R^T$ 与 $-R^T p$。
    2. **标准 DH 与改进 MDH 差异**：标准 DH 遵循 $R_z(\theta_i) T_z(d_i) T_x(a_i) R_x(\alpha_i)$（坐标系固连在连杆远端），Craig MDH 遵循 $R_x(\alpha_{i-1}) T_x(a_{i-1}) R_z(\theta_i) T_z(d_i)$（坐标系固连在关节近端），两者下标差 $1$ 位且不可混套。

## 4. 数值手算验证

下面用平面 2R 与 UR5e 六轴零位两组算例逐级核验第 3 节的旋转累积与平移投影公式；两组算例均已在 `code/kinematics/test_fk_ik.py` 中双精度通过。

### 4.1 算例 A：平面二连杆（2R）正运动学

连杆长 $L_1 = 0.5\;\mathrm{m},\; L_2 = 0.4\;\mathrm{m}$（与后续动力学章节统一基准），$\alpha_i = 0,\; d_i = 0$。写出两级标准 DH 矩阵并相乘（记 $c_i=\cos q_i,\; s_i=\sin q_i$）：

$$
\begin{aligned}
A_1 &= \begin{bmatrix} c_1 & -s_1 & 0 & L_1 c_1 \\ s_1 & c_1 & 0 & L_1 s_1 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix} \\[6pt]
A_2 &= \begin{bmatrix} c_2 & -s_2 & 0 & L_2 c_2 \\ s_2 & c_2 & 0 & L_2 s_2 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix}
\end{aligned}
$$

将 $T_{02} = A_1 A_2$ 逐块展开，并利用三角和角公式合并：

$$
\begin{aligned}
T_{02}
&= \begin{bmatrix}
c_1 c_2 - s_1 s_2 & -(c_1 s_2 + s_1 c_2) & 0 & L_1 c_1 + L_2(c_1 c_2 - s_1 s_2) \\
s_1 c_2 + c_1 s_2 & -s_1 s_2 + c_1 c_2 & 0 & L_1 s_1 + L_2(s_1 c_2 + c_1 s_2) \\
0 & 0 & 1 & 0 \\
0 & 0 & 0 & 1
\end{bmatrix} \\[6pt]
&= \begin{bmatrix}
c_{12} & -s_{12} & 0 & L_1 c_1 + L_2 c_{12} \\
s_{12} & c_{12} & 0 & L_1 s_1 + L_2 s_{12} \\
0 & 0 & 1 & 0 \\
0 & 0 & 0 & 1
\end{bmatrix}
\end{aligned}
$$

代入算例角度 $q_1 = 90^\circ,\; q_2 = -90^\circ$（故 $q_1 + q_2 = 0^\circ$）：

$$
\begin{aligned}
p_e &= \begin{bmatrix} 0.5\cos 90^\circ + 0.4\cos 0^\circ \\ 0.5\sin 90^\circ + 0.4\sin 0^\circ \\ 0 \end{bmatrix}
= \begin{bmatrix} 0.4 \\ 0.5 \\ 0 \end{bmatrix}\;\mathrm{m} \\[6pt]
R_e &= R_z(0^\circ) = I_3
\end{aligned}
$$

注意 $q_2$ 是第二连杆相对于第一连杆延长线的转角，而非相对于基座 $x_0$ 轴。

![算例 A：平面二连杆（2R）正运动学构型](../../assets/figures/fk_2r_example_pose.svg)

### 4.2 算例 B：UR5e 六轴名义标准 DH 零位算例

采用名义标准 DH 表（单位：$\mathrm{m}$、角度制）：

| 关节 $i$ | $a_i$ | $d_i$ | $\alpha_i$ |
|---|---:|---:|---:|
| 1 | $0$ | $0.1625$ | $90^\circ$ |
| 2 | $-0.425$ | $0$ | $0^\circ$ |
| 3 | $-0.3922$ | $0$ | $0^\circ$ |
| 4 | $0$ | $0.1333$ | $90^\circ$ |
| 5 | $0$ | $0.0997$ | $-90^\circ$ |
| 6 | $0$ | $0.0996$ | $0^\circ$ |

在零位 $q = 0_{6\times 1}$ 且 $\theta_i = q_i = 0$ 下，$c_\theta = 1,\; s_\theta = 0$，相邻变换退化为 $A_i = T_z(d_i) T_x(a_i) R_x(\alpha_i)$。逐级按 $p_i = p_{i-1} + R_{0,i-1}[a_i,\; 0,\; d_i]^T$ 与 $R_{0,i} = R_{0,i-1} R_x(\alpha_i)$ 递推：

| 递推级 | 局部平移 $[a_i, 0, d_i]^T$ | 累积位置 $p_i$ ($\mathrm{m}$) | 累积姿态 $R_{0i}$ |
|---|---|---|---|
| $T_{01}$ | $[0,\; 0,\; 0.1625]^T$ | $[0,\; 0,\; 0.1625]^T$ | $R_x(90^\circ)$ |
| $T_{02}$ | $[-0.425,\; 0,\; 0]^T$ | $[-0.425,\; 0,\; 0.1625]^T$ | $R_x(90^\circ)$ |
| $T_{03}$ | $[-0.3922,\; 0,\; 0]^T$ | $[-0.8172,\; 0,\; 0.1625]^T$ | $R_x(90^\circ)$ |
| $T_{04}$ | $[0,\; 0,\; 0.1333]^T$ | $[-0.8172,\; -0.1333,\; 0.1625]^T$ | $R_x(180^\circ)$ |
| $T_{05}$ | $[0,\; 0,\; 0.0997]^T$ | $[-0.8172,\; -0.1333,\; 0.0628]^T$ | $R_x(90^\circ)$ |
| $T_{06}$ | $[0,\; 0,\; 0.0996]^T$ | $[-0.8172,\; -0.2329,\; 0.0628]^T$ | $R_x(90^\circ)$ |

最终末端法兰位置与旋转矩阵为：

$$
\begin{aligned}
p_6 &= \begin{bmatrix} -0.8172 \\ -0.2329 \\ 0.0628 \end{bmatrix}\;\mathrm{m} \\[6pt]
R_6 &= R_x(90^\circ) = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 0 & -1 \\ 0 & 1 & 0 \end{bmatrix}
\end{aligned}
$$

第 4 级沿局部 $+z_3$ 走 $0.1333\;\mathrm{m}$ 时，因前一级累积姿态 $R_{03} = R_x(90^\circ)$ 把局部 $+z_3$ 转到了基座 $-Y$ 方向，平移扣减在 $y$ 分量上；第 5 级同理因 $R_{04} = R_x(180^\circ)$ 把 $+z_4$ 转到基座 $-Z$ 方向，所以 $z$ 分量变为 $0.1625 - 0.0997 = 0.0628\;\mathrm{m}$。

![算例 B：UR5e 名义标准 DH 零位逐级平移与旋转累积路径](../../assets/figures/fk_ur5e_zero_pose_chain.svg)

## 5. 计算流程与代码核验

将上述递推整理为面向下游雅可比与动力学的工程数据流水线，并列出对应的自动化单元测试覆盖项：

![正运动学（FK）递推计算与下游数据分流](../../assets/figures/fk_pipeline.svg)

完整实现与双精度自动化校验见 `code/kinematics/test_fk_ik.py`：

| 验证项目 | 验证方法 | 当前状态 |
|---|---|---|
| DH / MDH 矩阵一致性 | 对比基本旋转平移连乘与解析闭式矩阵 | 已通过 `pytest`（误差 $<10^{-12}$） |
| 2R 算例 FK | 核验 $q=[90^\circ,-90^\circ]$ 输出 $p_e=[0.4,0.5,0]^T, R_e=I_3$ | 已通过 `pytest` |
| UR5e 零位算例 | 核验名义 DH 连乘输出 $p_6=[-0.8172,-0.2329,0.0628]^T$ | 已通过 `pytest` |
| 真实 URDF / MuJoCo 对齐 | Pinocchio 与 MuJoCo 统一基座与工具系对比 | 见模块 08 工程对齐章节 |

## 6. 机器人工程应用与建模约定选型

跨官方 URDF、厂商 DH 手册或控制器固件比对 FK 时，基座朝向（如绕 $Z$ 旋转 $180^\circ$）、关节零位偏置以及法兰/TCP 偏置往往不同，<span class="ekf-key">校验前必须先统一 `base_frame` 与 `tool_frame`</span>。

| 建模约定 | 建系规则与参数数 | 主要优势 | 典型适用场景与注意边界 |
|---|---|---|---|
| **标准 DH（SDH）** | $\{i\}$ 固连于第 $i$ 连杆远端，4 参数 | 工业机械臂手册最常见（UR、ABB、FANUC） | 仅适合单链串联臂；多分支树形机构建系歧义大 |
| **改进 DH（MDH）** | $\{i\}$ 固连于第 $i$ 关节近端，4 参数 | 关节 $i$ 轴线与 $\{i\}$ 重合，动力学递推自然 | 与 SDH 下标差 $1$ 位，绝不可直接混套参数表 |
| **URDF / MJCF** | 父子连杆固定 `origin`（6 参数）+ 关节轴 | 原生支持树形多支路（四足/人形）与物理仿真 | 参数冗余度高，与厂商 DH 手册比对须先对齐基座/TCP |
| **旋量指数积（PoE）** | 仅需零位 $T(0)$ 与世界系旋量轴 $S_i$ | 无需为每个连杆设局部坐标系，解析求导简洁 | 适合现代运动学库与参数标定，需熟练掌握 $\mathfrak{se}(3)$ |

### 与全章下游的数学直连

正运动学递推的副产物（每一级 $T_{0i}$ 的旋转矩阵 $R_{0i}$、第 3 列转轴 $z_{i-1}$ 与第 4 列原点 $p_{i-1}$）直接为后继所有章节提供底层输入：

- **直连 [雅可比矩阵 Jacobian](../2.微分运动学与静力学/雅可比矩阵Jacobian.md) 与 [逆运动学与奇异性](逆运动学与奇异性.md)**：把 $z_{i-1}$ 与 $p_{i-1}$ 填入 $J_i = [z_{i-1}\times(p_e - p_{i-1});\; z_{i-1}]$ 即得三维几何雅可比，进一步驱动数值 IK 迭代与虚功映射 $\tau = J^T F$。
- **直连 [拉格朗日动力学](../4.刚体动力学与递归算法/拉格朗日动力学.md) 与 [牛顿欧拉与 RNEA](../4.刚体动力学与递归算法/牛顿欧拉与RNEA.md)**：用 $R_{0i}$ 旋转连杆局部惯量张量 $I_{ci}^0 = R_{0i} I_{ci}^B R_{0i}^T$、用相邻变换 $A_i(q_i)$ 构造 Featherstone 空间变换矩阵 $X_i = \operatorname{Ad}_{A_i^{-1}}$，即无缝进入整个动力学求解链条。

## 7. 易混概念与工程红线

!!! warning "三类高频正运动学误区"
    1. **标准 DH 与 MDH 参数表混用**：两者坐标系固连在关节远端还是近端完全不同，参数下标也相差 $1$ 位，绝不可直接互套矩阵公式。
    2. **旋转矩阵左乘与右乘混淆**：绕固定世界系轴旋转需左乘，绕当前随体局部系轴旋转需右乘；逐列写入基向量时切勿误按行填写。
    3. **忽略基座与工具系偏置差异**：把不同手册/URDF 的输出差异直接判为代码 bug 前，先核对 `base_frame` 朝向、关节零位偏置及 `T_flange_TCP`。

## 8. 自测题

1. 为什么标准 DH 仅用 $4$ 个参数就能描述相邻刚体间的相对关系，而不违反刚体 $6$ 自由度常识？
2. 已知 $T_{01}, T_{12}$，为什么 $T_{02}$ 的平移部分是 $p_1 + R_1 p_2$ 而不是简单的 $p_1 + p_2$？
3. 为什么 $SE(3)$ 逆变换的平移分量是 $-R^T p$ 而非 $-p$？
4. 串联机械臂正运动学为什么不需要质量和转动惯量？

??? info "自测参考解析（点击展开核对）"
    - **第 1 题**：一般刚体有 $6$ 个自由度，但 DH 建系法施加了 $2$ 条几何约束——$x_i$ 轴垂直于 $z_{i-1}$ 轴且两者相交（取公法线），消去了 $2$ 个自由度，因此只需 $\theta_i, d_i, a_i, \alpha_i$ 这 $4$ 个参数即可唯一确定相邻变换。
    - **第 2 题**：$p_2$ 是在连杆坐标系 $\{1\}$ 下表达的平移向量，与基座系方向不同；必须先用前一级旋转矩阵 $R_1$ 将其投影回基座系，才能与 $p_1$ 相加得到 $p_1 + R_1 p_2$。
    - **第 3 题**：逆变换描述原点 $O_A$ 在 $B$ 系下的位置，由 $R p_{\mathrm{inv}} + p = 0$ 解得 $p_{\mathrm{inv}} = -R^T p$；只有把反向向量 $-p$ 再投影回 $B$ 系坐标轴，才能满足 $T T^{-1} = I_4$。
    - **第 4 题**：正运动学研究的是给定关节角 $q$ 后的纯粹几何位姿映射，不涉及力、力矩与加速度之间的因果关系，因此与质量、惯量无关。
