# CRBA 与 ABA 正动力学

!!! abstract "本章定位"
    - **解决什么问题**：补齐 RNEA 之外的另外两块递归动力学拼图——用 **CRBA** 借子树锁定惯量与分支稀疏性高速组装质量阵 $M(q)$，用 **ABA** 借空间 Schur 补三趟扫掠在 $O(n)$ 内直接解出正动力学加速度 $\ddot q$，并注入实机不可忽略的转子反射惯量。
    - **范围与前置**：前置 [拉格朗日动力学](拉格朗日动力学.md) 与 [牛顿欧拉与 RNEA](牛顿欧拉与RNEA.md)；正文聚焦无闭链、无接触约束的树形开链算法（带接触乘子求解见 [浮动基座全身动力学](../5.浮动基座与接触动力学/浮动基座全身动力学.md)），数值算例均在 `code/dynamics/test_rigid_body_dynamics.py` 通过双精度核验。
    - **下游衔接**：CRBA 组装的箭头型稀疏质量阵 $M(q)$ 直接输入 [浮动基座全身动力学](../5.浮动基座与接触动力学/浮动基座全身动力学.md) 的 WBC-QP，根节点锁定惯量 $\mathcal{I}_0^C$ 零额外开销导出 [质心动力学与 CMM](../5.浮动基座与接触动力学/质心动力学与CMM.md)。

## 1. 全章主线与 Featherstone 6D 空间向量代数

上一章 RNEA 解决了“已知加速度求力矩”，但控制与仿真还需要显式质量阵 $M(q)$ 和“已知力矩求加速度”。全章完全复用上一章的 6D 空间算子，按三步推进：

- **§2 CRBA（锁定子树组装 $M(q)$）**：先 $O(n)$ 聚合子树复合惯量 $\mathcal{I}_i^C$，再沿祖先链回传力旋量填满 $M(q)$，揭示四足 18 自由度箭头型块稀疏结构。
- **§3 ABA（自由消元 $O(n)$ 正动力学）**：从 2R 锁定 vs 自由惯量的 Schur 补直觉出发，导出单连杆 6D 反向消元、三趟扫掠流水线以及 `armature` 反射惯量注入。
- **§4–§5 复杂度选型与 2R 数值流水线**：明确 $n\le 12$ 选 CRBA、高自由度仿真选 ABA 的拐点，并在统一 2R 算例上验证锁定惯量 $0.47$ 经消元降至 $0.4167$ 后与 $M^{-1}\tau$ 精确一致。

在机器人仿真与控制中，刚体动力学方程 $M(q)\ddot q + h(q,\dot q) = \tau$ 对应三类高频计算任务，分别由三种递归算法承担：

| 算法名称 | 输入 | 输出 | 串联复杂度 | 核心工程用途 |
|---|---|---|---|---|
| **RNEA** | $q, \dot q, \ddot q$ | $\tau$（或 $h, G$） | $O(n)$ | 逆动力学前馈、重力/科氏偏置力计算 |
| **CRBA** | $q$ | $M(q)$ | $O(n^2)$ | OSC 惯量投影、WBC 动力学约束矩阵 |
| **ABA** | $q, \dot q, \tau$ | $\ddot q$ | $O(n)$ | 正动力学仿真积分、无约束前向预测 |

RNEA、CRBA 与 ABA 的现代高效实现（如 Pinocchio、RBDL、MuJoCo）统一建立在 **Featherstone 6D 空间向量代数** 之上：它把 3D 线运动与角运动合并记为单个 6D 向量，把复杂的 3D 平行轴定理与欧拉方程浓缩为紧凑的矩阵乘法。

### 1.1 复用上一章的 6D 空间算子与符号约定

本章完全沿用 [牛顿欧拉与 RNEA](牛顿欧拉与RNEA.md) 第 2.3 节已推导的 Featherstone 6D 空间算子（**角量在前、线量在后**：$v = [\omega;\; v_O]$，$f = [n;\; F]$，功率 $P = f^T v$ 坐标无关）。为方便直接对照 CRBA/ABA 递推公式，下文浓缩四组高频算子，并与上一章统一采用 $R = {}^p R_c$（子系相对父系姿态）与 $p = {}^p p_{p\to c}$（原点偏移）：

$$
\begin{aligned}
X_i &= {}^i X_{p(i)} = \begin{bmatrix} R^T & 0 \\ -R^T[p]_\times & R^T \end{bmatrix}, \\
X_i^T &= {}^p X_i^* = \begin{bmatrix} R & [p]_\times R \\ 0 & R \end{bmatrix}
\end{aligned}
$$

$$
\begin{aligned}
\operatorname{crm}(v) &= \begin{bmatrix} [\omega]_\times & 0 \\ [v_O]_\times & [\omega]_\times \end{bmatrix}, \\
\operatorname{crf}(v) &= -\operatorname{crm}(v)^T \\[6pt]
\mathcal{I}_i &= \begin{bmatrix} I_c + m[c]_\times[c]_\times^T & m[c]_\times \\ m[c]_\times^T & m I_3 \end{bmatrix}
\end{aligned}
$$

借助这组符号，单刚体 6D 动力学压缩为 $f_i^{\mathrm{net}} = \mathcal{I}_i a_i + \operatorname{crf}(v_i)\mathcal{I}_i v_i$；下文 CRBA 与 ABA 新增的树形递推中间量约定如下：

| 符号 | 维度 | 物理意义 |
|---|---|---|
| $S_i$ | $6\times 1$（单自由度关节） | 关节运动子空间轴（如绕 $z$ 旋转轴 $[0,0,1,0,0,0]^T$） |
| $X_i = {}^i X_{p(i)}$ | $6\times 6$ | 从父连杆 $p(i)$ 到连杆 $i$ 的空间运动变换 |
| $\mathcal{I}_i^C$ | $6\times 6$ | 锁定子树全部后续关节后的复合刚体空间惯量 |
| $\mathcal{I}_i^A, \bar{\mathcal{I}}_i$ | $6\times 6$ | 考虑下游关节自由运动后的铰接体惯量与消元修正惯量 |
| $p_i^A, \bar p_i$ | $6\times 1$ | 铰接体偏置力旋量与消元后投影偏置力 |
| $U_i, d_i, u_i$ | $6\times 1$, 标量, 标量 | ABA 单自由度消元中间量 |
| $c_i$ | $6\times 1$ | 空间科氏偏置加速度 $\operatorname{crm}(v_i)S_i\dot q_i$ |

## 2. CRBA：复合刚体算法与分支稀疏结构

### 2.1 从系统总动能推导质量矩阵元素

在 OSC、WBC 或带接触约束的动力学仿真中，仅靠 RNEA 算出偏置力 $h$ 还不够，控制器还必须显式拿到对称质量阵 $M(q)$。如果逐列调用 $n$ 次 RNEA 会重复扫掠整棵树 $n$ 遍；**复合刚体算法（CRBA）**利用“锁定下游子树为一块复合刚体”的思想，先用一次 $O(n)$ 反向扫掠聚合各子树惯量，再高效填满 $M(q)$。从系统总动能出发，各连杆动能之和为：

$$
T = \frac{1}{2}\sum_{k=1}^n v_k^T \mathcal{I}_k v_k = \frac{1}{2}\dot q^T M(q)\dot q
$$

若仅令第 $i$ 关节运动（$\dot q_i \neq 0$）而将其余全部关节锁定，则只有连杆 $i$ 及其子树 $\nu(i)$ 会随关节 $i$ 一起作刚性运动，且子树中任意连杆 $k \in \nu(i)$ 的速度均为 $v_k = {}^k X_i S_i \dot q_i$。由于动能标量与参考坐标系无关，当子连杆 $j$ 随父连杆 $i$ 刚性运动（$v_j = X_j v_i$）时，其子树动能满足 $\frac{1}{2} v_j^T \mathcal{I}_j^C v_j = \frac{1}{2} v_i^T (X_j^T \mathcal{I}_j^C X_j) v_i$，这正是空间惯量按合同变换 $X_j^T \mathcal{I}_j^C X_j$ 向上合并的原因。将全部子孙连杆的惯量叠加到连杆 $i$ 的坐标系，即得**复合刚体惯量** $\mathcal{I}_i^C$：

$$
\mathcal{I}_i^C = \sum_{k \in \nu(i)} ({}^k X_i)^T \mathcal{I}_k ({}^k X_i) = \mathcal{I}_i + \sum_{j \in \mathrm{children}(i)} X_j^T \mathcal{I}_j^C X_j
$$

<span class="ekf-key">按树形逆拓扑（叶 $\to$ 根）扫掠一遍即可合并全部子树复合刚体惯量 $\mathcal{I}_i^C$，耗时严格为 $O(n)$</span>。

### 2.2 虚拟单位加速度组装 $M(q)$

得到每个节点向下锁定的复合刚体惯量 $\mathcal{I}_i^C$ 后，如何将其转化为质量矩阵的各个元素 $M_{ij}$？利用动力学方程在零速零重力下的性质——令第 $i$ 关节产生单位加速度（$\ddot q = e_i$）时，各关节承受的反作用力矩恰好构成 $M(q)$ 的第 $i$ 列。具体地，构造虚拟单位激励（$\dot q = 0,\; g = 0,\; \ddot q = e_i$）：此时连杆 $i$ 及其整棵锁定子树以单位空间加速度 $S_i$ 整体加速，驱动整棵子树所需的空间力旋量为 $F = \mathcal{I}_i^C S_i$：

1. **对角元**：将该力旋量投影到关节 $i$ 自身运动轴，得 $M_{ii} = S_i^T F$。
2. **祖先链非对角元**：沿父指针 $k \leftarrow p(k)$ 向上回传该力旋量 $F \leftarrow X_m^T F$，并在每个祖先关节 $k$ 处投影，即得 $M_{ki} = M_{ik} = S_k^T F$。

下图直观展示了子树复合惯量向上聚合与力旋量沿祖先链回传的完整路径：

![CRBA 子树复合惯量聚合与祖先链力旋量回传路径](../../assets/figures/crba_subtree_and_ancestor_pass.svg)

### 2.3 树形分支稀疏性（Branch-Induced Sparsity）

上述回传过程只沿着节点 $i$ 的**祖先路径**向上传递：<span class="ekf-key">若关节 $i$ 与关节 $j$ 分属两条独立分支（互不为祖先），对应耦合元 $M_{ij} \equiv 0$</span>。

以 18 自由度浮动基座四足机器人为例，$M(q)$ 呈现经典的**箭头型（Arrowhead）块稀疏结构**：左上 $6\times 6$ 基座块与 4 条腿各自耦合，但前左腿、前右腿、后左腿、后右腿的 4 个 $3\times 3$ 关节块彼此严格解耦为零。Pinocchio 等现代动力学库在分解 $M(q)$ 时直接利用该分支稀疏性执行稀疏 $LDL^T$，显著降低高自由度分叉树的求解开销。下图直观呈现了四足 18 自由度质量矩阵的非零块分布：

![四足机器人 18 自由度质量矩阵 M(q)：树形分支诱导的箭头型块稀疏结构](../../assets/figures/crba_quadruped_arrowhead_sparsity.svg)

至此显式质量阵 $M(q)$ 的组装原理与分支稀疏结构已建立；若任务仅需前向仿真（已知力矩 $\tau$ 求加速度 $\ddot q$），则无需显式构造 $M(q)$，可直接转向下一节的 $O(n)$ 正动力学算法 ABA。

## 3. ABA：铰接体算法与空间反向消元

### 3.1 二连杆 Schur 补直观：锁定惯量 vs 自由惯量

为什么 CRBA 必须先算完整个 $M(q)$ 再做 $O(n^3)$ 分解，而 ABA 只需 $O(n)$ 就能直接给出 $\ddot q$？关键在于**把下游关节当成“锁定”还是“自由”**。

考虑二自由度净力矩方程 $M_{11}\ddot q_1 + M_{12}\ddot q_2 = u_1$、$M_{21}\ddot q_1 + M_{22}\ddot q_2 = u_2$（其中 $u = \tau - h$）。先由第二式解出 $\ddot q_2 = M_{22}^{-1}(u_2 - M_{21}\ddot q_1)$ 并代回第一式：

$$
\bigl(M_{11} - M_{12} M_{22}^{-1} M_{21}\bigr)\ddot q_1 = u_1 - M_{12} M_{22}^{-1} u_2
$$

括号内的<span class="ekf-key">Schur 补 $M_{11} - M_{12}M_{22}^{-1}M_{21}$ 严格小于锁定惯量 $M_{11}$</span>：当放松肘部挥动手臂时，小臂顺势向后摆动吸收了一部分角动量反作用，肩关节感受到的表观转动惯量随之下降。ABA 本质上就是沿着运动学树从末端到基座逐级执行<span class="ekf-key">空间 6D 版的块高斯消元（Schur 补）</span>。下图对比了锁定关节与释放关节两种情形下的表观惯量与加速度差异：

![锁定惯量 vs 自由铰接惯量（Schur 补物理直观）](../../assets/figures/aba_schur_locked_vs_free.svg)

### 3.2 单连杆铰接体方程的严格代数消元

将上一节“放开下游自由关节 = 对质量阵做 Schur 补”的直觉推广到任意 $n$ 自由度三维运动学树，即可导出单连杆 6D 空间版的反向消元公式——这是 ABA 将正动力学压至 $O(n)$ 的核心引擎。用数学归纳法假设连杆 $i$ 已消去了其下游全部自由子树，满足仿射**铰接体动力学方程**：

$$
f_i = \mathcal{I}_i^A a_i + p_i^A
$$

其中 $f_i$ 是父连杆通过关节 $i$ 施加给连杆 $i$ 的空间力旋量，而连杆 $i$ 的加速度由父连杆传导加速度 $a_i' = X_i a_{p(i)} + c_i$ 与本关节加速度叠加而成：$a_i = a_i' + S_i \ddot q_i$。

对上式左乘关节轴 $S_i^T$ 并代入关节驱动力矩投影关系 $S_i^T f_i = \tau_i$：

$$
\begin{aligned}
\tau_i &= S_i^T \mathcal{I}_i^A (a_i' + S_i\ddot q_i) + S_i^T p_i^A \\
&= (S_i^T \mathcal{I}_i^A S_i)\ddot q_i + S_i^T \mathcal{I}_i^A a_i' + S_i^T p_i^A
\end{aligned}
$$

定义三个局部中间量：$U_i = \mathcal{I}_i^A S_i \in \mathbb{R}^6$、标量投影惯量 $d_i = S_i^T U_i > 0$、局部净力矩残差 $u_i = \tau_i - S_i^T p_i^A$，即可显式解出 $\ddot q_i$：

$$
\ddot q_i = d_i^{-1}\bigl(u_i - U_i^T a_i'\bigr)
$$

再将 $\ddot q_i$ 代回 $f_i = \mathcal{I}_i^A a_i' + U_i \ddot q_i + p_i^A$，彻底消去 $\ddot q_i$：

$$
\begin{aligned}
f_i &= \mathcal{I}_i^A a_i' + U_i d_i^{-1}(u_i - U_i^T a_i') + p_i^A \\
&= \underbrace{\bigl(\mathcal{I}_i^A - U_i d_i^{-1} U_i^T\bigr)}_{\bar{\mathcal{I}}_i} a_i' + \bigl(p_i^A + U_i d_i^{-1} u_i\bigr) \\
&= \bar{\mathcal{I}}_i X_i a_{p(i)} + \underbrace{\bigl(p_i^A + \bar{\mathcal{I}}_i c_i + U_i d_i^{-1} u_i\bigr)}_{\bar p_i}
\end{aligned}
$$

通过 $X_i^T$ 将 $f_i$ 回传到父连杆 $p(i)$，父连杆收到的等效惯量与偏置力旋量分别为 $X_i^T \bar{\mathcal{I}}_i X_i$ 与 $X_i^T \bar p_i$，从而严格保持了父连杆同样满足 $f_{p(i)} = \mathcal{I}_{p(i)}^A a_{p(i)} + p_{p(i)}^A$ 的归纳形式。

### 3.3 完整 ABA 三趟 $O(n)$ 扫掠流程

将上一节的单连杆消元公式 $(\bar{\mathcal{I}}_i, \bar p_i)$ 串联到整棵运动学树，<span class="ekf-key">ABA 通过“正向速度 $\to$ 反向 Schur 补消元 $\to$ 正向加速度回代”三趟 $O(n)$ 扫掠直接输出 $\ddot q$</span>：

1. **Pass 1（前向运动学与初始化，根 $\to$ 叶）**：递推 $v_i = X_i v_{p(i)} + S_i \dot q_i$ 与 $c_i = \operatorname{crm}(v_i)S_i\dot q_i$；初始化 $\mathcal{I}_i^A = \mathcal{I}_i$、$p_i^A = \operatorname{crf}(v_i)\mathcal{I}_i v_i - f_{\mathrm{ext},i}$。
2. **Pass 2（反向铰接体消元，叶 $\to$ 根）**：计算 $U_i = \mathcal{I}_i^A S_i$、$d_i = S_i^T U_i + I_{a,i}$、$u_i = \tau_i - S_i^T p_i^A$，消元得 $\bar{\mathcal{I}}_i = \mathcal{I}_i^A - U_i d_i^{-1} U_i^T$ 与 $\bar p_i = p_i^A + \bar{\mathcal{I}}_i c_i + U_i d_i^{-1} u_i$，累加至父节点：$\mathcal{I}_{p(i)}^A \mathrel{+}= X_i^T \bar{\mathcal{I}}_i X_i$、$p_{p(i)}^A \mathrel{+}= X_i^T \bar p_i$。
3. **Pass 3（前向加速度回代，根 $\to$ 叶）**：设基座虚拟重力加速度 $a_0 = [0_{3\times 1};\; -g_0]$，逐级回代 $a_i' = X_i a_{p(i)} + c_i$、$\ddot q_i = d_i^{-1}(u_i - U_i^T a_i')$、$a_i = a_i' + S_i\ddot q_i$。

![ABA 铰接体算法三趟 O(n) 正动力学扫掠流水线](../../assets/figures/aba_three_pass_pipeline.svg)

至此 CRBA 与 ABA 两大算法的纯刚体骨架均已完工；但在 MuJoCo/Isaac Lab 仿真或真机控制中，还有一个会直接决定数值稳定性的硬件参数必须注入。

### 3.4 电机转子反射惯量（Armature）的物理推导

实际机器人的关节由高速电机经减速比为 $N_i$ 的减速器驱动。若忽略转子随连杆平动的微弱交叉项，仅计入转子绕自身轴的高速自转动能（转子转动惯量为 $I_{r,i}$，角速度为 $N_i \dot q_i$）：

$$
T_{\mathrm{rotor},i} = \frac{1}{2} I_{r,i} (N_i \dot q_i)^2 = \frac{1}{2} \underbrace{\bigl(I_{r,i} N_i^2\bigr)}_{I_{a,i}}\dot q_i^2
$$

由此可见，折算到关节输出端的**反射惯量（Armature）**与减速比的**平方**成正比。对于谐波减速比 $N = 100$ 的机械臂关节，即便转子惯量只有 $I_r = 10^{-4}\;\mathrm{kg\cdot m^2}$，反射惯量 $I_a = 1.0\;\mathrm{kg\cdot m^2}$ 往往远超连杆本身惯量。注入方式极其简洁：

- **CRBA 中**：<span class="ekf-key">仅在质量阵对角线叠加 $M_{ii}^{\mathrm{eff}} = M_{ii} + I_{a,i}$</span>。
- **ABA 中**：<span class="ekf-key">仅在 Pass 2 标量分母叠加 $d_i^{\mathrm{eff}} = S_i^T U_i + I_{a,i}$</span>。

!!! derivation "核心推导结论 · CRBA 与 ABA 递推对比"
    1. **CRBA（锁定子树）**：$\mathcal{I}_i^C = \mathcal{I}_i + \sum X_j^T \mathcal{I}_j^C X_j$，沿祖先链回传 $F = \mathcal{I}_i^C S_i$ 组装对称稀疏质量阵 $M(q)$。
    2. **ABA（自由消元）**：Pass 2 计算空间 Schur 补 $\bar{\mathcal{I}}_i = \mathcal{I}_i^A - U_i d_i^{-1} U_i^T$（仅标量除以 $d_i = S_i^T U_i + I_{a,i}$），Pass 3 正向回代直接得出 $O(n)$ 精确加速度 $\ddot q$。

## 4. 复杂度标度与选型直观

| 算法路线 | 复杂度 | 输出产物 | 适用自由度与场景 | 约束与边界 |
|---|---|---|---|---|
| **RNEA** | $O(n)$ | $\tau,\; G,\; h$ | 任意 $n$；前馈与偏置项 | 需已知 $\ddot q$，不能单次求正动力学 |
| **CRBA + Cholesky** | $O(n^2)+O(n^3)$ | $M(q)$ 与 $\ddot q$ | $n \le 12$ 机械臂、OSC/WBC | 需显式 $M$ 时首选；可嵌入接触约束 |
| **ABA** | $O(n)$ | 直接输出 $\ddot q$ | $n \ge 18$ 四足/人形无约束仿真 | 树形开链精确解；有接触/闭链转约束求解器 |

<span class="ekf-key">在无接触与闭链约束的树形开链上，ABA 与 $M_{\mathrm{CRBA}}^{-1}(\tau - h)$ 数学严格等价</span>，并非近似模型。

![正动力学复杂度标度对比：CRBA+Cholesky 与 ABA](../../assets/figures/crba_aba_complexity_curve.svg)

### 从固定基座算法到浮动基座控制的跨越

前两章与本章构建的 RNEA / CRBA / ABA 并不局限于固定底座工业机械臂——它们是下一组章节 [浮动基座全身动力学](../5.浮动基座与接触动力学/浮动基座全身动力学.md) 的**直接数值底座**：

- **扩展至浮动基座只需一步**：将基座视为带 6 自由度虚拟关节的树根节点，本章 CRBA 算出的 $18\times 18$ 箭头型稀疏质量矩阵 $M(q)$ 与上一章 RNEA 算出的 18 维偏置力 $h(q, \dot q)$，可直接填入浮动基座全身方程 $M(q)\ddot q + h(q, \dot q) = S^T\tau + J_c^T F_c$。
- **顺带生成质心动量矩阵 CMM**：本章第 2.1 节 CRBA 在叶 $\to$ 根扫掠中已经算出了整机锁定复合空间惯量 $\mathcal{I}_0^C$；只需在根节点做一次基座到总质心的平移变换 $T_{b\to G}$，即可零额外复杂度导出 [质心动力学与 CMM](../5.浮动基座与接触动力学/质心动力学与CMM.md) 的核心矩阵 $A_G(q) = T_{b\to G}[M_{bb}, M_{bj}]$。

## 5. 完整数值算例

沿用统一 2R 参数（$L_1=0.5,\; L_2=0.4,\; m_1=2,\; m_2=1$），在无重力直角构型 $q=[0,\pi/2]^T,\; \dot q=[0,0]^T$ 下采用平面空间速度 $[\omega_z, v_x, v_y]^T$ 与 $S=[1,0,0]^T$，逐项核对锁定惯量与自由惯量消元。

**步骤 1：构造空间惯量与帧间变换矩阵**。对于质心位于连杆自身坐标系 $(l_{ci}, 0)$（均质杆 $l_{ci} = L_i/2$、质心转动惯量 $I_{ci} = \frac{1}{12}m_i L_i^2$）的平面连杆，在 $[\omega_z, v_x, v_y]^T$ 排序下的 $3\times 3$ 平面空间惯量由 $\mathcal{I}_i = \begin{bmatrix} I_{ci} + m_i l_{ci}^2 & 0 & m_i l_{ci} \\ 0 & m_i & 0 \\ m_i l_{ci} & 0 & m_i \end{bmatrix}$ 给出（左上角为绕关节原点的转动惯量 $\frac{1}{3}m_i L_i^2$，非对角元 $m_i l_{ci}$ 为质心偏移引起的一阶质量矩）。代入两杆参数得：

$$
\begin{aligned}
\mathcal{I}_1 &= \begin{bmatrix} 0.1666667 & 0 & 0.5 \\ 0 & 2 & 0 \\ 0.5 & 0 & 2 \end{bmatrix}, \\
\mathcal{I}_2 &= \begin{bmatrix} 0.0533333 & 0 & 0.2 \\ 0 & 1 & 0 \\ 0.2 & 0 & 1 \end{bmatrix} \\[6pt]
X_2 &= \begin{bmatrix} 1 & 0 & 0 \\ 0.5 & 0 & 1 \\ 0 & -1 & 0 \end{bmatrix}
\end{aligned}
$$

**步骤 2：CRBA 锁定计算**。$\mathcal{I}_1^C = \mathcal{I}_1 + X_2^T \mathcal{I}_2 X_2$ 提取 $M_{11}=0.47$、$M_{12}=M_{22}=0.0533333$。锁定第 2 关节并对第 1 关节施力矩 $1\;\mathrm{N\cdot m}$，加速度为 $\ddot q_1 = 1/0.47 = 2.12766\;\mathrm{rad/s^2}$。

**步骤 3：ABA Pass 2 反向消元**。计算 $U_2 = \mathcal{I}_2 S = [0.0533333, 0, 0.2]^T$ 与 $d_2 = S^T U_2 = 0.0533333$，得到消元惯量：

$$
\bar{\mathcal{I}}_2 = \mathcal{I}_2 - \frac{U_2 U_2^T}{d_2} = \begin{bmatrix} 0 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 0.25 \end{bmatrix}
$$

首行首列归零直观反映了第 2 关节处于自由甩动状态；回传至连杆 1 得 $\mathcal{I}_1^A = \mathcal{I}_1 + X_2^T\bar{\mathcal{I}}_2 X_2$，其左上角 $d_1 = 0.4166667 < 0.47$。

**步骤 4：ABA Pass 3 正向回代（$\tau = [1, 0]^T\;\mathrm{N\cdot m}$）**。得 $\ddot q_1 = 1/0.4166667 = 2.4\;\mathrm{rad/s^2}$、$a_2' = X_2 a_1 = [2.4, 1.2, 0]^T$、$\ddot q_2 = -U_2^T a_2'/d_2 = -2.4\;\mathrm{rad/s^2}$，与拉格朗日 $M^{-1}\tau$ 精确一致。

![2R 直角构型 ABA 数值流水线：反向消元与正向回代](../../assets/figures/aba_2r_worked_example.svg)

## 6. 自动化验证与跨引擎对标要点

仓库脚本 `code/dynamics/test_rigid_body_dynamics.py` 已通过 `pytest` 核验锁定惯量 $0.47$ vs Schur 补 $0.4166667$、直角净力矩加速度 $[2.4, -2.4]^T$，以及 15 组随机状态下 ABA 与 $M_{\mathrm{CRBA}}^{-1}(\tau-h)$ 的全量一致性（容差 $10^{-11}$）。

在 Pinocchio 与 MuJoCo 之间对标正动力学时，需确认关节顺序、零位、惯量主轴与 `armature` 完全一致，区分 MuJoCo 的执行器控制量 `ctrl` 与直接广义力矩 `qfrc_applied`，并即时拷贝内部 `data` 缓存结果数组。

## 7. 易混概念与工程红线

!!! warning "高频错误排查清单"
    1. **漏填电机转子反射惯量 `armature`**：高减速比电机的 $I_r N^2$ 往往大于连杆惯量，<span class="ekf-key">漏填会导致仿真加速度偏大数倍，引发控制增益失稳</span>。
    2. **混淆空间运动变换 $X$ 与力变换 $X^*$**：运动向量用 ${}^B X_A$ 从父系映到子系，力旋量必须用其转置 $({}^B X_A)^T$ 从子系回传到父系，写反会破坏功率守恒。
    3. **混淆局部 $u_i$ 与整机净力矩 $\tau - h$**：ABA 中的 $u_i = \tau_i - S_i^T p_i^A$ 已扣除了下游子树消元偏置力，不是整机 $\tau - h$ 的第 $i$ 分量。
    4. **在接触/闭链场景误用无约束 ABA**：出现足地接触或五杆闭链时，需转入带拉格朗日乘子的[浮动基座全身动力学](../5.浮动基座与接触动力学/浮动基座全身动力学.md)求解。

## 8. 自测题

1. 从功率不变性 $f_A^T v_A = f_B^T v_B$ 出发，证明空间力旋量的回传变换矩阵为 ${}^A X_B^* = ({}^B X_A)^T$。
2. 为什么四足机器人 18 自由度质量矩阵 $M(q)$ 中，四条腿各自的 $3\times 3$ 关节子块之间互不耦合（交叉块严格为零）？
3. 为什么二连杆直角构型下，施加力矩 $[1, 0]^T$ 时锁定关节 2 得到的 $\ddot q_1$ 比自由运动时小？
4. 为什么 6 轴机械臂上 CRBA + Cholesky 耗时接近 ABA，而超过 20 自由度后 ABA 优势明显？

??? info "自测参考解析（点击展开核对）"
    - **第 1 题**：将 $v_B = {}^B X_A v_A$ 代入功率守恒 $f_A^T v_A = f_B^T v_B$，得 $f_A^T v_A = f_B^T ({}^B X_A v_A) = (({}^B X_A)^T f_B)^T v_A$。因对任意 $v_A$ 均成立，故 $f_A = ({}^B X_A)^T f_B$。
    - **第 2 题**：在 CRBA 中，第 $i$ 关节的单位激励力旋量只沿其祖先链回传至基座。四条腿互不为祖先，没有载荷传递路径相通，因此不同腿关节之间的质量矩阵交叉块严格为零。
    - **第 3 题**：锁定关节 2 需带动整条刚性手臂加速（惯量 $0.47$）；自由运动时小臂顺势甩动吸收部分角动量反应，等效惯量降为 Schur 补 $0.4167 < 0.47$，故加速度更大。
    - **第 4 题**：ABA 虽为 $O(n)$ 但常数因子较大；低自由度时 $O(n^3)$ Cholesky 分解绝对开销极小且访存友好；$n > 20$ 后 $n^3$ 急剧增长，ABA 的线性优势全面胜出。
