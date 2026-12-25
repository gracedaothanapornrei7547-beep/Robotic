# Pure Pursuit 与 Stanley 横向路径跟踪控制

!!! abstract "本课唯一核心重点与实战目标"
    - **本课围绕什么讲**：整篇只聚焦一个核心闭环问题——**给定上游规划好的参考路径，如何只用纯几何运动学（不辨识复杂轮胎侧偏力学），让前轮转向移动平台在起步、直道和弯道上都能稳稳收敛回参考线**。
    - **在第六章全链路中的位置**：本篇是第六章面向地面移动平台的**闭环跟踪收尾篇**——它接收上游规划好的参考路径点 $(x_{\mathrm{ref}}, y_{\mathrm{ref}}, \psi_{\mathrm{path}}, \kappa)$ 与定位位姿 $(x, y, \mathrm{yaw}, v)$，实时输出前轮转角 $\delta$（或改造为目标航向 `yaw_ref` 接入第 9 章自平衡单车平衡内环）。
    - **阅读路线**：[本章总览](../index.md) ｜ 前序章节：[构型空间与 RRT](../2.路径规划与避障/构型空间与RRT.md) ｜ 后续实战：[自平衡单车专项](../../09_个人项目集合/index.md)
    - **前置知识与数值核验**：前置 [$SO(3)$ 与 $SE(3)$ 李代数扰动](../../01_数学基础/3.空间数学与李群李代数/SO3与SE3李代数扰动.md)、[Convex MPC](../../05_控制理论与算法/7.模型预测控制/Convex_MPC.md)；文中全部数值已通过双精度核验（Stanley 算例同步于 `code/planning/test_motion_planning.py`）。

| 组装步骤 | 对应章节 | 本节要解决的现场问题 | 本节产出（交给下一节） |
|---|---|---|---|
| **第 1 步：最直观的纯追踪起步** | **§1** | 不辨识复杂轮胎动力学，怎样像人类司机“盯着前方一点打方向”一样快速实现平滑循迹？ | Pure Pursuit 圆弧转角公式 $\delta_{\mathrm{PP}} = \arctan(2L\sin\alpha / L_d)$、变前视策略与切弯定量分析 |
| **第 2 步：克服切弯转向 Stanley** | **§2** | Pure Pursuit 锚定后轴加前视点，急弯容易切弯抄近道、忽视当前航向偏角怎么办？ | 锚定前轴中心 $(x_f, y_f)$ 的经典 Stanley 双分量控制律 |
| **第 3 步：锁死符号并证收敛** | **§3** | 实车首测最常因为正负号接反导致越跑越偏；怎么证明大小误差都能拉回中线？ | 左法向投影、`CT_SIGN` 符号铁律与闭合收敛微分方程 |
| **第 4 步：修好 Stanley 两大实车 Bug** | **§4** | 经典 Stanley 一上实车必现起步 $v \to 0$ 舵机抽搐、过弯一直向弯外漂移 | 带低速软化 $k_s$ 与曲率前馈 $\arctan(L\kappa)$ 的增广 Stanley 控制律 |
| **第 5 步：数值核验与横向选型** | **§5** | 单车实测参数算出来合不合理？Pure Pursuit / Stanley / MPC 怎么选？怎么接平衡单车？ | 全套双精度算例、三大算法选型表与自平衡单车接口规范 |
| **复盘与自检** | **§6 – §7** | 上车跑歪了先查什么？哪些边界绝不能漏？ | 实车排查顺序、工程红线与 4 道自测题 |

```mermaid
flowchart TD
    A["输入：定位位姿 (x, y, yaw) · 车速 v · 参考路径"] --> B{"选择纯几何横向路线"}
    B -- "§1 Pure Pursuit（后轴+前视点）" --> P1["按车速定前视距离 L_d = clip(k*v + L_min)"]
    P1 --> P2["检索路径上距后轴 L_d 的前视点 (x_g, y_g)"]
    P2 --> P3["算方位角 α 与圆弧转角<br/>delta = atan(2 * L * sin(α) / L_d)"]
    B -- "§2–§4 增广 Stanley（前轴+正交误差）" --> S1["沿车头前推轴距 L 算前轴中心 (xf, yf)"]
    S1 --> S2["算 wrap(psi_path - yaw) 与 CT_SIGN 校准误差 e"]
    S2 --> S3["反馈 + 低速软化 ks + 曲率前馈 atan(L*kappa)"]
    P3 --> G["舵机限幅后输出前轮转角 delta<br/>（或单车目标航向 yaw_ref）"]
    S3 --> G
```

## 1. Pure Pursuit（纯追踪）：后轴参考与前视圆弧几何

> **本节目标与衔接**：前四篇已生成理想的参考路径，但轮式车辆受轮胎侧向非完整约束（无法横向平移），偏离后不能像机械臂那样直接位置伺服拉回。本节首先构建最易上手、仅需调节单个核心参数即可实车闭环的 **Pure Pursuit（纯追踪）控制器**；在掌握它的同时，也将定量揭示其在大弯道上“切弯抄近道”的几何短板——这正是第 2 节引入 Stanley 的直接动因。

### 1.1 核心直觉：像人类驾驶一样瞄准前方预瞄点画圆弧

在低中速无强侧滑工况下，如果一上来就用动力学 MPC，需要辨识轮胎侧偏刚度、整车质量惯量并在线解二次规划，门槛偏高。人类开车时其实非常朴素：**眼睛不是死盯车轮正下方，而是盯着前方一段距离 $L_d$ 处的路点，然后打一个固定方向盘角度，让车沿着一条圆弧恰好压过那个点。**

**Pure Pursuit（纯追踪）**正是把这个直觉写成纯几何算法。它的工作流程只有三步：

**步骤 1**：以车辆**后轴中心 $(x, y)$** 为圆心、**前视距离 $L_d > 0$** 为半径画圆，找到这个圆与前方参考路径的交点，记为**前视目标点（Lookahead Point）** $(x_g, y_g)$；

**步骤 2**：算出车头航向 $\mathrm{yaw}$ 到视线向量（后轴指向前视点）的夹角 $\alpha$：

$$
\alpha = \operatorname{wrap}_{(-\pi, \pi]}\!\big(\operatorname{atan2}(y_g - y,\; x_g - x) - \mathrm{yaw}\big)
$$

**步骤 3**：求一条经过后轴中心 $(x, y)$、切线与当前车头对齐、且刚好穿过前视点 $(x_g, y_g)$ 的**纯圆弧**，按阿克曼自行车几何输出对应的前轮转角 $\delta_{\mathrm{PP}}$。

### 1.2 三行正弦定理导出 Pure Pursuit 闭式转角公式

考察由转弯圆心 $O$、后轴中心 $(x, y)$ 与前视点 $(x_g, y_g)$ 构成的等腰三角形：两腰均为转弯半径 $R$，底边弦长恰好为前视距离 $L_d$。由于车头方向垂直于后轴半径，等腰三角形的两个底角均为 $\frac{\pi}{2} - \alpha$，顶角（圆心角）为 $2\alpha$。直接应用正弦定理：

$$
\frac{L_d}{\sin(2\alpha)} = \frac{R}{\sin(\frac{\pi}{2} - \alpha)} \implies \frac{L_d}{2\sin\alpha\cos\alpha} = \frac{R}{\cos\alpha}
$$

消去 $\cos\alpha$ 立得所需转向曲率 $\kappa$（若在车体坐标系下记前视点横向坐标 $e_y = L_d \sin\alpha$，则等价于 $\kappa = 2 e_y / L_d^2$）：

$$
\kappa = \frac{1}{R} = \frac{2\sin\alpha}{L_d} = \frac{2 e_y}{L_d^2}
$$

再代入阿克曼前轮纯滚动几何关系 $\tan\delta = L\kappa$（$L$ 为前后轴距），一行导出 **Pure Pursuit 核心控制律**：

$$
\boxed{\delta_{\mathrm{PP}} = \arctan\!\left(\frac{2 L \sin\alpha}{L_d}\right)}
$$

### 1.3 前视距离 Ld 的速度自适应调度与切弯硬伤

观察上式可以发现，Pure Pursuit 几乎只有一个核心可调参数——**前视距离 $L_d$**，但它的物理权衡极其尖锐：

- **$L_d$ 过小**：相当于把转向比例增益拉得过高，车辆会拼命猛拉回路径，高速下极易引发高频**画龙振荡**；
- **$L_d$ 过大**：转向极其丝滑，但在急弯处前视点直接跨到弯道另一侧，圆弧会严重**切弯抄近道（Corner Cutting）**，偏离参考线内侧甚至撞上内弯路沿。

因此工程上绝不使用固定常数 $L_d$，而是按当前车速做线性钳位调度：

$$
L_d = \operatorname{clip}\big(k_{ld}\,|v| + L_{d,\min},\; L_{d,\min},\; L_{d,\max}\big)
$$

!!! example "算例：Pure Pursuit 单拍转角与急弯弓高定量对比"
    采用与下文 Stanley 相同的实测单车轴距 $L = 0.205\ \mathrm{m}$：

    - **单拍转角验算**：设 $L_d = 1.0\ \mathrm{m}$、前视方位角 $\alpha = 20^\circ$（$\approx 0.3491\ \mathrm{rad}$），则目标曲率 $\kappa = \frac{2\sin 20^\circ}{1.0} \approx 0.68404\ \mathrm{m^{-1}}$（转弯半径 $R \approx 1.4619\ \mathrm{m}$），输出前轮转角 $\delta_{\mathrm{PP}} = \arctan(0.205 \times 0.68404) \approx \mathbf{0.13932\ \mathrm{rad}}$（$7.98^\circ$）。
    - **急弯切弯弓高对比**：在半径 $R_{\mathrm{path}} = 2.0\ \mathrm{m}$ 的定曲率弯道上，前视弦到理想圆弧的最大法向偏离（弓高）为 $R_{\mathrm{path}} - \sqrt{R_{\mathrm{path}}^2 - (L_d/2)^2}$。当 $L_d = 1.0\ \mathrm{m}$ 时弓高为 $\mathbf{0.0635\ \mathrm{m}}$；一旦把 $L_d$ 放大到 $2.0\ \mathrm{m}$，弓高瞬间飙升至 $\mathbf{0.2679\ \mathrm{m}}$（放大 **$4.22$ 倍**），直观暴露了大前视距离的切弯弊端。

下图左侧清晰标注了后轴中心、前视点 $(x_g, y_g)$ 与转弯圆心 $O$ 构成的等腰三角形几何关系，右侧直观对比了上述算例中 $L_d = 1.0\ \mathrm{m}$ 与 $2.0\ \mathrm{m}$ 时急弯弓高误差激增 $4.22$ 倍的切弯现象。

![Pure Pursuit 后轴纯追踪几何推导与前视距离 Ld 切弯权衡](../../assets/figures/plan_pure_pursuit_geometry.svg)

Pure Pursuit 的优势在于轨迹平滑、调参成本低；但因参考点留在后轴且依赖前视距离 $L_d$，它天生存在两处短板：**大弯切弯抄近道**，以及**无法直接纠偏当前位置处的航向误差**。

!!! tip "本节核心结论"
    - **Pure Pursuit 核心公式**：以**后轴**为圆心取前视距离 $L_d$，由等腰三角形正弦定理直接导出 $\delta_{\mathrm{PP}} = \arctan(2L\sin\alpha / L_d)$。
    - **前视距离权衡必做速度调度**：$L_d$ 过小高速易画龙振荡，$L_d$ 过大急弯严重切弯抄近道，必须按 $L_d = \operatorname{clip}(k_{ld}|v| + L_{d,\min},\; L_{d,\min},\; L_{d,\max})$ 随车速动态调节。

## 2. Stanley 前轴参考几何与经典控制律

> **本节目标与衔接**：为克服 Pure Pursuit 的切弯与航向滞后，本节**将参考点从后轴前移至前轴中心，彻底抛弃前视距离 $L_d$**，建立源自 DARPA 冠军车的经典 Stanley 双分量控制律。

### 2.1 为什么必须锚定前轴，而不是后轴或质心

对前轮转向车辆，==转向动作直接发生在前轴位置，前轮瞬时速度方向严格等于 $(\mathrm{yaw} + \delta)$==。Pure Pursuit 锚定后轴时，前轮打舵后要经过一段车身旋转积分才能改变后轴横向位置，必须靠前视距离 $L_d$ 提前预判；而如果直接拿前轴中心做参考点，转向角 $\delta$ 会立刻改变前轴横向速度，无需前视距离也能避免相位滞后。

因此，当定位模块给出后轴（或车身基准点）坐标 $(x, y)$ 与航向角 $\mathrm{yaw}$、前后轴距为 $L$ 时，Stanley 的第一步就是沿车头方向前推一个轴距 $L$，算出**前轴中心 $(x_f, y_f)$**：

$$
\boxed{
\begin{aligned}
x_f &= x + L\cos(\mathrm{yaw}) && \text{（前轴中心横坐标）} \\
y_f &= y + L\sin(\mathrm{yaw}) && \text{（前轴中心纵坐标）}
\end{aligned}
}
$$

### 2.2 经典控制律：把“摆正车头”和“拉回中线”合二为一

拿到前轴位置 $(x_f, y_f)$ 后，检索最近参考路点的切线航向角 $\psi_{\mathrm{path}}$，先算出规范到 $(-\pi, \pi]$ 内的航向误差（防止跨越 $\pm\pi$ 边界瞬间跳变）：

$$
\psi_e = \operatorname{wrap}_{(-\pi, \pi]}(\psi_{\mathrm{path}} - \mathrm{yaw})
$$

如果只用 $\psi_e$ 打舵，车头会和路线平行，但车身会永远偏在一旁回不到中线；反过来，如果只按横向距离 $e$ 线性打舵，偏得远时舵角会直接打死并剧烈超调。经典 Stanley 用一个极简公式把两项职责合二为一：

$$
\boxed{\delta = \psi_e + \arctan\left(\frac{K e}{v}\right)}
$$

| 控制分量 | 核心职责 | 典型行为特征 |
|---|---|---|
| **$\psi_e$（航向偏差角）** | 把车头方向摆正平行于路径切线 | 即使车身恰在线上（$e=0$），只要车头偏斜即产生等角回正指令 |
| **$\arctan\left(\frac{K e}{v}\right)$（速度自适应横向角）** | 把前轴位置横向拉回路径中线 | 经 $\arctan(\cdot)$ 天然软饱和压在 $(-\pi/2, +\pi/2)$ 内；车速 $v$ 越大同偏差给角越克制 |

!!! tip "本节核心结论"
    - **前轴锚定消滞后**：将参考点从后轴前移轴距 $L$ 到**前轴中心 $(x_f, y_f)$**，彻底抛弃前视距离 $L_d$，直接消除大弯切弯与航向滞后。
    - **双分量协同分工**：$\psi_e$ 负责摆正车头，$\arctan(Ke/v)$ 负责速度自适应软饱和拉回中线。

## 3. 有符号横向误差符号铁律与闭合收敛推导

> **本节目标与衔接**：将经典 Stanley 落到实车控制器后，首测最易触发的故障往往不是增益 $K$ 失调，而是**横向误差正负号与底盘转向方向接反**。本节建立严格的 `CT_SIGN` 符号约定，并用前轴运动学证明其大小误差双模态收敛性。

### 3.1 左法向投影与 CT_SIGN 符号铁律

给定最近路点 $(x_0, y_0)$ 与路径单位切向 $\hat t = [\cos\psi,\; \sin\psi]^T$（$\psi = \psi_{\mathrm{path}}$），逆时针旋转 $90^\circ$ 得到**左法向单位向量** $\hat n_L = [-\sin\psi,\; \cos\psi]^T$。前轴偏离向量在左法向上的投影为：

$$
e_{\mathrm{left}} = -(x_f - x_0)\sin\psi + (y_f - y_0)\cos\psi
$$

当 $\psi = 0$ 时它退化为 $e_{\mathrm{left}} = y_f - y_0$，即车辆位于路径**左侧**时 $e_{\mathrm{left}} > 0$。

!!! danger "必须结合底盘转向正方向校对 CT_SIGN"
    在标准右手系（左转 $\delta > 0$ 为正）下，当车辆位于路径**左侧**（$e_{\mathrm{left}} > 0$）时，前轮必须向**右（$\delta < 0$）**打舵才能靠拢路径。若直接将 $e_{\mathrm{left}} > 0$ 代入 $+\arctan(Ke/v)$，反而会输出正角继续向左跑偏形成正反馈发散。因此公式里的 $e$ 必须取**右偏为正**，即 $e = -e_{\mathrm{left}}$（控制器中用参数 `CT_SIGN = -1.0` 统一校准）。上车首测第一条铁律：人为把车横向放偏 $20\text{–}30\ \mathrm{cm}$，若舵轮越跑越偏立刻翻转 `CT_SIGN`。

下图将前轴中心前推、路径切向角 $\psi_{\mathrm{path}}$、航向误差 $\psi_e$ 与左法向投影 $e_{\mathrm{left}}$ 绘于同一坐标系，便于对照核验 `CT_SIGN` 符号方向。

![Stanley 前轴参考几何、航向误差与 CT_SIGN 符号约定](../../assets/figures/plan_stanley_front_axle_geometry.svg)

### 3.2 闭合横向误差收敛律：为什么大小误差都稳

在局部直道近似（$\psi_{\mathrm{path}} = 0$、无轮胎侧滑）下，记车身航向角 $\theta = \mathrm{yaw}$，采用一致收敛约定（左转 $\delta > 0$、右偏为正 $e = -e_{\mathrm{left}} = -y_f$、$\psi_e = -\theta$）。此时前轴沿方向 $(\theta + \delta)$ 以速度 $v > 0$ 前进，横向误差变化率为：

$$
\begin{aligned}
\dot e &= -\dot y_f = -v\sin(\theta + \delta) && \text{（前轴瞬时速度在法向上的投影）} \\
&= -v\sin(\delta - \psi_e) && \text{（代入 } \psi_e = -\theta \text{）}
\end{aligned}
$$

将经典控制律 $\delta - \psi_e = \arctan(Ke/v)$ 代入，利用 $\sin(\arctan u) = \frac{u}{\sqrt{1 + u^2}}$，直接导出闭合非线性收敛微分方程：

$$
\boxed{\dot e = -v\sin\left(\arctan\frac{K e}{v}\right) = -\frac{K e}{\sqrt{1 + (K e / v)^2}}}
$$

这条方程清楚地解释了 Stanley 为何在工程上如此稳健：

1. **小误差指数收敛**：当 $|Ke/v| \ll 1$ 时分母趋近 $1$，退化为一阶线性系统 $\dot e \approx -Ke \implies e(t) \approx e(0)e^{-Kt}$，**理想收敛时间常数为 $1/K$**；
2. **大误差恒速切入**：当偏差很大（$|Ke/v| \to \infty$）时，$\delta - \psi_e \to \pm\frac{\pi}{2}$，$\dot e \to \mp v$，车辆以最大法向分速垂直切向中线，绝不会画圈发散；
3. **前提边界**：上述收敛律建立在直道/缓弯、无强侧滑且舵机未饱和的前提下。

!!! tip "本节核心结论"
    - **`CT_SIGN` 符号铁律**：标准右手系左转为正（$\delta > 0$）时，横向误差必须取**右偏为正**（$e = -e_{\mathrm{left}}$，即 `CT_SIGN = -1.0`），否则正反馈越跑越偏。
    - **大小误差双模态收敛**：小误差按时间常数 $1/K$ 指数收敛，大误差经 $\arctan$ 软饱和转为以最大法向分速 $v$ 垂直切回参考线。

## 4. 增广 Stanley：消除零速抽搐与弯道稳态外偏

> **本节目标与衔接**：第 3 节证明了经典 Stanley 在“中速直道”中表现优异，但一旦部署到真实场地，首次起步与首次过弯就会暴露两个典型缺陷——**起步除零抽搐**与**弯道稳态外偏**。本节逐一引入工程增广项，推导出可直接上车运行的增广 Stanley 控制律。

先看经典公式 $\delta = \psi_e + \arctan(Ke/v)$ 上实车后的两个硬伤：

- **缺陷 1（起步/停车除零抽搐）**：车速 $v \to 0$ 时，哪怕定位只有 $2\ \mathrm{cm}$ 噪点，分母趋近零会把 $Ke/v$ 放大到无穷大，==前轮舵机在原地 $\pm 90^\circ$ 剧烈抽搐过热==。
- **缺陷 2（定曲率弯道稳态外偏）**：在半径 $R$（曲率 $\kappa = 1/R$）的弯道上，由阿克曼纯滚动几何 $\tan\delta = L/R = L\kappa$ 可知，车辆必须维持稳态前轮转角 $\delta_{\mathrm{ff}} = \arctan(L\kappa)$ 才能贴弯行驶。但纯反馈公式 $\delta = \psi_e + \arctan(Ke/v)$ 在车头对齐路径切线（$\psi_e = 0$）时，必须令 $\arctan(Ke_{\mathrm{ss}}/v) = \arctan(L\kappa)$ 才能凑出所需转角，两边取正切立得==无法自行消除的稳态弯外偏移量 $e_{\mathrm{ss}} = \frac{v L \kappa}{K}$==。

将这两个缺陷一次性修复（并兼顾高速防画龙），即可得到工程标准**增广 Stanley 控制律**：

$$
\boxed{\delta = \psi_e + \arctan\left(\frac{K e}{k_s + k_v v}\right) + \underbrace{\arctan(L\kappa)}_{\text{曲率前馈}} + \text{高速航向角速度阻尼项}}
$$

| 增广项 | 解决什么现场问题 | 工程落地要点 |
|---|---|---|
| **低速软化项 $k_s > 0$** | 消除 $v \to 0$ 除零奇异与原地舵机抽搐 | 分母加偏置 $v + k_s$（或设速度地板 $v_{\mathrm{eff}} = \max(v, V_{\mathrm{FLOOR}})$）；注意它会把小误差等效时间常数从 $1/K$ 拉长为 $(v + k_s)/(Kv)$ |
| **高速衰减系数 $k_v$** | 缓和高速段横向修正刚度，抑制超调 | 可增大分母 $k_v$ 或按车速调度增益 $K(v)$ |
| **曲率前馈 $\arctan(L\kappa)$** | 预先给足阿克曼弯道基础转角，消除稳态外偏 | 路径曲率 $\kappa$ 必须先平滑滤波，严禁用三点原始噪点直接差分求 $\kappa$ |
| **航向角速度阻尼** | 抑制高速转向过冲引发的画龙振荡 | 引入 $\dot\psi$ 反馈（外环微分阻尼）；符号高度依赖角速度轴向定义，不可盲抄 |

!!! tip "本节核心结论"
    - **两项必加增广**：低速软化 $k_s$ 消除 $v \to 0$ 除零原地抽搐（代价是小误差时间常数由 $1/K$ 轻微拉长为 $(v+k_s)/(Kv)$）；平滑曲率前馈 $\arctan(L\kappa)$ 消除定弯稳态外偏 $e_{\mathrm{ss}} \approx vL\kappa/K$。

## 5. 数值验算与移动平台路径跟踪横向选型

> **本节目标与衔接**：前四节分别完成了 Pure Pursuit 与增广 Stanley 控制律的完整推导。本节用实测单车轴距 $L = 0.205\ \mathrm{m}$ 逐项验算 Stanley 的四组核心数字，再把 Pure Pursuit、Stanley 与 MPC 放到同一张工程选型表里，明确各自适用场景与第 9 章自平衡单车的接口。

### 5.1 Stanley 几何、收敛率、软化时间常数与弯道前馈验算

取实测单车轴距 $L = 0.205\ \mathrm{m}$、横向增益 $K = 1.5\ \mathrm{s^{-1}}$，将四项关键验算指标汇总如下：

| 验算维度 | 设定工况 | 核心计算结果 | 工程物理含义 |
|---|---|---|---|
| **前轴与法向投影** | 直道 $\psi=0,(0,0.25)$；斜道 $\psi=\pi/4,(0,\sqrt{2})$ | 前轴 $(0.205, 0.25)$；$e_{\mathrm{left}} = +0.25\ \mathrm{m}$ 与 $+1.00\ \mathrm{m}$ | 坐标旋转下左偏恒为正，为 `CT_SIGN` 校准提供基准 |
| **闭环收敛率** | $e=+0.25\ \mathrm{m},\; \psi_e=-0.1\ \mathrm{rad},\; v=2.0\ \mathrm{m/s}$ | $\delta = +0.08535\ \mathrm{rad}$（$4.89^\circ$），$\dot e = \mathbf{-0.3686\ \mathrm{m/s}}$ | 与闭式 ODE $-\frac{0.375}{\sqrt{1+0.1875^2}}$ 严格吻合 |
| **低速软化抑振** | 起步 $v=0.05\ \mathrm{m/s},\; e=0.30\ \mathrm{m}$；巡航 $v=2.0\ \mathrm{m/s}$ | $k_s=0.5$ 将首拍舵角从 $83.7^\circ$ 压至 $39.3^\circ$；巡航 $\tau$ 从 $0.6667\ \mathrm{s}$ 增至 $\mathbf{0.8333\ \mathrm{s}}$ | 彻底消除原地抽搐，巡航收敛仅轻微变慢 |
| **弯道曲率前馈** | 定弯 $R=2.0\ \mathrm{m}$（$\kappa=0.5\ \mathrm{m^{-1}}$），$v=2.0\ \mathrm{m/s}$ | 前馈 $\delta_{\mathrm{ff}} = 0.10214\ \mathrm{rad}$（$5.85^\circ$）；无前馈稳态外偏 $e_{\mathrm{ss}} = \mathbf{0.1367\ \mathrm{m}}$ | 补齐阿克曼基础转角后，稳态弯外漂移归零 |

下图对应上表四项验算结果：左侧展示了大偏差恒速切入与小偏差指数收敛的双模态曲线及 $k_s=0.5$ 的时间常数变化，右侧对比了低速软化前后首拍舵角从 $83.7^\circ$ 平抑至 $39.3^\circ$ 的效果。

![Stanley 闭环横向误差收敛轨迹与低速软化对比](../../assets/figures/plan_stanley_convergence_and_ff.svg)

### 5.2 三大移动平台路径跟踪算法选型边界

明确 Pure Pursuit 与增广 Stanley 的能力边界后，将它们与第 5 章的 MPC 放在同一维度下对照，即可按平台类型与车速区间快速定型：

| 算法 | 参考点与核心参数 | 核心优缺点 | 最适配场景 |
|---|---|---|---|
| **Pure Pursuit（纯追踪）** | 后轴参考 + 前视距离 $L_d(v)$ 纯几何圆弧 | 极其平滑、参数最少、对局部路径毛刺不敏感；大弯易**切弯抄近道**，小 $L_d$ 高速易振荡 | 农机、仓库 AMR、低中速温和循迹与快速原型验证 |
| **增广 Stanley** | 前轴中心 + 横向增益 $K$、软化 $k_s$、曲率前馈 | 无明显切弯、显式纠正航向与正交误差；依赖定位与平滑曲率 $\kappa$ | 中速精准循迹、园区无人车、改接航向环适配平衡单车 |
| **MPC 路径跟踪** | 运动学/动力学模型 + 在线 QP 约束优化 | 显式处理曲率前瞻、侧偏力学与执行限幅；建模与算力要求高 | 高速赛道避障、强侧滑/侧倾限界动态控制 |

!!! note "与自平衡单车专项的接口边界"
    标准汽车版 Pure Pursuit 与 Stanley 都直接输出前轮转角 $\delta$，但自平衡单车必须通过车体主动倾斜（$\mathrm{lean} = \arctan\frac{v^2}{gR}$）产生向心力，且转向具有反向舵（非最小相位）特性——欲向右转必先瞬间向左微打舵让车身向右倾倒，绝不能把汽车横向误差反馈转角直接喂给单车舵机。在 [Stanley 转向接口改造与科三抗扰](../../09_个人项目集合/1.自平衡单车/Stanley转向接口改造与科三抗扰.md) 专项中，工程将增广 Stanley 的横偏反馈输出为目标航向 `g_yaw_ref` 送入三环平衡系统，同时叠加经同步低通的双曲率前馈（`g_lean_ff` 与运动学 `g_steer_ff`）并配合三科目规划（含科二 $G^1$ 切线八字与科三抗扰绕桩）。

## 6. 易混概念与工程红线

> **本节目标与衔接**：汇总 Pure Pursuit 与增广 Stanley 实车调试中最关键的四条工程红线与故障排查顺序，便于快速定位偏航原因。

- **Pure Pursuit 前视距离 $L_d$ 设成固定常数**：车速跨度大时固定 $L_d$ 必然顾此失彼（低速切弯、高速画龙），必须按车速做 $L_d = \operatorname{clip}(k_{ld}|v| + L_{d,\min},\; L_{d,\min},\; L_{d,\max})$ 动态调度，并在实测弦长过短时做防除零下限保护。
- **Stanley 实车排查四步顺序**：==越跑越偏先查 `CT_SIGN`==；左右修正方向反了先查坐标系与路径切向角；直线画龙先降 $K$ 而非盲目叠新项；连续急弯必须配曲率前馈与纵向降速，定位漂移时任何横向控制器都无法纠正错误位姿。
- **漏做航向角归一化**：无论 Pure Pursuit 的 $\alpha$ 还是 Stanley 的 $\psi_{\mathrm{path}} - \mathrm{yaw}$，跨越 $\pm\pi$ 边界时若不调用 `wrap_to_pi`，舵机会瞬间反打一整圈。
- **混用后轴与前轴参考点**：Pure Pursuit 必须以**后轴**为中心找前视点，Stanley 必须把后轴坐标前推轴距 $L$ 到**前轴**中心；两者参考点不可互换。

## 7. 自测题

1. Pure Pursuit 控制器公式 $\delta_{\mathrm{PP}} = \arctan\!\left(\frac{2L\sin\alpha}{L_d}\right)$ 是如何由几何三角形导出的？前视距离 $L_d$ 调得过大或过小分别会导致什么现场故障？
2. 相比 Pure Pursuit 锚定后轴，Stanley 强制把定位点先沿航向角往前推算出前轴坐标 $(x_f, y_f)$ 有何控制物理理由？
3. 当车辆几乎静止在发车线上（$v \approx 0.02\ \mathrm{m/s}$）而里程计带有 $2\ \mathrm{cm}$ 晃动时，经典 Stanley 控制律 $\arctan(Ke/v)$ 会发生什么破坏？工程实现中通常用哪两种方式规避该奇异行为？
4. 上车初次做直线跟踪测试，如果车体越走偏离中线越远，且一放到中线左右两边就猛烈打反，应最先排查哪个核心几何符号约定？

??? info "自测参考解析（点击展开核对）"
    - **第 1 题**：由转弯圆心、后轴中心与前视点构成腰长为 $R$、底边为 $L_d$、顶角为 $2\alpha$ 的等腰三角形，由正弦定理 $\frac{L_d}{\sin(2\alpha)} = \frac{R}{\cos\alpha}$ 化简得曲率 $\kappa = \frac{1}{R} = \frac{2\sin\alpha}{L_d}$，再代入阿克曼纯滚动公式 $\tan\delta = L\kappa$ 即得 $\delta_{\mathrm{PP}} = \arctan(2L\sin\alpha / L_d)$。前视距离 $L_d$ 过小相当于增益过大，高速下会高频画龙振荡；$L_d$ 过大会使前视点跨过弯顶，造成严重切弯抄近道（如 $R=2\ \mathrm{m}$ 弯道上 $L_d$ 由 $1\ \mathrm{m}$ 增至 $2\ \mathrm{m}$，弓高误差放大 $4.2$ 倍）。
    - **第 2 题**：前轮转向车辆的横向控制动作直接施加在前轴位置，前轴瞬时速度方向严格为 $\theta + \delta$，使前轮转角 $\delta$ 直接出现在横向误差一阶导数 $\dot e = -v\sin(\delta - \psi_e)$ 中（无额外积分滞后，即相对阶为 1），从而无需前视距离即可消除相位滞后并避免急弯切弯。
    - **第 3 题**：当 $v = 0.02\ \mathrm{m/s}$、$e = \pm 0.02\ \mathrm{m}$、$K = 1.5$ 时，$Ke/v = \pm 1.5$ 甚至在 $v \to 0$ 时趋向 $\pm\infty$，导致 $\arctan(Ke/v)$ 瞬间在 $\pm 90^\circ$ 剧烈跳变，舵机原地高频抽搐过热。工程上两种标准抑制手段：分母加软化常数 $v + k_s$（如 $k_s = 0.5\ \mathrm{m/s}$），或对分母速度设硬下限 $v_{\mathrm{eff}} = \max(|v|, V_{\mathrm{FLOOR}})$ 并在极低速时锁定横向项输出。
    - **第 4 题**：最先排查**有符号横向误差与转向正方向的一致性（即 `CT_SIGN` 符号约定）**。若左转为正（$\delta > 0$）而代码直接把左法向投影 $e_{\mathrm{left}}$ 送入 $+\arctan(Ke/v)$，车在左侧时反而继续向左打舵形成正反馈发散；将 `CT_SIGN` 取反即可恢复负反馈收敛。

### 参考资料

- R. Craig Coulter, *Implementation of the Pure Pursuit Path Tracking Algorithm*, CMU-RI-TR-92-01, 1992
- Gabriel M. Hoffmann et al., *Autonomous Automobile Trajectory Tracking for Off-Road Driving: Controller Design, Experimental Validation and Racing*, ACC 2007
- Jarrod M. Snider, *Automatic Steering Methods for Autonomous Automobile Path Tracking*, CMU-RI-TR-09-08, 2009
