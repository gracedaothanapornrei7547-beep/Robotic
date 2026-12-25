# HiMLoco：历史表征与双向原型学习

!!! abstract "本章定位"
    **学这一章到底干什么**：上一章的 [CTS](CTS并发师生强化学习.md) 用“特权教师 + 学生蒸馏”解决了无特权部署问题，但代价是必须同时维护教师/学生两套并行环境和特权编码器。**HiMLoco（Hybrid Internal Model）** 走的是另一条路：不建特权教师策略，直接教一个历史编码器从“机器人过去几拍的本体历史”里同时读出**当前真实速度**和**看不见的地面/外力动力学响应**，让真机在打滑、台阶和突发推搡下照样稳健闭环。
    **全章推进主线**：
    1. 先搞清为什么只给单帧观测或只估速度都不够，引出“显式速度 $\hat{v}$ + 隐式响应 $z_H$”混合结构。
    2. 解决“没有人工环境标签怎么训 $z_H$”的难题，推导出 SwAV 双向原型与 3 步 Sinkhorn–Knopp 防塌缩算法。
    3. 厘清 HIM 与 PPO 的梯度隔离边界，以及为什么四足并行训练不用 InfoNCE。
    4. 给出超参数范围、Sinkhorn 数值防溢要点与真机裁剪清单。
    **前置知识**：[PPO 算法原理与更新](../2.核心强化学习算法/PPO算法原理与更新.md)、[CTS 并发师生强化学习](CTS并发师生强化学习.md)

## 1. 为什么单靠 PPO 和显式速度都不够：混合内部模型架构

如果不想在训练里维护 CTS 那套师生双路径，最直观的想法是让 Actor 直接吃本体历史 $H_t$、用 PPO 端到端自己学。但在实际四足任务中，这条路很快会遇到瓶颈：单靠稀疏或延迟的奖励信号，PPO 很难从长达数百维的历史观测里把“电机指令 → 关节响应 → 地面打滑”的物理因果关系拆干净。

既然端到端硬学太吃力，那就把表征学习从策略优化里拆出来，单独设计一个模块帮 Actor “读懂物理世界”。这就是 **HiMLoco（Junfeng Long et al., arXiv `2312.11460`；本文计算图与配对时序严格核对官方仓库 `InternRobotics/HIMLoco` 提交 `ef289acaa62795009363b7b819c9186690630441`）** 的出发点。它的核心模块叫 **HIM（Hybrid Internal Model，混合内部模型）**，由 Source Encoder 把动作前 $H$ 帧的本体历史窗口 $H_t$ 翻译成两类互补特征，再与当前本体观测 $o_t$ 拼接送入 Actor 做动作决策：

$$
\begin{aligned}
(\hat{v},\, z_H) &= E_{\mathrm{HIM}}(H_t) \\
a_t &\sim \pi_\theta(\cdot \mid o_t,\, \hat{v},\, z_H)
\end{aligned}
$$

为什么非要同时输出 $\hat{v}$ 和 $z_H$，不能只留一个？把它们各自的职责放进一个具体场景就明白了：假设机器人正以 $0.4\ \mathrm{m/s}$ 向前走，此时有三种完全不同的物理处境——平地轻载匀速走、泥地脚底打滑空转、以及顶着前方的外力推搡硬撑。在这三种处境下，三维线速度 $\hat{v}$ 可能完全一样，但关节需要的力矩和落脚策略截然不同。

| 输出分量 | 物理定位 | 在闭环控制里专门干什么 |
|---|---|---|
| 显式速度估计 $\hat{v}$ | 有明确物理含义的三维线速度（输入输出通常含缩放系数） | 让 Actor 直接比对当前真实机速与指令 $(v_x^{\mathrm{cmd}}, v_y^{\mathrm{cmd}}, \omega_z^{\mathrm{cmd}})$ 的偏差，解决“走没走到目标速度” |
| 隐式响应特征 $z_H$ | 从身体历史动力学中压缩出的抽象向量 | 捕捉难以逐项显式标注的地面松软度、打滑摩擦、外推阻力与接触瞬态，解决“同样的速度下地面到底发生了什么” |

“混合（Hybrid）”指的就是显式速度与隐式特征的结合。需要提前划清一条解读红线：**$z_H$ 不是一张可直接读取的地形高程图**，也没有人为规定第 1 维是摩擦系数、第 2 维是坡度；它只要求对闭环控制有用，不保证逐维具备人工语义。

```mermaid
flowchart TD
    H["本体历史 H_t"] --> SRC["Source Encoder"]
    SRC --> V["显式速度估计 v_hat"]
    SRC --> Z["隐式响应特征 z_H"]
    O["当前观测 o_t"] --> IN["Actor 输入拼接"]
    V --> IN
    Z --> IN
    IN --> ACT["Actor 输出动作分布"]
    ACT --> J["关节目标与 PD 底层控制"]
    J --> ENV["物理环境交互"]
    ENV --> BUF["收集奖励 / 动作 / 旧 log-prob"]
    X["训练期特权信息 x_t"] --> CRI["Critic 估计状态价值"]
    CRI --> BUF
```

## 2. 没有环境标签怎么学隐式特征：速度监督与 SwAV 双向原型

搭好前向闭环后，紧接着遇到最核心的训练难题：**显式速度 $\hat{v}$ 可以直接用仿真真值监督，但隐式特征 $z_H$ 并无现成物理真值标签，应当如何构造监督损失？** 本节围绕“为 $\hat{v}$ 与 $z_H$ 寻找可靠监督信号”这一目标，依次拆解速度监督的时序配对、SwAV 双向原型预测，以及防塌缩的 Sinkhorn–Knopp 迭代。

### 2.1 显式速度分支：盯紧“步后配对”时序

速度分支走的是标准监督学习：把动作前的历史窗口 $H_t$ 当作题目，仿真器里的真实线速度 $v_{\mathrm{label}}$ 当作标准答案，用均方误差直接回归：

$$
L_{\mathrm{vel}} = \operatorname{MSE}(\hat{v},\, v_{\mathrm{label}})
$$

这里刻意写成 $v_{\mathrm{label}}$ 而不是笼统写死为 $v_t$，是为了提醒一个极容易复现出错的源码细节：在官方提交 `ef289ac...` 的 `him_on_policy_runner.py` 中，Runner 先拿**动作前**的历史 $H_t$ 采样动作并推进物理仿真一步，再从**步后**的特权观测切片里提取缩放后的真实线速度作为标签。也就是“动作前历史 → 步后真实速度”，绝不是拿速度指令 $v^{\mathrm{cmd}}$ 当标签。

### 2.2 隐式特征分支：借“物理后继响应”做双向原型预测

对于没有人工标签的 $z_H$，HIM 抓住了一个物理世界天然存在的因果规律：**历史 $H_t$ 里发生了什么动作和扰动，紧接着下一拍机器人身体就会表现出对应的真实物理响应。** 如果历史编码器真的理解了当前物理处境，它就应该能从 $H_t$ 预测出下一步的身体状态归属哪一类动力学响应模式；反过来，看到下一拍的物理状态，也应该能对应回同一类模式。

为此，训练期并行设立两条分支并共享一组可学习的**原型矩阵** $C = [c_1, \ldots, c_K] \in \mathbb{R}^{d \times K}$（原型可以理解为网络自发聚出来的 $K$ 个典型动力学响应参照簇中心，不人为贴“平地/楼梯”标签）：

- **Source 分支**：吃动作前历史 $H_t$，输出潜在向量 $z_s \in \mathbb{R}^d$；
- **Target 分支**：吃步后状态特征切片（官方提交去掉了速度指令、保留真实线速度等物理量，并非原封不动复制下一帧 Actor 观测），输出后继向量 $z_n \in \mathbb{R}^d$。

先把 $z_s, z_n$ 和原型矩阵 $C$ 的每一列全部做 L2 归一化落在单位超球面上，再计算批次样本与 $K$ 个原型的内积相似度打分，并经温度系数 $\tau_{\mathrm{temp}} > 0$ 的 Softmax 得到预测概率：

$$
\begin{aligned}
S_s &= Z_s^T C \in \mathbb{R}^{B \times K}, \qquad S_n = Z_n^T C \in \mathbb{R}^{B \times K} \\
P_{s,ik} &= \frac{\exp(S_{s,ik} / \tau_{\mathrm{temp}})}{\sum_{j=1}^K \exp(S_{s,ij} / \tau_{\mathrm{temp}})}, \qquad P_{n,ik} = \frac{\exp(S_{n,ik} / \tau_{\mathrm{temp}})}{\sum_{j=1}^K \exp(S_{n,ij} / \tau_{\mathrm{temp}})}
\end{aligned}
$$

![HiMLoco 混合内部模型：SwAV 双向原型交叉预测与梯度隔离边界](../../assets/figures/rl07_himloco_swav_sinkhorn.svg)

### 2.3 为什么必须引入 Sinkhorn–Knopp 迭代防塌缩

对照上方架构图，现在我们已得到两侧的相似度打分 $S_s, S_n$，接下来要生成监督目标 $Q_s, Q_n$。如果直接用 `argmax` 把每个样本硬指派给得分最高的原型，训练初期就会触发**表征塌缩**：所有样本全部坍缩至同一个“万能原型”，两侧预测永远 100% 命中，损失瞬间归零，但 $z_H$ 彻底退化为毫无区分度的常向量。

为了打破塌缩，SwAV 把目标分配建模成一个**带熵正则的离散最优传输（Optimal Transport）问题**：在批次 $B$ 上寻找软分配矩阵 $Q \in \mathbb{R}_+^{K \times B}$，既要让样本尽量贴近高分原型，又硬性约束**整个批次里每个原型分到的总质量严格相等（$1/K$）**：

$$
\begin{aligned}
\max_{Q \in \mathcal{U}}\ &\operatorname{Tr}(Q^T C^T Z) + \varepsilon_{\mathrm{ot}} H(Q) \\
\mathcal{U} &= \left\{Q \ge 0 \;\middle|\; Q\mathbf{1}_B = \tfrac{1}{K}\mathbf{1}_K,\; Q^T\mathbf{1}_K = \tfrac{1}{B}\mathbf{1}_B\right\}
\end{aligned}
$$

求解 KKT 条件可知，最优解必为吉布斯缩放形式 $Q^* = \operatorname{Diag}(u)\exp(C^T Z / \varepsilon_{\mathrm{ot}})\operatorname{Diag}(v)$。工程上根本不需要解复杂方程，只需做 **3 步极廉价的 Sinkhorn–Knopp 交替行列归一化**：

1. 初始化 $Q^{(0)} = \exp\big((C^T Z - \max) / \varepsilon_{\mathrm{ot}}\big) \in \mathbb{R}_+^{K \times B}$ 并整体除以总和；
2. 行归一化（让每个原型行和为 $1/K$）：$Q \leftarrow \frac{1}{K}\operatorname{Diag}(Q\mathbf{1}_B)^{-1} Q$；
3. 列归一化（让每个样本列和为 $1/B$，右乘对角阵）：$Q \leftarrow \frac{1}{B} Q \operatorname{Diag}(Q^T\mathbf{1}_K)^{-1}$；
4. 重复步骤 2–3 共 3 轮后，整体乘以 $B$ 并转置（使每个样本行之和为 $1$），最后对 $Q_s, Q_n$ 执行 `detach()` 锁定为监督目标。

用一组具体数字亲眼验证它怎么救回塌缩：设 $B = 2$ 个样本、$K = 2$ 个原型、$\varepsilon_{\mathrm{ot}} = 0.2$，初始相似度打分里两个样本全都偏向原型 0——样本 0 为 $[0.90, 0.40]$，样本 1 为 $[0.75, 0.55]$。如果用 `argmax`，两个样本都会塌缩到原型 0，原型 1 彻底闲置。而跑完 3 轮 Sinkhorn–Knopp 交替归一化后，输出软分配矩阵变为：
- 样本 0（强烈偏好原型 0）：$[0.6801,\; 0.3199]$；
- 样本 1（对原型 0 优势较弱，被推向原型 1）：$[0.3217,\; 0.6783]$。

每一行之和严格等于 $1.0000$，而两个原型在批次上的平均分配权重分别为 $0.5009$ 和 $0.4991$，瞬间打破单原型独裁。还要特别留意：**批次均分不等于单样本均分**——单样本依然可以尖锐地指向自己所属的 1–2 个工况原型。

### 2.4 双向交叉预测损失与精确梯度流

拿到锁定的软目标 $Q_s, Q_n$ 后，让 Source 的预测 $P_s$ 去猜 Target 的目标 $Q_n$，同时让 Target 的预测 $P_n$ 去猜 Source 的目标 $Q_s$，在批次维和原型维取平均得到双向交换损失：

$$
L_{\mathrm{swap}} = -\tfrac{1}{2}\operatorname{mean}\!\left(Q_s \odot \log P_n + Q_n \odot \log P_s\right)
$$

因为 $Q_s, Q_n$ 已经截断梯度，对两侧打分 $S_s, S_n$ 求导立即得到对称的残差形式（分别驱动 Source Encoder、Target Encoder 与原型矩阵 $C$）：

$$
\begin{aligned}
\frac{\partial L_{\mathrm{swap}}}{\partial S_{s,ik}} &= \frac{1}{2 B K \tau_{\mathrm{temp}}}\left(P_{s,ik} - Q_{n,ik}\right) \\
\frac{\partial L_{\mathrm{swap}}}{\partial S_{n,ik}} &= \frac{1}{2 B K \tau_{\mathrm{temp}}}\left(P_{n,ik} - Q_{s,ik}\right)
\end{aligned}
$$

!!! warning "高频读码误区：detach() 锁的是软目标 Q，绝不是 Target Encoder"
    上述两行梯度公式直接澄清了一个常见误解：**停止梯度（`detach`）的只是 Sinkhorn 软目标 $Q_s, Q_n$，绝不是冻结 Target Encoder**。只要 $P_{n,ik} \ne Q_{s,ik}$，梯度就会穿过 $S_n = Z_n^T C$ 同时更新 Target Encoder 和原型矩阵 $C$。

另一个常见疑问是“训练时看了下一拍状态，部署时岂不是偷看未来？”。答案是否定的：步后切片、Target Encoder、原型矩阵 $C$ 和 Sinkhorn 迭代**全部只存在于训练期的辅助损失里**，上真机时彻底剥离，只留读历史窗口 $H_t$ 的 Source Encoder。同时，HIM 学的是利于即时控制的响应表征，并不等于能多步滚动推演未来轨迹的世界模型。

## 3. HIM 与 PPO 怎么分工、为什么不用 InfoNCE

表征模块有了自己的损失函数 $L_{\mathrm{vel}} + L_{\mathrm{swap}}$，但别忘了它还接在 PPO 的 Actor 前面。这就引出一个工程上必须明确的架构决策：**PPO 的策略梯度应不应该反向穿进 HIM 编码器一起改权重？** 以及**既然都是自监督表征，为什么 HiMLoco 选 SwAV 而不用更常见的 InfoNCE 对比学习？**

### 3.1 梯度隔离分工与双优化器真相

在官方基线 `ef289ac...` 里，设计者选择**彻底隔断 PPO 梯度回传到 HIM**：在 $(\hat{v}, z_H)$ 送入 Actor 的入口处显式调用 `detach()`。这样职责切得一干二净——**HIM 专心靠 $L_{\mathrm{vel}} + L_{\mathrm{swap}}$ 从历史里还原真实物理响应，不被高方差的短期奖励梯度带偏；PPO 专心靠奖励和 GAE 优势训练 Actor 和 Critic，学会怎么用好这些特征。**

```mermaid
flowchart TD
    LV["速度损失 L_vel"] --> VHEAD["速度输出头"]
    VHEAD --> SRC["Source Encoder"]
    LS["原型损失 L_swap"] --> SRC
    LS --> TAR["Target Encoder"]
    LS --> PROTO["原型矩阵 C"]
    LP["PPO 策略损失"] --> ACT["Actor 策略网络"]
    LP -.-> SG["入口 detach：不回传 HIM"]
    VLOSS["Value Loss"] --> CRI["Critic 价值网络"]
    SRC --> EH["Estimator 优化器"]
    TAR --> EH
    PROTO --> EH
    ACT --> EP["PPO 优化器"]
    CRI --> EP
```

| 学习目标 | 直接更新的参数模块 | 监督信号与梯度隔离边界 |
|---|---|---|
| PPO 策略目标 | Actor 与动作分布参数 | 奖励与 GAE 优势；入口处对 $(\hat{v}, z_H)$ 执行 `detach()` |
| Value Loss | Critic 价值网络 | 目标回报；不反向穿过至 HIM |
| 速度 MSE $L_{\mathrm{vel}}$ | Source Encoder + 速度头 | 动作前历史配对步后仿真真值速度标签 |
| 双向原型 $L_{\mathrm{swap}}$ | Source Encoder + Target Encoder + 原型矩阵 $C$ | 历史与步后状态配对；仅对 $Q_s, Q_n$ 停止梯度 |

读官方源码时还要防两个细节坑：第一，虽然 HiMLoco 的 Actor 全程只吃自身估计特征，但训练期的 Critic、速度标签 $v_{\mathrm{label}}$ 和 Target 步后切片都用到了仿真特权真值，**绝不能说“HiMLoco 完全不用特权信息”**；第二，官方 `him_ppo.py` 构造 PPO 优化器时，形式上把 Actor–Critic 下挂载的 Estimator 参数也放进了参数列表，它之所以没被 PPO 改写，靠的是**入口 `detach()` 断流加上梯度清零调度的严密配合**，自己魔改代码时千万别误删 `detach()`。

### 3.2 为什么四足并行训练选 SwAV 而不是 InfoNCE

很多人读到自监督表征会下意识把 HiMLoco 说成“本机器人当正样本、其他机器人当负样本的对比学习（InfoNCE）”。但放在四足 4096 并行环境里一想就知道这会出大问题：**同一时刻可能有几千台四足机器人都在平地上以相近速度正常小跑**，InfoNCE 硬把这些完全同类、完全正常的步态互当负样本往外推（极高假阴性），反而会撕裂表征空间的连续性。

| 对比维度 | SwAV 双向原型（HiMLoco 官方） | InfoNCE（普通对比学习） | BYOL / SimSiam（无负样本蒸馏） |
|---|---|---|---|
| 防表征塌缩机制 | Sinkhorn 最优传输强制批次原型均分 | 依赖大批量显式异机负样本推斥 | 非对称 Predictor + 动量 EMA Target |
| 负样本假阴性风险 | 低（同类平地步态可共享相近原型） | 高（同批大量平地样本互当负样本推开） | 低 |
| 对 Batch Size 敏感度 | 中（需足够样本覆盖 $K$ 个原型） | 极高（通常需超大 Batch 或队列库） | 低 |
| 额外模块与部署裁剪 | 训练期多原型矩阵 $C$，部署全裁 | 仅训练期用对比投影头 | 需额外维护 EMA 拷贝网络 |

## 4. 超参数手册、Sinkhorn 防溢要点与部署裁剪

把原理、梯度和选型理由全部打通后，最后一关是超参数调优与部署裁剪。下面按调参优先级给出 4 个最影响收敛的超参数边界：

1. **历史窗口长度 $H$**：在 $50\ \mathrm{Hz}$ 控制频率下典型取 $H = 5\text{--}10$ 步（覆盖 $0.10\text{--}0.20\ \mathrm{s}$ 物理记忆）。$H$ 过短（1–2 步）分不清传感器瞬态噪声与持续打滑；$H$ 过长（$> 30$ 步）既撑大输入维度又在地形切换时产生滞后拖尾。
2. **编码器 MLP 维度**：常用两到三层轻量全连接（如 `[256, 128]` 或 `[128, 64]`，ELU 激活），输出 3 维速度 $\hat{v}$ 与 16–32 维隐式特征 $z_H$。历史维数高时可用 LayerNorm 或轻量 1D-CNN 压缩，切忌盲目堆宽拖慢机载推理。
3. **原型数量 $K$ 与温度 $\tau_{\mathrm{temp}}$**：$K$ 常取 `16–64`（必须远小于 Batch Size $B$ 以保证 Sinkhorn 统计均衡）；温度系数常取 $\tau_{\mathrm{temp}} = 0.05\text{--}0.2$，Sinkhorn 熵正则 $\varepsilon_{\mathrm{ot}} \approx 0.05$，交替归一化跑 3 轮即可。
4. **速度标签缩放对齐**：务必记录训练期 $v_{\mathrm{label}}$ 的缩放系数（如 `lin_vel_scale = 2.0`），确保送入 Actor 的 $\hat{v}$ 与其他本体观测处于同一 $\mathcal{O}(1)$ 量纲。

!!! tip "Sinkhorn 与 L_swap 数值防溢三条实现要点"
    1. **行最大值平移防溢出**：执行 $\exp(S / \varepsilon_{\mathrm{ot}})$ 前先按行减去 `scores.max()`，避免小 $\varepsilon_{\mathrm{ot}}$ 触发指数上溢。
    2. **全程 `no_grad()` 包裹软目标**：Sinkhorn 交替行列归一化仅用于生成停止梯度软目标 $Q_s, Q_n$，绝不建反向计算图；最后乘回批次大小 $B$ 使每行样本概率和严格等于 $1$。
    3. **统一 L2 归一化与对称交叉熵**：两侧特征 $Z_s, Z_n$ 与原型矩阵 $C$ 均做 L2 归一化后再算余弦得分，预测侧走 `log_softmax(scores / temp)` 并与另一侧软目标求对称交叉熵均值。

**真机部署保留与裁剪清单**：
- **保留上线**：历史观测环形缓存（Reset 时与训练态一致地清零或填满首帧）、Source Encoder（输出 $\hat{v}, z_H$）、Actor 策略网络、观测归一化与 PD 底层控制。
- **彻底裁剪**：Target 后继状态编码器、原型矩阵 $C$、Sinkhorn–Knopp 迭代代码、Critic 网络以及 $L_{\mathrm{vel}}, L_{\mathrm{swap}}$ 损失与双优化器。

## 易混概念与工程红线

- **HIM 的 `Target Encoder` 不等于 CTS 的 `TeacherEncoder`**：前者只服务于训练期“历史 ↔ 步后响应”的双向原型自监督损失，不参与驱动任何环境；后者接收特权观测直接驱动教师环境产出动作，供学生同状态对齐。
- **`sg` 锁的是软目标 $Q_s, Q_n$，不是 Target Encoder**：千万不要把 Target Encoder 设为 `requires_grad = False`，否则步后特征永远停在随机初始化状态。
- **HiMLoco 不是“零特权训练”**：部署期确实不依赖特权信息，但训练期 Critic、$L_{\mathrm{vel}}$ 速度真值和 Target 步后切片都用到了仿真特权量。
- **不要把 HiMLoco 错写成 InfoNCE 对比学习**：它没有负样本对推斥，靠的是 SwAV 原型矩阵与 Sinkhorn 批次均衡防塌缩。
- **严防遗漏 Actor 入口 `detach()`**：如果去掉入口 `detach()`，PPO 策略梯度会直接回传至 HIM 编码器，可能导致隐式特征过拟合某条奖励捷径并与原型监督目标产生冲突。

## 本章自测

1. 既然已经有了显式速度估计 $\hat{v}$，为什么 HiMLoco 还要保留没有明确物理标签的隐式响应向量 $z_H$？
2. 训练期使用步后状态切片训练 Target Encoder，为什么不意味着部署时“偷看未来”？
3. 在官方提交 `ef289ac...` 的 `L_swap` 实现中，Target Encoder 到底会不会被梯度更新？真正被停止梯度的是什么？
4. HIM 的特征进入 Actor 参与动作输出，为什么 PPO 的策略损失默认并不更新 HIM 参数？若去掉 Actor 输入端的 `detach()` 会带来什么变化？
5. 在 4096 并行平地四足训练中，为何 SwAV 原型分配通常比直接把其他机器人都当负样本的 InfoNCE 更契合运动控制表征？

??? info "自测参考解析（点击展开核对）"
    1. 仅靠三维线速度 $\hat{v}$ 无法唯一区分不同的动力学处境（例如同样以 $0.4\ \mathrm{m/s}$ 前进，平地轻载、泥地打滑与顶着外力推搡所需的关节动作截然不同）；$z_H$ 用来编码这些难以逐项显式标注的身体交互响应线索。
    2. 因为步后状态切片、Target Encoder、原型矩阵 $C$ 与 Sinkhorn 迭代全部只存在于训练期辅助损失分支中。真机部署时彻底裁掉，仅保留读取历史窗口 $H_t$ 的 Source Encoder 输出 $(\hat{v}, z_H)$。
    3. 会被梯度更新。真正执行停止梯度（`detach()`）的是 Sinkhorn 算出的软分配目标 $Q_s, Q_n$；只要预测概率 $P_n$ 与目标 $Q_s$ 不一致，$L_{\mathrm{swap}}$ 梯度就会穿过 $S_n = Z_n^T C$ 同时更新 Target Encoder 与原型矩阵 $C$。
    4. 因为官方代码在 Actor 输入端对 $(\hat{v}, z_H)$ 执行了 `detach()`，使 HIM 专注从历史中还原真实物理响应而不被高方差奖励梯度拉偏；若去掉 `detach()`，HIM 会同时接收策略梯度，表征可能偏向特定奖励项但存在与显式速度/原型监督冲突的风险。
    5. 并行训练中大量机器人同时在相似地形上执行正常步态。普通 InfoNCE 会把这些同样正常的样本互当负样本推开（高假阴性），破坏表征空间连续性；SwAV 允许相似工况共享相近原型，同时借 Sinkhorn 批次均衡防止塌缩。

## 下一章衔接

现在我们手里已经有了两条截然不同的历史表征路线：CTS 靠特权教师同状态蒸馏，HiMLoco 靠步后物理响应做双向原型预测。但当你把机器人放进“平地高速跑 + 陡坡 + 楼梯 + 冰面打滑”混合地形里时，不管用哪条路线，**单一 MLP 学生编码器都会碰到表达容量瓶颈**——同一组权重既要管平地巡航又要管台阶救车，顾此失彼。下一章 [MoE-CTS 多专家门控表征](MoE_CTS多专家门控表征.md) 将回到 CTS 框架，拆解如何把单一学生编码器升级为多专家软融合架构，并彻底解决多专家训练里最隐蔽的坍缩与 `64×` 梯度爆炸陷阱。

### 参考资料

- Junfeng Long et al., *Hybrid Internal Model: Learning Agile Legged Locomotion with Simulated Robot Response*, arXiv:2312.11460
- 官方代码核对基线：`InternRobotics/HIMLoco`（commit `ef289acaa62795009363b7b819c9186690630441`）
