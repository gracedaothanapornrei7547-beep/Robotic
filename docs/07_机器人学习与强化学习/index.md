# 七、机器人学习与强化学习

## 1. 本体系概述

本体系聚焦强化学习与模仿学习在足式运动控制及具身智能操控中的核心数学原理、奖励工程、前沿表征框架与 Sim-to-Real 落地。内容沿“决策基础与 PPO $\to$ 五层奖励工程与滞回课程 $\to$ 历史表征与特权蒸馏（HiMLoco / CTS / MoE-CTS）$\to$ 隐式与多模态感知（DreamWaQ / DreamWaQ++）$\to$ 运动风格先验与模仿生成策略（AMP / ACT / Diffusion Policy / VLA）$\to$ 计算图审计与横评边界”的主线组织。

## 2. 核心知识地图

```mermaid
flowchart TD
    A["1.强化学习基础 (MDP / GAE)"] --> B["2.核心强化学习算法 (PPO)"]
    B --> C["3.足式RL系统与奖励工程"]
    C --> D["4.历史表征与特权学习 (HiMLoco / CTS / MoE)"]
    C --> E["5.隐式估计与多模态感知 (DreamWaQ / ++)"]
    C --> F["6.模仿学习与运动先验 (AMP / DP / VLA)"]
    D --> G["7.训练机制对照与Sim2Real"]
    E --> G
    F --> G
```

## 3. 学习目标

完成本体系后，应当能够：

- 掌握 POMDP 观测边界、Bellman 方程、GAE 边界双开关 $(b_t,c_t)$ 以及 PPO-Clip 密度比更新机制。
- 独立构建四足五层奖励体系（任务、稳定、动作质量、接触步态、硬终止），定量选定指数核宽，系统排查 Reward Hacking 与滞回课程失效。
- 拆解 HiMLoco、CTS、MoE-CTS、DreamWaQ、DreamWaQ++ 与 AMP 的前向计算图、损失梯度归属、`detach()` 截断边以及部署期模块裁剪边界。
- 理解行为克隆 $\mathcal O(\epsilon T^2)$ 协变量偏移、MSE 多峰均值坍缩、ACT 动作分块与时间集成、Diffusion Policy 得分场反向去噪以及 VLA + 残差 RL 的分层协同机制。

## 4. 前置知识

| 前置知识 | 对应体系 | 使用场景 |
|---|---|---|
| 概率统计与高斯分布 | [一、数学基础](../01_数学基础/index.md) | 随机策略密度比、KL 散度、VAE 重参数化、DDPM 扩散加噪与去噪 |
| 关节 PD 与阻抗控制接口 | [五、控制理论与算法](../05_控制理论与算法/index.md) | 策略输出关节目标偏移或动作块轨迹经底层高频环转为力矩 |
| Isaac Lab / MuJoCo 跨引擎对齐 | [八、机器人工程与系统实现](../08_机器人工程与系统实现/index.md) | 并行采样吞吐、物理参数核验与 500 Hz 跨仿真体检 |

## 5. 分目录简介

| 分目录 | 核心内容 |
|---|---|
| [1.强化学习基础](1.强化学习基础/index.md) | MDP/POMDP 状态—观测分离、Bellman 方程、TD/GAE 递推与边界双开关 |
| [2.核心强化学习算法](2.核心强化学习算法/index.md) | PPO 采样/更新双闭环、概率密度比 $\rho_t$、PPO-Clip 与 $k_3$ 监控 |
| [3.足式RL系统与奖励工程](3.足式RL系统与奖励工程/index.md) | 残差 PD 控制链、Sim-to-Real 六大红线、五层奖励与滞回课程诊断 |
| [4.历史表征与特权学习](4.历史表征与特权学习/index.md) | HiMLoco（显式速度 + SwAV 原型）、CTS（并发师生）、MoE-CTS（多专家门控与 $K^2$ 尺度） |
| [5.隐式估计与多模态感知](5.隐式估计与多模态感知/index.md) | DreamWaQ（CENet / VAE / AdaBoot）、DreamWaQ++（HEM / PointNet / 对比与互信息） |
| [6.模仿学习与运动先验](6.模仿学习与运动先验/index.md) | AMP 对抗风格先验；行为克隆、DAgger、ACT、Diffusion Policy 与 VLA 具身前沿 |
| [7.训练机制对照与Sim2Real](7.训练机制对照与Sim2Real/index.md) | 全框架梯度矩阵与停梯度审计、七大足式框架横评、28 条纠错与溯源附录 |

## 6. 与其他体系的联系

| 知识内容 | 后续应用 |
|---|---|
| 本体观测与估计器融合 | 与 [四、感知与状态估计](../04_感知与状态估计/index.md) 互为补充（传统估计 vs 隐式编码器） |
| 奖励设计、课程与 Sim-to-Real | [十二自由度并联腿四足](../09_个人项目集合/index.md) 强化学习迁移与实机部署 |

## 7. 学习进度

<!-- PROGRESS:START -->
| 分目录 / 模块 | 专题 | 类型 | 掌握等级 | 已验证维度 | 最近更新 |
|---|---|---|---|---|---|
| 1.强化学习基础 | [MDP、Bellman 方程与 GAE 优势估计](1.强化学习基础/MDP与Bellman与GAE.md) | 理论 | `L4` | `derivation`, `python` | 2026-12-27 |
| 2.核心强化学习算法 | [PPO 算法原理与裁剪更新](2.核心强化学习算法/PPO算法原理与更新.md) | 算法 | `L4` | `derivation`, `python` | 2026-12-27 |
| 3.足式RL系统与奖励工程 | [足式 RL 接口、模块分工与 Sim-to-Real 边界](3.足式RL系统与奖励工程/足式RL接口与Sim2Real.md) | 工程 | `L4` | `derivation`, `python` | 2026-12-27 |
| 3.足式RL系统与奖励工程 | [五层奖励设计与 Reward Hacking 防护](3.足式RL系统与奖励工程/五层奖励设计与Hacking防护.md) | 工程 | `L4` | `derivation`, `python` | 2026-12-27 |
| 3.足式RL系统与奖励工程 | [课程学习、多维监控与训练异常诊断](3.足式RL系统与奖励工程/课程学习与训练诊断.md) | 工程 | `L4` | `derivation` | 2026-12-27 |
| 4.历史表征与特权学习 | [HiMLoco：历史表征与双向原型学习](4.历史表征与特权学习/HiMLoco历史表征与原型学习.md) | 论文 | `L4` | `derivation`, `python` | 2026-12-27 |
| 4.历史表征与特权学习 | [CTS：并发师生强化学习](4.历史表征与特权学习/CTS并发师生强化学习.md) | 论文 | `L4` | `derivation` | 2026-12-27 |
| 4.历史表征与特权学习 | [MoE-CTS：多专家门控历史表征](4.历史表征与特权学习/MoE_CTS多专家门控表征.md) | 论文 | `L4` | `derivation`, `python` | 2026-12-27 |
| 5.隐式估计与多模态感知 | [DreamWaQ：隐式状态估计与 VAE 上下文表征](5.隐式估计与多模态感知/DreamWaQ隐式估计与VAE表征.md) | 论文 | `L4` | `derivation`, `python` | 2026-12-27 |
| 5.隐式估计与多模态感知 | [DreamWaQ++：多模态融合、HEM 与对比感知](5.隐式估计与多模态感知/DreamWaQ_PP多模态感知与融合.md) | 论文 | `L4` | `derivation`, `python` | 2026-12-27 |
| 6.模仿学习与运动先验 | [AMP：对抗运动先验与风格奖励](6.模仿学习与运动先验/AMP对抗运动先验.md) | 论文 | `L4` | `derivation`, `python` | 2026-12-27 |
| 6.模仿学习与运动先验 | [行为克隆、Diffusion Policy 与 VLA 具身前沿](6.模仿学习与运动先验/行为克隆与Diffusion_Policy及VLA前沿.md) | 算法 | `L4` | `derivation`, `python` | 2026-12-27 |
| 7.训练机制对照与Sim2Real | [损失梯度归属、停止梯度与符号总览](7.训练机制对照与Sim2Real/损失梯度与停止梯度总览.md) | 理论 | `L4` | `derivation` | 2026-12-27 |
| 7.训练机制对照与Sim2Real | [七大足式强化学习框架横评与纠错清单](7.训练机制对照与Sim2Real/七大足式RL框架横评与纠错清单.md) | 理论 | `L4` | `derivation` | 2026-12-27 |
<!-- PROGRESS:END -->
