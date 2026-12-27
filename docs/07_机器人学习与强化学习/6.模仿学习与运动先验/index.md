# 6. 模仿学习与运动先验

本分目录围绕“无动作标签的状态转移风格先验”与“多峰动作生成模仿策略”两条主线展开：前半部分剖析 AMP 对抗运动先验的 LSGAN 判别机制与标量奖励传导；后半部分将视角从足式运动扩展至操作与具身基础策略，系统推导行为克隆协变量偏移、ACT 动作分块、Diffusion Policy 条件反向去噪以及 VLA + 残差 RL 分层架构。

## 本目录专题

| 序号 | 专题文档 | 核心内容 |
|---|---|---|
| 1 | [AMP 对抗运动先验](AMP对抗运动先验.md) | 相邻状态转移特征、LSGAN 目标 $\pm 1$、非负风格奖励、双通道梯度隔离与排障 |
| 2 | [行为克隆、Diffusion Policy 与 VLA 具身前沿](行为克隆与Diffusion_Policy及VLA前沿.md) | $\mathcal O(\epsilon T^2)$ 协变量偏移、DAgger、MSE 多峰均值坍缩、ACT、DDPM 去噪与 VLA 混合控制 |

## 阅读建议

建议先从 `AMP对抗运动先验.md` 掌握无动作标签风格先验与 PPO 的解耦，再通过 `行为克隆与Diffusion_Policy及VLA前沿.md` 衔接生成式动作块与具身大模型前沿，并配合 `code/rl/test_rl_algorithms.py` 验证数值性质。
