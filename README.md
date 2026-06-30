# 基于势博弈的多用户干扰信道分布式功率控制

> **Potential Game-Based Distributed Power Control and Equilibrium Analysis for Multi-User Interference Channels**

本项目实现多用户干扰信道（Interference Channel）下的非合作功率控制博弈仿真：通过分布式最佳响应（Best Response）算法求解纳什均衡（NE），并与社会最优（Social Optimum）及多种基线策略对比，评估无政府代价（Price of Anarchy, PoA）与算法收敛性。

详细理论推导与实验分析见 [`report.md`](report.md)。

---

## 项目结构

```
athingforcon/
├── config.py          # 仿真参数、信道模型、效用函数、最佳响应闭式解
├── algorithms.py      # BR 动态、Gauss-Seidel 变体、社会最优求解、PoA 计算
├── visualization.py   # 论文级图表生成（Fig 1–10）
├── main.py            # 仿真主入口：单次分析 + Monte Carlo + 出图
├── report.md          # 完整研究报告
└── figures/           # 运行后生成的图表（PDF + PNG）
```

---

## 运行环境

### 系统要求

| 项目 | 要求 |
|------|------|
| 操作系统 | Windows / Linux / macOS |
| Python | **3.10+**（开发测试版本：**3.12.9**） |
| 内存 | ≥ 4 GB（完整出图模式建议 ≥ 8 GB） |
| 磁盘 | ≥ 200 MB（含图表输出） |

### Python 依赖（开发测试版本）

以下为项目开发时验证通过的版本，可自行安装相同或兼容版本：

| 包 | 版本 | 用途 |
|----|------|------|
| numpy | 2.5.0 | 数值计算 |
| scipy | 1.18.0 | 社会最优优化（L-BFGS-B） |
| matplotlib | 3.11.0 | 图表绘制 |
| seaborn | 0.13.2 | 配色与统计可视化 |

`matplotlib` 会自动拉取 `pillow`、`contourpy` 等绘图相关依赖，无需单独指定。

---

## 环境配置

进入项目目录后，按你的习惯创建并激活 Python 环境（`venv`、`conda` 等均可），然后安装依赖。

**安装指定版本（与开发环境一致）：**

```bash
pip install numpy==2.5.0 scipy==1.18.0 matplotlib==3.11.0 seaborn==0.13.2
```

**或使用最低兼容版本（更宽松）：**

```bash
pip install "numpy>=2.0" "scipy>=1.10" "matplotlib>=3.8" "seaborn>=0.13"
```

**验证安装：**

```bash
python --version
python -c "import numpy, scipy, matplotlib, seaborn; print('OK')"
```

---

## 复现步骤

以下命令均在项目根目录、已激活的 Python 环境中执行。

### 1. 快速验证（约 5–10 秒）

跳过出图，使用缩减参数快速确认环境正常：

```bash
python main.py --quick --no-plot
```

预期输出包括：单次信道实现的 NE 收敛、PoA 数值、Monte Carlo 汇总统计。

### 2. 完整仿真（约 1–3 分钟，不含出图）

默认参数：`N=10` 用户，50 次 Monte Carlo 试验：

```bash
python main.py --no-plot
```

### 3. 完整复现（仿真 + 全部 10 张论文图）

```bash
python main.py
```

完整运行将依次执行：

1. **单次实现分析** — 展示博弈模型、NE 验证、社会最优、基线对比、Jacobi vs Gauss-Seidel
2. **Monte Carlo 仿真** — 多信道实现下的 PoA、收敛迭代次数统计
3. **图表生成** — 输出 Fig 1–10 至 `figures/` 目录（每张图含 `.pdf` 与 `.png`）

> **注意：** 完整出图模式耗时较长（约 10–30 分钟，取决于 CPU），因参数扫描（Fig 5–8）涉及大量独立优化。

### 4. 仅生成图表

若已完成仿真逻辑验证，可单独运行可视化模块：

```bash
python visualization.py
```

### 命令行参数

| 参数 | 说明 |
|------|------|
| （无） | 完整模式：`N=10`，Monte Carlo 50 次，生成全部图表 |
| `--quick` | 快速模式：`N=6`，Monte Carlo 10 次，迭代上限 100 |
| `--no-plot` | 仅运行数值仿真，跳过 `visualization.py` |

---

## 输出说明

| 输出 | 位置 | 内容 |
|------|------|------|
| 控制台日志 | 终端 | NE/SO 效用、PoA、收敛迭代次数、基线对比 |
| 论文图表 | `figures/` | `fig1_convergence` … `fig10_algorithm_comparison`（PDF + PNG） |

各图含义：

| 图号 | 文件名前缀 | 内容 |
|------|-----------|------|
| Fig 1 | `fig1_convergence` | 最佳响应动态收敛轨迹 |
| Fig 2 | `fig2_utility_comparison` | NE / SO / 基线效用对比 |
| Fig 3 | `fig3_power_allocation` | 功率分配与信道增益矩阵 |
| Fig 4 | `fig4_sinr_distribution` | 均衡态 SINR 分布 |
| Fig 5 | `fig5_sweep_N` | 用户数 N 参数扫描 |
| Fig 6 | `fig6_sweep_alpha` | 功率价格 α 参数扫描 |
| Fig 7 | `fig7_sweep_interference` | 交叉信道增益参数扫描 |
| Fig 8 | `fig8_price_of_anarchy` | PoA 统计分析 |
| Fig 9 | `fig9_potential_analysis` | 势函数演化与势博弈性质验证 |
| Fig 10 | `fig10_algorithm_comparison` | Jacobi vs Gauss-Seidel 对比 |

---

## 关键参数

可在 `config.py` 的 `GameConfig` 中修改，或通过 `main.py` 内联覆盖：

| 参数 | 默认值 | 含义 |
|------|--------|------|
| `N` | 10 | 发射-接收对数量 |
| `B` | 1e6 Hz | 系统带宽 |
| `alpha` | 4e6 | 单位功率代价系数 |
| `P_max` | 1.0 W | 最大发射功率 |
| `sigma2` | 1e-12 W | 噪声功率 |
| `direct_gain_mean` | 1.0 | 直达链路增益均值 |
| `cross_gain_mean` | 0.02 | 交叉干扰增益均值 |
| `damping` | 0.7 | BR 更新阻尼因子 η |
| `epsilon` | 1e-8 | 收敛阈值（max\|Δp\|） |
| `channel_seed` | 42 | 信道随机种子（可复现） |

---

## 模块依赖关系

```
main.py
  ├── config.py        (GameConfig, 信道/效用/SINR/最佳响应)
  ├── algorithms.py  (BR 动态, 社会最优, PoA)
  │     └── config.py
  └── visualization.py
        ├── config.py
        └── algorithms.py
```

---

## 参考文献

- Monderer & Shapley (1996), *Potential Games*, Games and Economic Behavior
- Saraydar, Mandayam & Goodman (2002), *Efficient power control via pricing in wireless data networks*, IEEE Trans. Commun.

---

## 常见问题

**Q: `ModuleNotFoundError: No module named 'numpy'` 等导入错误？**  
A: 确认已在当前 Python 环境中执行上述 `pip install` 命令，并用同一环境中的 `python` 运行脚本。

**Q: 图表未生成？**  
A: 检查是否使用了 `--no-plot`；完整出图需较长时间，请等待控制台输出 `All figures saved to:`。

**Q: 如何复现 report.md 中的具体数值？**  
A: 保持 `channel_seed=42`、`random_seed=12345`（`GameConfig` 默认值），使用完整模式（非 `--quick`）运行。
