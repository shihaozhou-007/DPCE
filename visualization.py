"""
=============================================================================
Publication-Quality Visualization Module
=============================================================================
Generates all figures for the power control game analysis report.
Styled for IEEE/ACM conference paper standards.

图表流水线：
  generate_all_figures() 在固定 channel_seed 下生成 H，保证 Fig 1–4 与单次分析一致；
  Fig 5–8 为参数扫描（计算量大）；Fig 9–10 为势函数与算法对比专项图。

输出：figures/ 下每张图同时保存 PDF（矢量）与 PNG（300 DPI）。
=============================================================================
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, LogLocator
from matplotlib.patches import Patch
import seaborn as sns
from typing import Dict, List, Optional, Tuple
import os
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# Import core utilities
from config import (
    GameConfig, generate_channels, ChannelRealization,
    utility, sum_utility, sum_rate, compute_sinr, compute_potential,
    best_response_vector,
)
from algorithms import (
    best_response_dynamics, gauss_seidel_best_response,
    solve_social_optimum, compute_baselines, compute_price_of_anarchy,
)

# ============================================================================
# Global Plot Style — IEEE/ACM Standard
# ============================================================================

# Color palette (colorblind-friendly)
COLORS = {
    'ne': '#2166AC',          # Blue — Nash Equilibrium
    'so': '#B2182B',          # Red — Social Optimum
    'uniform': '#4DAF4A',     # Green — Uniform baseline
    'maxpower': '#FF7F00',    # Orange — Max Power baseline
    'propfair': '#984EA3',    # Purple — Proportional Fair
    'random': '#A65628',      # Brown — Random
    'minpower': '#999999',    # Gray — Min Power
    'user_colors': sns.color_palette("husl", 20),
}

STYLE = {
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
    'font.family': 'serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 9,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'lines.linewidth': 1.8,
    'lines.markersize': 5,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
}

plt.rcParams.update(STYLE)

# 图表输出目录；与 main.py 控制台提示一致
OUTPUT_DIR = 'E:/athingforcon/figures'
os.makedirs(OUTPUT_DIR, exist_ok=True)


def save_figure(fig, name: str):
    """Save figure in multiple formats — PDF 用于论文排版，PNG 用于预览。"""
    for fmt in ['.pdf', '.png']:
        path = os.path.join(OUTPUT_DIR, name + fmt)
        fig.savefig(path, format=fmt.lstrip('.'))
    print(f"  Saved: {name}[.pdf, .png]")


# ============================================================================
# Figure 1: Convergence of Best Response Dynamics
# ============================================================================

def plot_convergence(result, cfg, save: bool = True):
    """
    Multi-panel convergence plot showing:
      (a) Power trajectory for each user
      (b) Utility trajectory for each user
      (c) max|Δp| vs iteration
      (d) Potential function evolution
    """
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    N = result.p_history.shape[1]
    iters = np.arange(result.n_iterations + 1)
    colors_u = sns.color_palette("viridis", N)

    # (a) Power trajectory
    ax = axes[0, 0]
    for i in range(N):
        ax.plot(iters, result.p_history[:, i], color=colors_u[i],
                alpha=0.8, lw=1.2, label=f'Link {i+1}')
    ax.axhline(y=cfg.P_max, color='gray', ls='--', lw=0.8, alpha=0.5)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Transmit Power (W)')
    ax.set_title('(a) Power Trajectory')
    if N <= 10:
        ax.legend(loc='best', fontsize=7, ncol=2)

    # (b) Utility trajectory
    ax = axes[0, 1]
    for i in range(N):
        ax.plot(iters, result.u_history[:, i], color=colors_u[i],
                alpha=0.8, lw=1.2)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Utility (bps)')
    ax.set_title('(b) Utility Trajectory')

    # (c) max|Δp| convergence
    ax = axes[1, 0]
    if result.n_iterations > 1:
        delta_p = np.max(np.abs(np.diff(result.p_history, axis=0)), axis=1)
        ax.semilogy(iters[1:], delta_p, 'b-', lw=1.5)
    ax.axhline(y=cfg.epsilon, color='r', ls='--', lw=0.8,
               label=f'ε = {cfg.epsilon:.0e}')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('max|Δp|')
    ax.set_title('(c) Convergence Error')
    ax.legend(fontsize=8)

    # (d) Potential function (for high-SINR exact potential game)
    ax = axes[1, 1]
    if result.phi_history is not None:
        phi_rel = result.phi_history - result.phi_history[-1]
        ax.plot(iters, phi_rel, 'g-', lw=1.5)
        ax.set_ylabel('Φ(p) − Φ(p*)')
    ax.set_xlabel('Iteration')
    ax.set_title('(d) Potential Function')
    ax.axhline(y=0, color='gray', ls='--', lw=0.5)

    fig.suptitle('Convergence of Distributed Best Response Dynamics',
                 fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()

    if save:
        save_figure(fig, 'fig1_convergence')
    return fig


# ============================================================================
# Figure 2: Utility Comparison — Bar Chart
# ============================================================================

def plot_utility_comparison(ne_result, so_result, baselines, cfg, save: bool = True):
    """
    Bar chart comparing:
      - Individual utilities under NE, SO, and baselines
      - Sum utility
    """
    N = cfg.N
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # (a) Sum utility comparison
    ax = axes[0]
    schemes = ['NE', 'SO', 'Uniform', 'MaxPower', 'PropFair', 'Random']
    sum_utils = [
        np.sum(ne_result.final_u),
        so_result['sum_u_opt'],
        baselines['Uniform']['sum_u'],
        baselines['MaxPower']['sum_u'],
        baselines['PropFair']['sum_u'],
        baselines['Random']['sum_u'],
    ]
    colors = [COLORS['ne'], COLORS['so'], COLORS['uniform'],
              COLORS['maxpower'], COLORS['propfair'], COLORS['random']]
    bars = ax.bar(schemes, sum_utils, color=colors, edgecolor='black', linewidth=0.5)
    ax.set_ylabel('Sum Utility (bps)')
    ax.set_title('(a) Social Welfare Comparison')
    ax.tick_params(axis='x', rotation=30)
    # Add value labels
    for bar, val in zip(bars, sum_utils):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(sum_utils) * 0.01,
                f'{val:.2e}', ha='center', va='bottom', fontsize=8)

    # (b) Individual utility distribution (NE vs SO)
    ax = axes[1]
    x = np.arange(1, N + 1)
    width = 0.35
    ax.bar(x - width/2, ne_result.final_u, width, color=COLORS['ne'],
           edgecolor='black', linewidth=0.3, label='Nash Equilibrium')
    ax.bar(x + width/2, so_result['u_opt'], width, color=COLORS['so'],
           edgecolor='black', linewidth=0.3, alpha=0.8, label='Social Optimum')
    ax.set_xlabel('Link Index')
    ax.set_ylabel('Utility (bps)')
    ax.set_title('(b) Per-User Utility: NE vs SO')
    ax.legend(fontsize=9)
    ax.set_xticks(x)

    fig.suptitle('Utility and Social Welfare Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save:
        save_figure(fig, 'fig2_utility_comparison')
    return fig


# ============================================================================
# Figure 3: Power Allocation Patterns
# ============================================================================

def plot_power_allocation(ne_result, so_result, baselines, H, cfg, save: bool = True):
    """
    Show power allocation across users for different schemes,
    along with channel conditions.
    """
    N = cfg.N
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # (a) Power allocation comparison
    ax = axes[0]
    x = np.arange(1, N + 1)
    width = 0.2
    ax.bar(x - 1.5*width, ne_result.final_p, width, color=COLORS['ne'],
           edgecolor='black', linewidth=0.3, label='NE')
    ax.bar(x - 0.5*width, so_result['p_opt'], width, color=COLORS['so'],
           edgecolor='black', linewidth=0.3, alpha=0.8, label='SO')
    ax.bar(x + 0.5*width, baselines['Uniform']['p'], width, color=COLORS['uniform'],
           edgecolor='black', linewidth=0.3, alpha=0.7, label='Uniform')
    ax.bar(x + 1.5*width, baselines['PropFair']['p'], width, color=COLORS['propfair'],
           edgecolor='black', linewidth=0.3, alpha=0.7, label='PropFair')
    ax.set_xlabel('Link Index')
    ax.set_ylabel('Power (W)')
    ax.set_title('(a) Power Allocation by Scheme')
    ax.legend(fontsize=8, ncol=2)
    ax.set_xticks(x)

    # (b) Channel gains heatmap
    ax = axes[1]
    H_db = 10 * np.log10(H + 1e-30)
    im = ax.imshow(H_db, cmap='YlOrRd', aspect='auto', interpolation='nearest')
    ax.set_xlabel('Transmitter j')
    ax.set_ylabel('Receiver i')
    ax.set_title('(b) Channel Gain Matrix [dB]')
    plt.colorbar(im, ax=ax, label='Gain [dB]', shrink=0.8)
    # Annotate diagonal
    for i in range(N):
        ax.annotate(f'{H_db[i,i]:.0f}', (i, i), ha='center', va='center',
                    fontsize=7, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))

    fig.suptitle('Power Allocation and Channel Conditions', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save:
        save_figure(fig, 'fig3_power_allocation')
    return fig


# ============================================================================
# Figure 4: SINR Distribution at Equilibrium
# ============================================================================

def plot_sinr_distribution(ne_result, so_result, baselines, H, cfg, save: bool = True):
    """
    SINR CDF and per-user SINR at equilibrium.
    """
    from config import compute_sinr

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # (a) SINR comparison per user
    ax = axes[0]
    N = cfg.N
    x = np.arange(1, N + 1)
    sinr_ne = compute_sinr(ne_result.final_p, H, cfg.sigma2)
    sinr_so = compute_sinr(so_result['p_opt'], H, cfg.sigma2)
    sinr_uniform = compute_sinr(baselines['Uniform']['p'], H, cfg.sigma2)

    sinr_ne_db = 10 * np.log10(sinr_ne + 1e-30)
    sinr_so_db = 10 * np.log10(sinr_so + 1e-30)
    sinr_uniform_db = 10 * np.log10(sinr_uniform + 1e-30)

    ax.plot(x, sinr_ne_db, 'o-', color=COLORS['ne'], lw=1.5, ms=6, label='NE')
    ax.plot(x, sinr_so_db, 's--', color=COLORS['so'], lw=1.5, ms=6, label='SO')
    ax.plot(x, sinr_uniform_db, '^:', color=COLORS['uniform'], lw=1.5, ms=6, label='Uniform')
    ax.set_xlabel('Link Index')
    ax.set_ylabel('SINR [dB]')
    ax.set_title('(a) Per-Link SINR Comparison')
    ax.legend()
    ax.set_xticks(x)

    # (b) SINR CDF
    ax = axes[1]
    for label, sinr_vals, color, ls in [
        ('NE', sinr_ne_db, COLORS['ne'], '-'),
        ('SO', sinr_so_db, COLORS['so'], '--'),
        ('Uniform', sinr_uniform_db, COLORS['uniform'], ':'),
        ('MaxPower', 10*np.log10(compute_sinr(baselines['MaxPower']['p'], H, cfg.sigma2) + 1e-30), COLORS['maxpower'], '-.'),
    ]:
        sorted_vals = np.sort(sinr_vals)
        cdf = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals)
        ax.plot(sorted_vals, cdf, lw=1.8, color=color, ls=ls, label=label)
    ax.set_xlabel('SINR [dB]')
    ax.set_ylabel('CDF')
    ax.set_title('(b) SINR Cumulative Distribution')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    fig.suptitle('SINR Analysis at Equilibrium', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save:
        save_figure(fig, 'fig4_sinr_distribution')
    return fig


# ============================================================================
# Figure 5: Parameter Sweep — Number of Users N
# ============================================================================

def parameter_sweep_N(cfg: 'GameConfig', N_values: List[int] = None,
                      n_trials: int = 30, save: bool = True):
    """
    Sweep over number of users N and analyze:
      - Sum utility
      - Sum rate
      - Price of Anarchy
      - Convergence iterations
      - Average SINR
    """
    if N_values is None:
        N_values = [2, 4, 6, 8, 10, 12, 15, 18, 20]

    from config import GameConfig, generate_channels
    from algorithms import best_response_dynamics, solve_social_optimum, \
        compute_baselines, compute_price_of_anarchy

    results = {n: {'sum_u_ne': [], 'sum_u_so': [], 'sum_u_uniform': [],
                   'sum_rate_ne': [], 'poa': [], 'n_iter': [],
                   'avg_sinr_ne': [], 'avg_sinr_so': []}
               for n in N_values}

    print("\n=== Parameter Sweep: Number of Users N ===")
    for n in N_values:
        print(f"  N = {n:2d}...", end=" ", flush=True)
        for trial in range(n_trials):
            # 每个 (N, trial) 独立信道；seed 步进避免不同 N 间复用同一 H
            cfg_N = GameConfig(N=n, channel_seed=cfg.channel_seed + trial * 1000,
                               random_seed=cfg.random_seed + trial)
            H = generate_channels(cfg_N).H

            # NE
            ne_res = best_response_dynamics(H, cfg_N, verbose=False)
            sum_u_ne = np.sum(ne_res.final_u)
            sum_r_ne = sum(compute_sinr(ne_res.final_p, H, cfg_N.sigma2))

            # SO
            so_res = solve_social_optimum(H, cfg_N)
            sum_u_so = so_res['sum_u_opt']
            sum_r_so = sum(compute_sinr(so_res['p_opt'], H, cfg_N.sigma2))

            # Baseline
            bl = compute_baselines(H, cfg_N)
            sum_u_uni = bl['Uniform']['sum_u']

            results[n]['sum_u_ne'].append(sum_u_ne)
            results[n]['sum_u_so'].append(sum_u_so)
            results[n]['sum_u_uniform'].append(sum_u_uni)
            results[n]['sum_rate_ne'].append(sum_r_ne)
            results[n]['poa'].append(sum_u_so / max(sum_u_ne, 1e-10))
            results[n]['n_iter'].append(ne_res.n_iterations)

        # Statistics
        for key in results[n]:
            results[n][key] = {
                'mean': np.mean(results[n][key]),
                'std': np.std(results[n][key]),
            }
        print(f"PoA = {results[n]['poa']['mean']:.3f}, "
              f"Iters = {results[n]['n_iter']['mean']:.1f}")

    # Plot
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))

    def plot_with_error(ax, x, data, key, color, label, ylabel):
        means = [data[n][key]['mean'] for n in x]
        stds = [data[n][key]['std'] for n in x]
        ax.errorbar(x, means, yerr=stds, color=color, lw=2, marker='o',
                    ms=7, capsize=4, capthick=1.5, label=label)
        ax.set_xlabel('Number of Users (N)')
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)

    # (a) Sum utility
    ax = axes[0, 0]
    plot_with_error(ax, N_values, results, 'sum_u_ne', COLORS['ne'], 'NE', 'Sum Utility (bps)')
    plot_with_error(ax, N_values, results, 'sum_u_so', COLORS['so'], 'SO', 'Sum Utility (bps)')
    plot_with_error(ax, N_values, results, 'sum_u_uniform', COLORS['uniform'], 'Uniform', 'Sum Utility (bps)')
    ax.set_title('(a) Sum Utility vs N')
    ax.legend(fontsize=8)

    # (b) Price of Anarchy
    ax = axes[0, 1]
    plot_with_error(ax, N_values, results, 'poa', '#E41A1C', None, 'Price of Anarchy')
    ax.axhline(y=1.0, color='gray', ls='--', lw=0.8)
    ax.set_title('(b) Price of Anarchy vs N')

    # (c) Convergence iterations
    ax = axes[0, 2]
    plot_with_error(ax, N_values, results, 'n_iter', '#4A90D9', None, 'Iterations to Converge')
    ax.set_title('(c) Convergence Speed vs N')

    # (d)-(f): individual trial scatter for selected N
    selected_Ns = N_values[:min(4, len(N_values))]
    for idx, n in enumerate(selected_Ns):
        ax = axes[1, idx % 3]
        # Re-run one trial per N for detailed data
        cfg_N = GameConfig(N=n, channel_seed=cfg.channel_seed,
                           random_seed=cfg.random_seed)
        H = generate_channels(cfg_N).H
        ne_res = best_response_dynamics(H, cfg_N, verbose=False)
        ax.plot(ne_res.p_history[:, 0], ne_res.p_history[:, 1],
                '.-', lw=0.5, ms=3, alpha=0.7)
        ax.scatter(ne_res.p_history[0, 0], ne_res.p_history[0, 1],
                   c='green', s=80, marker='*', zorder=5, label='Start')
        ax.scatter(ne_res.p_history[-1, 0], ne_res.p_history[-1, 1],
                   c='red', s=80, marker='o', zorder=5, label='NE')
        ax.set_xlabel('p₁ (W)'); ax.set_ylabel('p₂ (W)')
        ax.set_title(f'N = {n} — Phase Portrait')
        ax.legend(fontsize=7)

    fig.suptitle('Impact of Network Size (N) on Game Equilibrium',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save:
        save_figure(fig, 'fig5_sweep_N')
    return fig, results


# ============================================================================
# Figure 6: Parameter Sweep — Power Price α
# ============================================================================

def parameter_sweep_alpha(cfg: 'GameConfig',
                          alpha_values: Optional[List[float]] = None,
                          save: bool = True):
    """
    Sweep over power cost coefficient α.
    Larger α → users transmit less → lower interference but also lower rate.
    """
    if alpha_values is None:
        alpha_values = np.logspace(3, 7, 15)  # 1e3 to 1e7

    from config import GameConfig, generate_channels
    from algorithms import best_response_dynamics, solve_social_optimum, \
        compute_baselines

    cfg_base = GameConfig(channel_seed=cfg.channel_seed)
    H = generate_channels(cfg_base).H  # 固定拓扑，仅扫描 α 对均衡的影响

    results = {'alpha': [], 'sum_u_ne': [], 'sum_u_so': [], 'sum_u_uniform': [],
               'avg_power_ne': [], 'avg_power_so': [], 'avg_sinr_ne': [],
               'sum_rate_ne': [], 'sum_rate_so': [],
               'poa': [], 'n_users_active': []}

    print("\n=== Parameter Sweep: Power Price alpha ===")
    for alpha in alpha_values:
        cfg_a = GameConfig(
            N=cfg_base.N, alpha=alpha,
            channel_seed=cfg.channel_seed,
            sigma2=cfg_base.sigma2, P_max=cfg_base.P_max,
            B=cfg_base.B, max_iterations=300,
        )
        H_a = generate_channels(cfg_a).H

        ne_res = best_response_dynamics(H_a, cfg_a, verbose=False)
        so_res = solve_social_optimum(H_a, cfg_a)
        bl = compute_baselines(H_a, cfg_a)

        results['alpha'].append(alpha)
        results['sum_u_ne'].append(np.sum(ne_res.final_u))
        results['sum_u_so'].append(so_res['sum_u_opt'])
        results['sum_u_uniform'].append(bl['Uniform']['sum_u'])
        results['avg_power_ne'].append(np.mean(ne_res.final_p))
        results['avg_power_so'].append(np.mean(so_res['p_opt']))
        results['avg_sinr_ne'].append(np.mean(compute_sinr(ne_res.final_p, H_a, cfg_a.sigma2)))
        results['sum_rate_ne'].append(sum_rate(ne_res.final_p, H_a, cfg_a))
        results['sum_rate_so'].append(so_res['sum_rate_opt'])
        results['poa'].append(so_res['sum_u_opt'] / max(np.sum(ne_res.final_u), 1e-10))
        results['n_users_active'].append(np.sum(ne_res.final_p > 1e-6))

        print(f"  alpha = {alpha:.1e}: PoA={results['poa'][-1]:.3f}, "
              f"Avg Power={results['avg_power_ne'][-1]:.4f}W, "
              f"Active={results['n_users_active'][-1]}")

    # Plot
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    alpha_arr = np.array(results['alpha'])

    # (a) Sum utility vs α
    ax = axes[0, 0]
    ax.loglog(alpha_arr, results['sum_u_ne'], 'o-', color=COLORS['ne'], lw=2, ms=6, label='NE')
    ax.loglog(alpha_arr, results['sum_u_so'], 's--', color=COLORS['so'], lw=2, ms=6, label='SO')
    ax.loglog(alpha_arr, results['sum_u_uniform'], '^:', color=COLORS['uniform'], lw=2, ms=6, label='Uniform')
    ax.set_xlabel('Power Price α')
    ax.set_ylabel('Sum Utility (bps)')
    ax.set_title('(a) Social Welfare vs α')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, which='both')

    # (b) Average power vs α
    ax = axes[0, 1]
    ax.loglog(alpha_arr, results['avg_power_ne'], 'o-', color=COLORS['ne'], lw=2, ms=6, label='NE')
    ax.loglog(alpha_arr, results['avg_power_so'], 's--', color=COLORS['so'], lw=2, ms=6, label='SO')
    ax.set_xlabel('Power Price α')
    ax.set_ylabel('Average Power (W)')
    ax.set_title('(b) Average Transmit Power vs α')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, which='both')

    # (c) Price of Anarchy vs α
    ax = axes[0, 2]
    ax.semilogx(alpha_arr, results['poa'], 'D-', color='#E41A1C', lw=2, ms=6)
    ax.set_xlabel('Power Price α')
    ax.set_ylabel('Price of Anarchy')
    ax.set_title('(c) PoA vs α')
    ax.axhline(y=1.0, color='gray', ls='--', lw=0.8)

    # (d) Sum rate vs α
    ax = axes[1, 0]
    ax.loglog(alpha_arr, results['sum_rate_ne'], 'o-', color=COLORS['ne'], lw=2, ms=6, label='NE')
    ax.loglog(alpha_arr, results['sum_rate_so'], 's--', color=COLORS['so'], lw=2, ms=6, label='SO')
    ax.set_xlabel('Power Price α')
    ax.set_ylabel('Sum Rate (bps)')
    ax.set_title('(d) Sum Rate vs α')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, which='both')

    # (e) Active users at NE
    ax = axes[1, 1]
    ax.semilogx(alpha_arr, results['n_users_active'], 'o-', color='#4A90D9', lw=2, ms=6)
    ax.set_xlabel('Power Price α')
    ax.set_ylabel('Number of Active Users')
    ax.set_title('(e) Active Users at NE vs α')
    ax.set_ylim(0, cfg_base.N + 1)

    # (f) Average SINR vs α
    ax = axes[1, 2]
    ax.loglog(alpha_arr, results['avg_sinr_ne'], 'o-', color=COLORS['ne'], lw=2, ms=6)
    ax.set_xlabel('Power Price α')
    ax.set_ylabel('Average SINR (linear)')
    ax.set_title('(f) Avg SINR at NE vs α')
    ax.grid(True, alpha=0.3, which='both')

    fig.suptitle('Impact of Power Cost Coefficient α', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save:
        save_figure(fig, 'fig6_sweep_alpha')
    return fig, results


# ============================================================================
# Figure 7: Parameter Sweep — Cross-Channel Gain
# ============================================================================

def parameter_sweep_interference(cfg: 'GameConfig',
                                 cross_gain_ratios: Optional[List[float]] = None,
                                 save: bool = True):
    """
    Sweep over cross-channel gain strength (relative to direct gain).
    Higher cross-gain → stronger interference → more strategic coupling.
    """
    if cross_gain_ratios is None:
        cross_gain_ratios = np.logspace(-3, np.log10(0.5), 12)

    from config import GameConfig, generate_channels
    from algorithms import best_response_dynamics, solve_social_optimum, \
        compute_baselines

    results = {'cross_gain': [], 'poa': [], 'sum_u_ne': [], 'sum_u_so': [],
               'avg_sinr_ne': [], 'n_iter': [], 'avg_power_ne': [],
               'utility_dispersion': []}

    print("\n=== Parameter Sweep: Cross-Channel Gain ===")
    for ratio in cross_gain_ratios:
        cfg_int = GameConfig(
            N=cfg.N, cross_gain_mean=ratio,
            channel_seed=cfg.channel_seed,
            sigma2=cfg.sigma2, P_max=cfg.P_max,
            B=cfg.B, alpha=cfg.alpha,
        )
        H = generate_channels(cfg_int).H

        ne_res = best_response_dynamics(H, cfg_int, verbose=False)
        so_res = solve_social_optimum(H, cfg_int)

        sum_u_ne = np.sum(ne_res.final_u)
        sum_u_so = so_res['sum_u_opt']
        sinr_ne = 10 * np.log10(compute_sinr(ne_res.final_p, H, cfg_int.sigma2) + 1e-30)

        results['cross_gain'].append(ratio)
        results['sum_u_ne'].append(sum_u_ne)
        results['sum_u_so'].append(sum_u_so)
        results['poa'].append(sum_u_so / max(sum_u_ne, 1e-10))
        results['avg_sinr_ne'].append(np.mean(sinr_ne))
        results['n_iter'].append(ne_res.n_iterations)
        results['avg_power_ne'].append(np.mean(ne_res.final_p))
        results['utility_dispersion'].append(np.std(ne_res.final_u))

        print(f"  Cross-gain = {ratio:.4f}: PoA={results['poa'][-1]:.4f}, "
              f"SINR={results['avg_sinr_ne'][-1]:.1f}dB, "
              f"Iters={ne_res.n_iterations}")

    # Plot
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    x = np.array(results['cross_gain'])

    # (a) PoA
    ax = axes[0, 0]
    ax.semilogx(x, results['poa'], 'D-', color='#E41A1C', lw=2, ms=6)
    ax.set_xlabel('Cross-Gain Mean (relative to direct)')
    ax.set_ylabel('Price of Anarchy')
    ax.set_title('(a) PoA vs Interference Strength')

    # (b) Sum utility
    ax = axes[0, 1]
    ax.semilogx(x, results['sum_u_ne'], 'o-', color=COLORS['ne'], lw=2, ms=6, label='NE')
    ax.semilogx(x, results['sum_u_so'], 's--', color=COLORS['so'], lw=2, ms=6, label='SO')
    ax.set_xlabel('Cross-Gain Mean')
    ax.set_ylabel('Sum Utility (bps)')
    ax.set_title('(b) Social Welfare vs Interference')
    ax.legend(fontsize=8)

    # (c) Avg SINR
    ax = axes[0, 2]
    ax.semilogx(x, results['avg_sinr_ne'], 'o-', color='#4A90D9', lw=2, ms=6)
    ax.set_xlabel('Cross-Gain Mean')
    ax.set_ylabel('Average SINR [dB]')
    ax.set_title('(c) Avg SINR at NE vs Interference')

    # (d) Convergence iterations
    ax = axes[1, 0]
    ax.semilogx(x, results['n_iter'], 's-', color='#FF7F00', lw=2, ms=6)
    ax.set_xlabel('Cross-Gain Mean')
    ax.set_ylabel('Iterations to Converge')
    ax.set_title('(d) Convergence Speed vs Interference')

    # (e) Avg power
    ax = axes[1, 1]
    ax.semilogx(x, results['avg_power_ne'], 'o-', color='#984EA3', lw=2, ms=6)
    ax.set_xlabel('Cross-Gain Mean')
    ax.set_ylabel('Average Power at NE (W)')
    ax.set_title('(e) Avg Transmit Power vs Interference')

    # (f) Utility dispersion
    ax = axes[1, 2]
    ax.semilogx(x, results['utility_dispersion'], 'o-', color='#A65628', lw=2, ms=6)
    ax.set_xlabel('Cross-Gain Mean')
    ax.set_ylabel('Std Dev of Utility at NE')
    ax.set_title('(f) Utility Fairness vs Interference')

    fig.suptitle('Impact of Interference Strength on Game Equilibrium',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save:
        save_figure(fig, 'fig7_sweep_interference')
    return fig, results


# ============================================================================
# Figure 8: Price of Anarchy Comprehensive Analysis
# ============================================================================

def plot_price_of_anarchy_analysis(cfg: 'GameConfig', n_trials: int = 80,
                                   save: bool = True):
    """
    Comprehensive PoA analysis:
      - Histogram of PoA across many channel realizations
      - PoA vs network load
      - Theoretical bounds comparison
    """
    from config import GameConfig, generate_channels
    from algorithms import best_response_dynamics, solve_social_optimum

    N_values = [3, 5, 8, 10, 15]
    all_poa = {n: [] for n in N_values}
    all_iters = {n: [] for n in N_values}

    print("\n=== Price of Anarchy Analysis ===")
    for n in N_values:
        print(f"  N = {n}...", end=" ", flush=True)
        for trial in range(n_trials):
            cfg_n = GameConfig(N=n, channel_seed=cfg.channel_seed + trial * 137,
                               random_seed=cfg.random_seed + trial)
            H = generate_channels(cfg_n).H
            ne_res = best_response_dynamics(H, cfg_n, verbose=False)
            so_res = solve_social_optimum(H, cfg_n)
            if ne_res.converged:
                poa = so_res['sum_u_opt'] / max(np.sum(ne_res.final_u), 1e-10)
                all_poa[n].append(poa)
                all_iters[n].append(ne_res.n_iterations)
        print(f"PoA = {np.mean(all_poa[n]):.3f} ± {np.std(all_poa[n]):.3f}")

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # (a) PoA histogram for each N (overlaid)
    ax = axes[0, 0]
    for n, color in zip(N_values, sns.color_palette("viridis", len(N_values))):
        ax.hist(all_poa[n], bins=25, alpha=0.4, color=color, label=f'N={n}',
                density=True, edgecolor='gray', linewidth=0.3)
    ax.set_xlabel('Price of Anarchy')
    ax.set_ylabel('Density')
    ax.set_title('(a) PoA Distribution by Network Size')
    ax.legend(fontsize=8)
    ax.axvline(x=1.0, color='k', ls='--', lw=0.8)

    # (b) PoA box plot
    ax = axes[0, 1]
    bp_data = [all_poa[n] for n in N_values]
    bp = ax.boxplot(bp_data, tick_labels=[f'N={n}' for n in N_values],
                    patch_artist=True, showfliers=True, widths=0.5)
    for patch, color in zip(bp['boxes'], sns.color_palette("viridis", len(N_values))):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_ylabel('Price of Anarchy')
    ax.set_title('(b) PoA Statistics')
    ax.axhline(y=1.0, color='k', ls='--', lw=0.8)
    ax.grid(True, alpha=0.3, axis='y')

    # (c) Scatter: PoA vs iterations
    ax = axes[1, 0]
    for n, color in zip(N_values, sns.color_palette("viridis", len(N_values))):
        ax.scatter(all_iters[n], all_poa[n], alpha=0.5, s=20, color=color,
                   label=f'N={n}', edgecolors='none')
    ax.set_xlabel('Iterations to Converge')
    ax.set_ylabel('Price of Anarchy')
    ax.set_title('(c) PoA vs Convergence Speed')
    ax.legend(fontsize=8)

    # (d) Mean PoA trend with error bars
    ax = axes[1, 1]
    means = [np.mean(all_poa[n]) for n in N_values]
    stds = [np.std(all_poa[n]) for n in N_values]
    ax.errorbar(N_values, means, yerr=stds, color='#E41A1C', lw=2,
                marker='D', ms=8, capsize=5, capthick=2)
    ax.set_xlabel('Number of Users (N)')
    ax.set_ylabel('Mean Price of Anarchy')
    ax.set_title('(d) Average PoA vs Network Size')
    ax.axhline(y=1.0, color='gray', ls='--', lw=0.8)

    fig.suptitle('Price of Anarchy: Efficiency Loss of Nash Equilibrium',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save:
        save_figure(fig, 'fig8_price_of_anarchy')
    return fig, all_poa


# ============================================================================
# Figure 9: Potential Function Evolution
# ============================================================================

def plot_potential_analysis(cfg: 'GameConfig', save: bool = True):
    """
    Analyze the potential function:
      - Evolution during BR iterations
      - Verify potential game property (U_i difference = Φ difference)
      - Compare exact vs approximate potential
    """
    from config import generate_channels
    from algorithms import best_response_dynamics

    cfg_pot = GameConfig(
        N=6, channel_seed=cfg.channel_seed,
        B=cfg.B, alpha=cfg.alpha, P_max=cfg.P_max,
        sigma2=cfg.sigma2,
    )
    H = generate_channels(cfg_pot).H
    ne_res = best_response_dynamics(H, cfg_pot, verbose=False)

    # Check potential game property: verify that for each iteration step,
    # the change in utility for the updating player equals the change in potential
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    iters = np.arange(ne_res.n_iterations + 1)

    # (a) Potential evolution
    ax = axes[0, 0]
    phi = ne_res.phi_history
    phi_star = phi[-1]
    ax.plot(iters, phi - phi_star, 'b-', lw=2)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Φ(p) − Φ(p*)')
    ax.set_title('(a) Potential Function Descent')
    ax.axhline(y=0, color='gray', ls='--', lw=0.8)
    ax.annotate(f'Converged in {ne_res.n_iterations} iters',
                xy=(ne_res.n_iterations * 0.6, (phi[0] - phi_star) * 0.5),
                fontsize=10, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    # (b) Monotonic descent check
    ax = axes[0, 1]
    phi_diff = np.diff(phi)
    ax.plot(iters[1:], phi_diff, 'g.-', lw=1, ms=4)
    ax.axhline(y=0, color='gray', ls='--', lw=0.8)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('ΔΦ = Φ^{(t+1)} − Φ^{(t)}')
    ax.set_title('(b) Potential Change per Iteration')
    # Check monotonicity
    is_monotonic = np.all(phi_diff <= 1e-10)
    ax.annotate(f'Monotonic: {is_monotonic}',
                xy=(ne_res.n_iterations * 0.5, phi_diff.min() * 0.5),
                fontsize=10, bbox=dict(boxstyle='round', facecolor='lightgreen' if is_monotonic else 'lightcoral', alpha=0.8))

    # (c) Power trajectory in potential landscape
    ax = axes[1, 0]
    if ne_res.p_history.shape[1] >= 2:
        # Create a 2D slice for visualization
        p0 = ne_res.p_history[:, 0]
        p1 = ne_res.p_history[:, 1]
        sc = ax.scatter(p0, p1, c=phi, cmap='viridis', s=30,
                        edgecolors='gray', linewidth=0.3)
        ax.plot(p0, p1, 'k-', lw=0.5, alpha=0.3)
        ax.scatter(p0[0], p1[0], c='red', s=100, marker='*', zorder=5, label='Start')
        ax.scatter(p0[-1], p1[-1], c='blue', s=100, marker='o', zorder=5, label='NE')
        ax.set_xlabel('p₁ (W)')
        ax.set_ylabel('p₂ (W)')
        ax.set_title('(c) Descent Path in (p₁, p₂) Space')
        ax.legend(fontsize=8)
        plt.colorbar(sc, ax=ax, label='Φ(p)', shrink=0.8)

    # (d) Utility-Potential deviation check
    ax = axes[1, 1]
    # 精确势博弈恒等式：U_i(p_i', p_{−i}) − U_i(p) = Φ(p_i', p_{−i}) − Φ(p)
    # 数值绘制 ΔU₁ 与 ΔΦ 应重合，验证高 SINR 近似下模型自洽
    p_ne = ne_res.final_p.copy()
    delta_p_vals = np.linspace(-0.1, 0.1, 50) * cfg_pot.P_max
    u_diffs = []
    phi_diffs = []
    for dp in delta_p_vals:
        p_test = p_ne.copy()
        p_test[0] = np.clip(p_ne[0] + dp, cfg_pot.P_min, cfg_pot.P_max)
        u_diffs.append(utility(p_test, H, cfg_pot)[0] - utility(p_ne, H, cfg_pot)[0])
        phi_diffs.append(compute_potential(p_test, H, cfg_pot) - compute_potential(p_ne, H, cfg_pot))

    ax.plot(delta_p_vals, u_diffs, 'b-', lw=2, label='ΔU₁')
    ax.plot(delta_p_vals, phi_diffs, 'r--', lw=2, label='ΔΦ')
    ax.set_xlabel('Δp₁ (W)')
    ax.set_ylabel('Change')
    ax.set_title('(d) Potential Game Property Check')
    ax.legend(fontsize=9)
    ax.axhline(y=0, color='gray', ls=':', lw=0.5)
    ax.axvline(x=0, color='gray', ls=':', lw=0.5)

    fig.suptitle('Potential Game Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save:
        save_figure(fig, 'fig9_potential_analysis')
    return fig


# ============================================================================
# Figure 10: Algorithm Comparison — Jacobi vs Gauss-Seidel
# ============================================================================

def plot_algorithm_comparison(cfg: 'GameConfig', save: bool = True):
    """
    Compare Jacobi (parallel) vs Gauss-Seidel (sequential) BR dynamics:
      - Convergence speed
      - Final utility
      - Sensitivity to damping factor
    """
    from config import generate_channels
    from algorithms import best_response_dynamics, gauss_seidel_best_response

    cfg_comp = GameConfig(
        N=10, channel_seed=cfg.channel_seed,
        max_iterations=300,
    )
    H = generate_channels(cfg_comp).H

    # Compare damping factors
    damping_values = [0.3, 0.5, 0.7, 0.9, 1.0]
    jacobi_results = {}
    gs_results = {}

    print("\n=== Algorithm Comparison ===")
    for eta in damping_values:
        cfg_eta = GameConfig(
            N=cfg_comp.N, channel_seed=cfg.channel_seed,
            damping=eta, max_iterations=300,
        )
        H_e = generate_channels(cfg_eta).H
        print(f"  eta = {eta}: ", end="", flush=True)
        jacobi_results[eta] = best_response_dynamics(H_e, cfg_eta, verbose=False)
        print(f"Jacobi: {jacobi_results[eta].n_iterations} iters, ", end="", flush=True)
        gs_results[eta] = gauss_seidel_best_response(H_e, cfg_eta, verbose=False)
        print(f"GS: {gs_results[eta].n_iterations} iters")

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # (a) Iterations vs damping
    ax = axes[0, 0]
    ax.plot(damping_values, [jacobi_results[e].n_iterations for e in damping_values],
            'o-', color=COLORS['ne'], lw=2, ms=8, label='Jacobi (Parallel)')
    ax.plot(damping_values, [gs_results[e].n_iterations for e in damping_values],
            's--', color=COLORS['so'], lw=2, ms=8, label='Gauss-Seidel (Sequential)')
    ax.set_xlabel('Damping Factor η')
    ax.set_ylabel('Iterations to Converge')
    ax.set_title('(a) Convergence Speed vs Damping')
    ax.legend(fontsize=9)
    ax.set_ylim(0, None)

    # (b) Final sum utility vs damping
    ax = axes[0, 1]
    ax.plot(damping_values, [np.sum(jacobi_results[e].final_u) for e in damping_values],
            'o-', color=COLORS['ne'], lw=2, ms=8, label='Jacobi')
    ax.plot(damping_values, [np.sum(gs_results[e].final_u) for e in damping_values],
            's--', color=COLORS['so'], lw=2, ms=8, label='Gauss-Seidel')
    ax.set_xlabel('Damping Factor η')
    ax.set_ylabel('Sum Utility at Convergence (bps)')
    ax.set_title('(b) Solution Quality vs Damping')
    ax.legend(fontsize=9)

    # (c) Power trajectory comparison (η=0.7)
    ax = axes[1, 0]
    j_res = jacobi_results[0.7]
    g_res = gs_results[0.7]
    j_iters = np.arange(j_res.n_iterations + 1)
    g_iters = np.arange(g_res.n_iterations + 1)
    ax.plot(j_iters, j_res.p_history[:, 0], color=COLORS['ne'], lw=1.5,
            alpha=0.7, label=f'Jacobi (N={cfg_comp.N})')
    ax.plot(g_iters, g_res.p_history[:, 0], color=COLORS['so'], lw=1.5,
            alpha=0.7, label=f'Gauss-Seidel (N={cfg_comp.N})')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('p₁ (W) — Representative User')
    ax.set_title('(c) Power Convergence Trajectory (η=0.7)')
    ax.legend(fontsize=9)

    # (d) Convergence error comparison (η=0.7)
    ax = axes[1, 1]
    j_delta = np.max(np.abs(np.diff(j_res.p_history, axis=0)), axis=1)
    g_delta = np.max(np.abs(np.diff(g_res.p_history, axis=0)), axis=1)
    ax.semilogy(j_iters[1:], j_delta, color=COLORS['ne'], lw=1.5, label='Jacobi')
    ax.semilogy(g_iters[1:], g_delta, color=COLORS['so'], lw=1.5, label='Gauss-Seidel')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('max|Δp|')
    ax.set_title('(d) Convergence Error (η=0.7)')
    ax.legend(fontsize=9)
    ax.axhline(y=cfg_comp.epsilon, color='gray', ls='--', lw=0.8, alpha=0.5)

    fig.suptitle('Algorithm Comparison: Jacobi vs Gauss-Seidel Best Response',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save:
        save_figure(fig, 'fig10_algorithm_comparison')
    return fig


# ============================================================================
# Utility: Generate all figures
# ============================================================================

def generate_all_figures(cfg: 'GameConfig' = None):
    """
    Generate all figures for the report.

    执行顺序：先在同一 H 上跑 NE/SO/基线（Fig 1–4），再独立参数扫描（Fig 5–8），
    最后势函数与 Jacobi/GS 对比（Fig 9–10）。
    """
    if cfg is None:
        from config import GameConfig
        cfg = GameConfig(N=10, channel_seed=42)

    from config import generate_channels
    from algorithms import best_response_dynamics, solve_social_optimum, \
        compute_baselines, gauss_seidel_best_response

    print("=" * 60)
    print("Generating all figures for the report...")
    print("=" * 60)

    # 固定信道实现：Fig 1–4 展示同一网络实例下的均衡与对比
    H = generate_channels(cfg).H

    # Run algorithms — 与 main.run_single_realization 逻辑对齐，供绘图复用
    print("\n[1] Running Best Response Dynamics...")
    ne_result = best_response_dynamics(H, cfg, verbose=True)

    print("\n[2] Solving Social Optimum...")
    so_result = solve_social_optimum(H, cfg)

    print("\n[3] Computing Baselines...")
    baselines = compute_baselines(H, cfg)

    print("\n[4] Running Gauss-Seidel for comparison...")
    gs_result = gauss_seidel_best_response(H, cfg, verbose=True)

    # Generate figures
    print("\n--- Generating Figures ---")

    print("\n  Fig 1: Convergence of BR Dynamics")
    plot_convergence(ne_result, cfg)

    print("\n  Fig 2: Utility Comparison")
    plot_utility_comparison(ne_result, so_result, baselines, cfg)

    print("\n  Fig 3: Power Allocation Patterns")
    plot_power_allocation(ne_result, so_result, baselines, H, cfg)

    print("\n  Fig 4: SINR Distribution")
    plot_sinr_distribution(ne_result, so_result, baselines, H, cfg)

    print("\n  Fig 5: Parameter Sweep — Number of Users")
    parameter_sweep_N(cfg)

    print("\n  Fig 6: Parameter Sweep — Power Price α")
    parameter_sweep_alpha(cfg)

    print("\n  Fig 7: Parameter Sweep — Interference Strength")
    parameter_sweep_interference(cfg)

    print("\n  Fig 8: Price of Anarchy Analysis")
    plot_price_of_anarchy_analysis(cfg)

    print("\n  Fig 9: Potential Function Analysis")
    plot_potential_analysis(cfg)

    print("\n  Fig 10: Algorithm Comparison")
    plot_algorithm_comparison(cfg)

    print(f"\n{'=' * 60}")
    print(f"All figures saved to: {OUTPUT_DIR}")
    print(f"{'=' * 60}")

    return {
        'ne_result': ne_result,
        'so_result': so_result,
        'gs_result': gs_result,
        'baselines': baselines,
        'H': H,
    }


# ============================================================================
# Standalone execution
# ============================================================================

if __name__ == '__main__':
    cfg = GameConfig(N=10, channel_seed=42)
    generate_all_figures(cfg)
