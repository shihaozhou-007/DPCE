"""
=============================================================================
Main Simulation Runner
=============================================================================
仿真流水线（与 report.md 五章结构对应）：

  Step 1  run_single_realization  — 单次信道：建模 → NE → 验证 → SO → 基线 → GS 对比
  Step 2  run_monte_carlo         — 多信道统计：PoA、迭代次数、效用/速率分布
  Step 3  generate_all_figures    — 输出 Fig 1–10 至 figures/

Usage:
    python main.py              # 完整仿真 + 出图
    python main.py --quick      # 快速验证（N=6, MC=10）
    python main.py --no-plot    # 仅数值仿真
=============================================================================
"""

import numpy as np
import sys
import time
from datetime import datetime

from config import GameConfig, generate_channels, utility, sum_utility, sum_rate
from algorithms import (
    best_response_dynamics,
    gauss_seidel_best_response,
    solve_social_optimum,
    compute_baselines,
    compute_price_of_anarchy,
)
from visualization import generate_all_figures


def print_header(title: str):
    """Print a formatted section header."""
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")


def run_single_realization(cfg: GameConfig, verbose: bool = True):
    """
    Run a complete analysis for a single channel realization.

    Demonstrates all five components of the game-theoretic analysis:
      (1) Problem Modeling
      (2) Solution Concepts
      (3) Algorithm Design
      (4) Simulation Verification
      (5) Discussion
    """
    print_header("Single Realization Analysis")

    # Generate channel
    H = generate_channels(cfg).H
    if verbose:
        print(f"\nChannel Matrix ({cfg.N}x{cfg.N}):")
        print(f"  Direct gains (diagonal):  {np.array2string(np.diag(H), precision=4)}")
        print(f"  Cross-gain statistics:    mean={np.mean(H - np.diag(np.diag(H))):.4f}, "
              f"max={np.max(H - np.diag(np.diag(H))):.4f}")

    # --- (1) Problem Modeling ---
    print_header("(1) Game Model")
    print(f"  Players:        N = {cfg.N} transmitter-receiver pairs")
    print(f"  Strategy space: p_i in [{cfg.P_min}, {cfg.P_max}] W")
    print(f"  Utility:        U_i = B*log2(1+SINR_i) - alpha*p_i")
    print(f"  Bandwidth:      B = {cfg.B:.0e} Hz")
    print(f"  Power price:    alpha = {cfg.alpha:.1e}")
    print(f"  Noise power:    sigma^2 = {cfg.sigma2:.1e} W")

    # --- (2) Solution Concept: Nash Equilibrium ---
    print_header("(2) Nash Equilibrium Computation")
    print("  Running Best Response Dynamics (damped Jacobi)...")
    t0 = time.perf_counter()
    ne_result = best_response_dynamics(H, cfg, verbose=True)
    print(f"  Wall-clock time: {time.perf_counter() - t0:.4f} s")

    # --- (3) Algorithm: Best Response Dynamics ---
    print_header("(3) Algorithm Verification")
    # 事后 NE 检验：对每个玩家 i 在 [p_i−0.5P_max, p_i+0.5P_max] 上离散搜索，
    # 确认不存在可提升 U_i 的单边偏离（近似验证，非解析证明）
    p_ne = ne_result.final_p
    u_ne = ne_result.final_u
    max_gain = 0.0
    for i in range(cfg.N):
        # Check if any deviation improves utility
        u_current = utility(p_ne, H, cfg)[i]
        # Sample deviations
        for dp in np.linspace(-0.5, 0.5, 201) * cfg.P_max:
            p_test = p_ne.copy()
            p_test[i] = np.clip(p_ne[i] + dp, cfg.P_min, cfg.P_max)
            u_test = utility(p_test, H, cfg)[i]
            gain = u_test - u_current
            max_gain = max(max_gain, gain)

    print(f"  NE verification: max unilateral gain = {max_gain:.2e}")
    # 相对阈值：避免效用量级较大时绝对 1e-6 过严/过松
    rel_thresh = max(1e-6, 1e-8 * np.mean(np.abs(u_ne)))
    print(f"  NE is {'STABLE' if max_gain < rel_thresh else 'NOT STABLE'} "
          f"(threshold = {rel_thresh:.2e})")
    print(f"  Sum utility at NE:   {sum_utility(p_ne, H, cfg):.4e} bps")
    print(f"  Sum rate at NE:      {sum_rate(p_ne, H, cfg):.4e} bps")

    # --- (4) Social Optimum ---
    print_header("(4) Social Optimum (Centralized Benchmark)")
    so_result = solve_social_optimum(H, cfg)
    print(f"  Sum utility at SO:   {so_result['sum_u_opt']:.4e} bps")
    print(f"  Sum rate at SO:      {so_result['sum_rate_opt']:.4e} bps")
    print(f"  PoA = SO/NE =         {so_result['sum_u_opt'] / sum_utility(p_ne, H, cfg):.4f}")

    # Baselines
    baselines = compute_baselines(H, cfg)
    print(f"\n  Baseline Comparison:")
    print(f"  {'Scheme':<15} {'Sum Utility':<18} {'Sum Rate':<18}")
    print(f"  {'-'*50}")
    for name in ['NE', 'SO', 'Uniform', 'MaxPower', 'PropFair']:
        if name == 'NE':
            su = sum_utility(p_ne, H, cfg)
            sr = sum_rate(p_ne, H, cfg)
        elif name == 'SO':
            su = so_result['sum_u_opt']
            sr = so_result['sum_rate_opt']
        else:
            su = baselines[name]['sum_u']
            sr = baselines[name]['sum_rate']
        print(f"  {name:<15} {su:<18.4e} {sr:<18.4e}")

    # --- (5) Gauss-Seidel Comparison ---
    print_header("(5) Algorithm Comparison")
    gs_result = gauss_seidel_best_response(H, cfg, verbose=True)
    print(f"  Jacobi iterations:     {ne_result.n_iterations}")
    print(f"  Gauss-Seidel iters:    {gs_result.n_iterations}")
    print(f"  Jacobi final sum-U:    {sum_utility(ne_result.final_p, H, cfg):.4e}")
    print(f"  Gauss-Seidel final sum-U: {sum_utility(gs_result.final_p, H, cfg):.4e}")

    return {
        'ne_result': ne_result,
        'so_result': so_result,
        'gs_result': gs_result,
        'baselines': baselines,
        'H': H,
        'cfg': cfg,
    }


def run_monte_carlo(cfg: GameConfig, n_trials: int = 30):
    """
    Monte Carlo simulation over multiple channel realizations.
    """
    print_header(f"Monte Carlo Simulation ({n_trials} trials)")

    results = {
        'poa': [], 'n_iter_jacobi': [], 'n_iter_gs': [],
        'sum_u_ne': [], 'sum_u_so': [],
        'sum_rate_ne': [], 'sum_rate_so': [],
    }

    for trial in range(n_trials):
        # 每个 trial 独立信道：channel_seed 步进 100 保证实现间不重叠
        cfg_trial = GameConfig(
            N=cfg.N,
            channel_seed=cfg.channel_seed + trial * 100,
            random_seed=cfg.random_seed + trial,
            B=cfg.B, alpha=cfg.alpha, P_max=cfg.P_max,
            sigma2=cfg.sigma2, max_iterations=cfg.max_iterations,
        )
        H = generate_channels(cfg_trial).H

        ne_res = best_response_dynamics(H, cfg_trial, verbose=False)
        so_res = solve_social_optimum(H, cfg_trial)
        gs_res = gauss_seidel_best_response(H, cfg_trial, verbose=False)

        if ne_res.converged:
            # 仅统计收敛 trial，避免未收敛样本污染 PoA 均值
            sum_u_ne = np.sum(ne_res.final_u)
            sum_u_so = so_res['sum_u_opt']
            results['poa'].append(sum_u_so / sum_u_ne)
            results['n_iter_jacobi'].append(ne_res.n_iterations)
            results['n_iter_gs'].append(gs_res.n_iterations)
            results['sum_u_ne'].append(sum_u_ne)
            results['sum_u_so'].append(sum_u_so)
            results['sum_rate_ne'].append(sum_rate(ne_res.final_p, H, cfg_trial))
            results['sum_rate_so'].append(so_res['sum_rate_opt'])

        if (trial + 1) % 10 == 0:
            n_done = len(results['poa'])
            print(f"  {trial+1}/{n_trials} trials done, "
                  f"PoA = {np.mean(results['poa']):.4f} +/- {np.std(results['poa']):.4f}")

    print(f"\n  Monte Carlo Results Summary:")
    print(f"  {'Metric':<25} {'Mean':<15} {'Std':<15}")
    print(f"  {'-'*55}")
    for key in ['poa', 'n_iter_jacobi', 'n_iter_gs', 'sum_u_ne', 'sum_u_so']:
        vals = results[key]
        print(f"  {key:<25} {np.mean(vals):<15.4e} {np.std(vals):<15.4e}")

    return results


def main():
    """Main entry point：解析 CLI 并按 quick/full 模式驱动三步流水线。"""
    quick_mode = '--quick' in sys.argv
    no_plot = '--no-plot' in sys.argv

    print("=" * 70)
    print("  Potential Game-Based Distributed Power Control")
    print("  for Multi-User Interference Channels")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    # Configuration — quick 模式用于 CI/环境 smoke test，非论文最终数值
    if quick_mode:
        cfg = GameConfig(
            N=6,
            channel_seed=42,
            max_iterations=100,
            n_monte_carlo=10,
        )
        n_mc = 10
        print("\n  [QUICK MODE] Reduced parameters for fast execution")
    else:
        cfg = GameConfig(
            N=10,
            channel_seed=42,
            max_iterations=200,
            n_monte_carlo=50,
        )
        n_mc = 50

    # Step 1: Single realization analysis
    single_results = run_single_realization(cfg)

    # Step 2: Monte Carlo analysis
    mc_results = run_monte_carlo(cfg, n_trials=n_mc)

    # Step 3: 出图失败不中断主流程（Monte Carlo 结果已在控制台输出）
    if not no_plot:
        print_header("Generating Publication Figures")
        try:
            fig_results = generate_all_figures(cfg)
        except Exception as e:
            print(f"  [WARN] Figure generation error (non-fatal): {e}")
            import traceback
            traceback.print_exc()

    # Final summary
    print_header("Simulation Complete")
    print(f"  Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Output directory: E:/athingforcon/")
    print(f"  Figures directory: E:/athingforcon/figures/")
    print(f"\n  Key Findings:")
    poa_mean = np.mean(mc_results['poa'])
    print(f"  * Average Price of Anarchy: {poa_mean:.4f}")
    print(f"  * Average Jacobi iterations: {np.mean(mc_results['n_iter_jacobi']):.1f}")
    print(f"  * Average GS iterations: {np.mean(mc_results['n_iter_gs']):.1f}")
    print(f"  * NE is {100*(1-1/poa_mean):.1f}% less efficient than centralized optimum")

    return 0


if __name__ == '__main__':
    sys.exit(main())
