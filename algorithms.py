"""
=============================================================================
Distributed Algorithms for Power Control Game
=============================================================================
Implements Best Response dynamics and centralized optimization baselines.

模块职责：
  1. best_response_dynamics   — 并行（Jacobi）阻尼 BR，分布式收敛至 NE
  2. gauss_seidel_best_response — 顺序 BR，通常迭代更少
  3. solve_social_optimum     — 集中式 max ΣU_i（非凸，多起点 L-BFGS-B）
  4. compute_baselines        — 固定/启发式功率分配基线
  5. compute_price_of_anarchy — PoA = U_SO / U_NE 及 Jain 公平指数

收敛判据：max_i |p_i^{(t+1)} − p_i^{(t)}| < ε（见 GameConfig.epsilon）
=============================================================================
"""

import numpy as np
from scipy.optimize import minimize, Bounds, differential_evolution
from typing import Tuple, Dict, Optional, Callable
from dataclasses import dataclass
import time

from config import (
    GameConfig, ChannelRealization, generate_channels,
    utility, sum_utility, sum_rate, compute_sinr,
    best_response_vector, compute_potential
)


@dataclass
class ConvergenceResult:
    """Stores the result of an iterative algorithm.

    轨迹字段（p/u/phi/sinr_history）供 visualization.plot_convergence 等使用；
    track_history=False 时部分字段为 None，适用于大规模 N 的 Monte Carlo。
    """
    p_history: np.ndarray          # Shape (T, N) — power trajectory
    u_history: np.ndarray          # Shape (T, N) — utility trajectory
    phi_history: np.ndarray        # Shape (T,) — potential trajectory
    sinr_history: np.ndarray       # Shape (T, N) — SINR trajectory
    n_iterations: int              # Number of iterations until convergence
    converged: bool                # Whether algorithm converged
    final_p: np.ndarray            # Final power vector
    final_u: np.ndarray            # Final utility vector
    convergence_time: float        # Wall-clock time


def best_response_dynamics(
    H: np.ndarray,
    cfg: GameConfig,
    p_init: Optional[np.ndarray] = None,
    verbose: bool = False,
    track_history: bool = True,
    callback: Optional[Callable] = None,
) -> ConvergenceResult:
    """
    Distributed Best Response Dynamics (Algorithm 1).

    Each player i independently updates its power according to:
        p_i^{(t+1)} = (1-η) * p_i^{(t)} + η * BR_i(p_{-i}^{(t)})
    where BR_i is the best-response function and η ∈ (0, 1] is the damping factor.

    The update only requires player i to measure:
      1. Its own SINR (or equivalently, the interference-plus-noise at its receiver)
      2. Its direct channel gain H[i,i]
    No explicit knowledge of other players' powers or cross-channel gains is needed.

    Convergence:
      - In the high-SINR regime, the game is an exact potential game, and
        BR dynamics with sufficient damping converge monotonically.
      - In the general SINR regime, convergence holds when the interference
        mapping is a contraction (cross-gains not too large).

    Parameters
    ----------
    H : np.ndarray
        Channel power gain matrix.
    cfg : GameConfig
        Configuration.
    p_init : np.ndarray or None
        Initial power vector. Default: P_max / 2 for all players.
    verbose : bool
        Print convergence progress.
    track_history : bool
        Record full trajectory (set False for large N to save memory).
    callback : callable or None
        Called after each iteration with (iteration, p_current).

    Returns
    -------
    ConvergenceResult
    """
    N = H.shape[0]
    if p_init is None:
        # 中等功率初始化：避免从边界出发导致初期振荡过大
        p_init = np.full(N, cfg.P_max / 2.0)

    p_current = p_init.copy().astype(float)
    eta = cfg.damping  # η∈(0,1]：η=1 为纯 BR；η<1 增强高 SINR 势博弈下的单调收敛

    # Pre-allocate history arrays
    max_hist = cfg.max_iterations + 1
    if track_history:
        p_hist = np.zeros((max_hist, N))
        u_hist = np.zeros((max_hist, N))
        phi_hist = np.zeros(max_hist)
        sinr_hist = np.zeros((max_hist, N))
    else:
        p_hist = u_hist = sinr_hist = None
        phi_hist = None

    t_start = time.perf_counter()
    delta = float('inf')

    for iteration in range(cfg.max_iterations + 1):
        # 先记录当前态再更新：保证 history[0] 对应 p_init
        if track_history:
            p_hist[iteration] = p_current
            u_hist[iteration] = utility(p_current, H, cfg)
            sinr_hist[iteration] = compute_sinr(p_current, H, cfg.sigma2)
            phi_hist[iteration] = compute_potential(p_current, H, cfg)

        if callback is not None:
            callback(iteration, p_current)

        if iteration == cfg.max_iterations:
            break

        # 并行 BR：所有玩家同时基于 p^{(t)} 计算 BR，再阻尼混合
        p_br = best_response_vector(p_current, H, cfg)

        # p^{(t+1)} = (1−η)p^{(t)} + η·BR(p^{(t)})；η<1 时抑制同步更新振荡
        p_next = (1 - eta) * p_current + eta * p_br

        # 无穷范数收敛：分布式实现中各链路可本地计算 |p_i^{(t+1)}−p_i^{(t)}|
        delta = np.max(np.abs(p_next - p_current))
        if delta < cfg.epsilon:
            if track_history:
                # 收敛步额外写入 p_next，使 history 长度 = n_iterations + 1
                p_hist[iteration + 1] = p_next
                u_hist[iteration + 1] = utility(p_next, H, cfg)
                sinr_hist[iteration + 1] = compute_sinr(p_next, H, cfg.sigma2)
                phi_hist[iteration + 1] = compute_potential(p_next, H, cfg)
            p_current = p_next
            break

        p_current = p_next

        if verbose and iteration % 20 == 0:
            sum_u = sum_utility(p_current, H, cfg)
            print(f"  Iter {iteration:4d}: max|Δp| = {delta:.2e}, ΣU = {sum_u:.4e}")

    t_end = time.perf_counter()
    n_iter = min(iteration + 1, cfg.max_iterations)
    converged = delta < cfg.epsilon

    # Trim history to actual length
    if track_history:
        p_hist = p_hist[:n_iter + 1]
        u_hist = u_hist[:n_iter + 1]
        sinr_hist = sinr_hist[:n_iter + 1]
        phi_hist = phi_hist[:n_iter + 1]

    if verbose:
        status = "CONVERGED" if converged else "MAX ITER"
        print(f"  [{status}] {n_iter} iterations, "
              f"final max|Δp| = {delta:.2e}, "
              f"ΣU = {sum_utility(p_current, H, cfg):.4e}")

    return ConvergenceResult(
        p_history=p_hist,
        u_history=u_hist,
        phi_history=phi_hist,
        sinr_history=sinr_hist,
        n_iterations=n_iter,
        converged=converged,
        final_p=p_current.copy(),
        final_u=utility(p_current, H, cfg),
        convergence_time=t_end - t_start,
    )


def gauss_seidel_best_response(
    H: np.ndarray,
    cfg: GameConfig,
    p_init: Optional[np.ndarray] = None,
    verbose: bool = False,
) -> ConvergenceResult:
    """
    Gauss-Seidel Best Response Dynamics.

    Players update sequentially (not in parallel). Each player i responds
    to the MOST RECENT powers of all other players. This typically
    converges faster than Jacobi-style (parallel) BR dynamics.

    Algorithm 2 — Sequential Best Response:
      For t = 0, 1, 2, ...:
        For i = 1, 2, ..., N:
          p_i^{(t+1)} = BR_i(p_1^{(t+1)}, ..., p_{i-1}^{(t+1)}, p_{i+1}^{(t)}, ..., p_N^{(t)})

    Parameters
    ----------
    H : np.ndarray
        Channel power gain matrix.
    cfg : GameConfig
        Configuration.
    p_init : np.ndarray or None
        Initial power vector.
    verbose : bool
        Print progress.

    Returns
    -------
    ConvergenceResult
    """
    N = H.shape[0]
    if p_init is None:
        p_init = np.full(N, cfg.P_max / 2.0)

    p_current = p_init.copy().astype(float)

    p_hist = [p_current.copy()]
    u_hist = [utility(p_current, H, cfg)]

    t_start = time.perf_counter()

    for iteration in range(cfg.max_iterations):
        p_old = p_current.copy()

        # Gauss-Seidel：按 i=1..N 顺序更新，玩家 i 立即看到 j<i 的新功率
        for i in range(N):
            # 干扰项混合“本轮已更新”与“上轮未更新”的功率 — 与 Jacobi 的关键区别
            interference = cfg.sigma2
            for j in range(N):
                if j != i:
                    interference += H[i, j] * p_current[j]

            water_level = cfg.B / (cfg.alpha * np.log(2))
            p_opt = water_level - interference / H[i, i]
            p_current[i] = float(np.clip(p_opt, cfg.P_min, cfg.P_max))

        p_hist.append(p_current.copy())
        u_hist.append(utility(p_current, H, cfg))

        delta = np.max(np.abs(p_current - p_old))
        if delta < cfg.epsilon:
            break

        if verbose and iteration % 20 == 0:
            print(f"  GS Iter {iteration}: max|Δp| = {delta:.2e}")

    t_end = time.perf_counter()
    converged = delta < cfg.epsilon
    n_iter = len(p_hist) - 1

    if verbose:
        status = "CONVERGED" if converged else "MAX ITER"
        print(f"  [GS-{status}] {n_iter} outer iterations, ΣU = {sum_utility(p_current, H, cfg):.4e}")

    p_hist_arr = np.array(p_hist)
    u_hist_arr = np.array(u_hist)
    sinr_hist_arr = np.array([compute_sinr(pp, H, cfg.sigma2) for pp in p_hist])
    phi_hist_arr = np.array([compute_potential(pp, H, cfg) for pp in p_hist])

    return ConvergenceResult(
        p_history=p_hist_arr,
        u_history=u_hist_arr,
        phi_history=phi_hist_arr,
        sinr_history=sinr_hist_arr,
        n_iterations=n_iter,
        converged=converged,
        final_p=p_current.copy(),
        final_u=utility(p_current, H, cfg),
        convergence_time=t_end - t_start,
    )


def solve_social_optimum(
    H: np.ndarray,
    cfg: GameConfig,
    method: str = 'L-BFGS-B',
    n_restarts: int = 5,
) -> Dict:
    """
    Solve for the centralized social optimum (maximize sum utility).

    This is a NON-CONVEX optimization problem due to the interference coupling
    in the log(1+SINR) terms. We use multi-start local optimization to find
    a high-quality solution.

    Problem:
      max  Σ_i [B * log2(1 + SINR_i(p)) - alpha * p_i]
      s.t. 0 ≤ p_i ≤ P_max, ∀i

    Parameters
    ----------
    H : np.ndarray
        Channel matrix.
    cfg : GameConfig
        Configuration.
    method : str
        Optimization method for scipy.optimize.minimize.
    n_restarts : int
        Number of random restarts.

    Returns
    -------
    Dict with keys: p_opt, u_opt, sum_u_opt, sum_rate_opt, success
    """
    N = H.shape[0]
    # 下限 p_min_active：防止 SO 将用户功率压至 0（等价于 TDMA 关断），
    # 与 NE 的“全员参与”假设对齐，使 PoA 比较公平
    p_min_active = max(cfg.P_min, cfg.P_max * 0.1)
    bounds = Bounds([p_min_active] * N, [cfg.P_max] * N)

    def objective(p):
        return -sum_utility(p, H, cfg)  # scipy.minimize 求最小值，故取负

    best_obj = np.inf
    best_p = None

    rng = np.random.RandomState(cfg.random_seed)

    for restart in range(n_restarts):
        # 多起点策略：均匀 → NE 热启动 → 随机，应对 log-SINR 非凸性
        if restart == 0:
            # First try: uniform moderate power
            p0 = np.full(N, cfg.P_max * 0.3)
        elif restart == 1:
            # Second try: NE as warm start
            br_result = best_response_dynamics(H, cfg, verbose=False)
            p0 = np.clip(br_result.final_p, p_min_active, cfg.P_max)
        else:
            p0 = rng.uniform(p_min_active, cfg.P_max, N)

        result = minimize(
            objective, p0, method=method, bounds=bounds,
            options={'maxiter': 5000, 'ftol': 1e-12, 'gtol': 1e-8},
        )

        if result.fun < best_obj:
            best_obj = result.fun
            best_p = result.x

    p_opt = np.clip(best_p, cfg.P_min, cfg.P_max)
    sum_u_opt = sum_utility(p_opt, H, cfg)

    return {
        'p_opt': p_opt,
        'u_opt': utility(p_opt, H, cfg),
        'sum_u_opt': sum_u_opt,
        'sum_rate_opt': sum_rate(p_opt, H, cfg),
        'success': True,
        'objective': -best_obj,
    }


def compute_baselines(
    H: np.ndarray,
    cfg: GameConfig,
) -> Dict[str, Dict]:
    """
    Compute baseline power allocation strategies.

    Baselines:
      1. Uniform — all users transmit at P_max/2
      2. Max Power — all users transmit at P_max
      3. Min Power — all users transmit at P_min (≈ 0)
      4. Proportional Fair — power proportional to direct channel gain
      5. Random — random uniform power assignment

    Parameters
    ----------
    H : np.ndarray
        Channel matrix.
    cfg : GameConfig

    Returns
    -------
    Dict mapping baseline name to results dict.
    """
    N = H.shape[0]
    rng = np.random.RandomState(cfg.random_seed)
    baselines = {}

    # 1. Uniform power
    p_uniform = np.full(N, cfg.P_max / 2.0)
    baselines['Uniform'] = {
        'p': p_uniform,
        'u': utility(p_uniform, H, cfg),
        'sum_u': sum_utility(p_uniform, H, cfg),
        'sum_rate': sum_rate(p_uniform, H, cfg),
    }

    # 2. Max power
    p_max = np.full(N, cfg.P_max)
    baselines['MaxPower'] = {
        'p': p_max,
        'u': utility(p_max, H, cfg),
        'sum_u': sum_utility(p_max, H, cfg),
        'sum_rate': sum_rate(p_max, H, cfg),
    }

    # 3. Min power
    p_min_power = np.full(N, max(cfg.P_min, 1e-6))
    baselines['MinPower'] = {
        'p': p_min_power,
        'u': utility(p_min_power, H, cfg),
        'sum_u': sum_utility(p_min_power, H, cfg),
        'sum_rate': sum_rate(p_min_power, H, cfg),
    }

    # 4. Proportional fair (power ∝ direct channel gain)
    gains = np.diag(H)
    p_pf = cfg.P_max * gains / (np.max(gains) + 1e-10)
    baselines['PropFair'] = {
        'p': p_pf,
        'u': utility(p_pf, H, cfg),
        'sum_u': sum_utility(p_pf, H, cfg),
        'sum_rate': sum_rate(p_pf, H, cfg),
    }

    # 5. Random power
    p_rand = rng.uniform(cfg.P_min, cfg.P_max, N)
    baselines['Random'] = {
        'p': p_rand,
        'u': utility(p_rand, H, cfg),
        'sum_u': sum_utility(p_rand, H, cfg),
        'sum_rate': sum_rate(p_rand, H, cfg),
    }

    return baselines


def compute_price_of_anarchy(
    H: np.ndarray,
    cfg: GameConfig,
) -> Dict[str, float]:
    """
    Compute Price of Anarchy (PoA) and related efficiency metrics.

    PoA = U_SO / U_NE ≥ 1：越大表示 NE 相对集中式最优的效率损失越大。
    Jain 指数衡量 NE 下个体效用分配的公平性（1 为完全公平）。
    """
    # Compute NE via BR dynamics
    ne_result = best_response_dynamics(H, cfg, verbose=False)
    sum_u_ne = sum_utility(ne_result.final_p, H, cfg)

    # Compute Social Optimum
    so_result = solve_social_optimum(H, cfg)
    sum_u_so = so_result['sum_u_opt']

    poa = sum_u_so / max(sum_u_ne, 1e-10)

    # Jain's fairness index at NE
    u_ne = ne_result.final_u
    n = len(u_ne)
    jain_index = (np.sum(u_ne) ** 2) / (n * np.sum(u_ne ** 2) + 1e-10)

    return {
        'sum_utility_ne': sum_u_ne,
        'sum_utility_so': sum_u_so,
        'price_of_anarchy': poa,
        'jain_fairness_ne': jain_index,
        'ne_iterations': ne_result.n_iterations,
        'ne_converged': ne_result.converged,
    }
