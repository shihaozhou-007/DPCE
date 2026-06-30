"""
=============================================================================
Configuration and Parameters for Potential Game-Based Distributed Power Control
=============================================================================
This module defines all simulation parameters, channel models, and
utility functions for the multi-user interference channel power control game.

Reference:
  - Monderer & Shapley (1996), "Potential Games", Games and Economic Behavior
  - Saraydar, Mandayam & Goodman (2002), "Efficient power control via pricing
    in wireless data networks", IEEE Trans. Commun.
=============================================================================
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Tuple, Optional

# ============================================================================
# Global Simulation Parameters
# ============================================================================
#
# 模块职责（单一数据源）：
#   - GameConfig：全部仿真/算法超参数，保证 main / algorithms / visualization 一致
#   - 物理层模型：SINR、效用 U_i = B·log2(1+γ_i) − α·p_i
#   - 博弈求解基础：最佳响应闭式解（一阶条件 + 功率投影）
#   - 势函数 Φ：高 SINR 下精确势博弈的解析形式，用于收敛性分析
#
# 设计约定：H[i,j] = |h_{ij}|²，行索引为接收机，列索引为发射机。

@dataclass
class GameConfig:
    """Configuration for the power control game.

    所有字段均有物理/算法含义；修改参数时请同步考虑：
      - alpha 与 B 决定“水位” WL = B/(α·ln2)，即无约束最佳响应的功率上界参考
      - cross_gain_mean 与 N 共同决定策略耦合强度，进而影响 PoA 与收敛速度
    """

    # --- Network parameters ---
    N: int = 10                          # Number of transmitter-receiver pairs
    sigma2: float = 1e-12                # Noise power (W), ~ -90 dBm for 1 MHz BW
    # Noise is present but interference dominates in dense deployments
    P_max: float = 1.0                   # Maximum transmit power (W)
    P_min: float = 0.0                   # Minimum transmit power (W)
    B: float = 1e6                       # Bandwidth (Hz), 1 MHz

    # --- Utility parameters ---
    alpha: float = 4e6                   # Power price - water level WL ~ 0.36 W
    # WL = B/(alpha*ln2). For B=1e6, alpha=4e6 => WL ~ 0.361 W
    # Strong power penalty: NE users adapt by reducing power, beating fixed schemes

    # --- Channel parameters ---
    direct_gain_mean: float = 1.0        # Mean of direct channel power gain |h_ii|^2
    cross_gain_mean: float = 0.02         # Mean cross-channel power gain |h_ij|^2 (i!=j)
    # With N=10 and p~0.5, total interference ~ 9*0.02*0.5 = 0.09
    # Moderate strategic coupling: PoA in 1.1-1.5 range
    path_loss_exp: float = 3.0           # Path loss exponent (if distance-based)
    channel_seed: int = 42               # Random seed for channel generation
    use_distance_model: bool = False     # Whether to use distance-based path loss

    # --- Algorithm parameters ---
    max_iterations: int = 200            # Max iterations for best response dynamics
    epsilon: float = 1e-8                # Convergence threshold on power change
    damping: float = 0.7                 # Damping factor for iterative update (0 < η ≤ 1)
    # p_i^{(t+1)} = (1-η) * p_i^{(t)} + η * BR_i(p_{-i}^{(t)})

    # --- Simulation parameters ---
    n_monte_carlo: int = 50              # Number of Monte Carlo channel realizations
    random_seed: int = 12345             # Master random seed

    def __post_init__(self):
        # 固定全局 RNG，使基线策略（如 Random）与 SO 多起点优化可复现
        np.random.seed(self.random_seed)


@dataclass
class ChannelRealization:
    """Holds channel gains for one network realization.

    H[i, j] = |h_{ij}|^2 = channel power gain from transmitter j to receiver i.
    Row i = receiver i, Column j = transmitter j.
    """
    H: np.ndarray  # Shape: (N, N), power gains
    N: int

    @property
    def direct_gains(self) -> np.ndarray:
        """Return direct channel gains (diagonal of H)."""
        return np.diag(self.H)

    @property
    def cross_gains(self) -> np.ndarray:
        """Return cross-channel gain matrix (off-diagonal of H)."""
        return self.H - np.diag(np.diag(self.H))


def generate_channels(cfg: GameConfig) -> ChannelRealization:
    """
    Generate random channel power gains.

    For Rayleigh fading: |h|^2 ~ Exponential(1/mean).
    Direct links have higher mean gain than cross links.

    Parameters
    ----------
    cfg : GameConfig
        Simulation configuration.

    Returns
    -------
    ChannelRealization
        Channel power gain matrix H of shape (N, N).
    """
    # 独立 RandomState：Monte Carlo 中仅改 channel_seed 即可切换信道实现，
    # 而不影响 algorithms 模块内基于 random_seed 的优化/init
    rng = np.random.RandomState(cfg.channel_seed)

    if cfg.use_distance_model:
        # Place Tx-Rx pairs randomly and use distance-based path loss
        area_size = 100.0  # meters
        tx_pos = rng.uniform(0, area_size, (cfg.N, 2))
        # Rx is near its paired Tx (within ~10m), then add path loss
        rx_pos = tx_pos + rng.uniform(-5, 5, (cfg.N, 2))
        H = np.zeros((cfg.N, cfg.N))
        for i in range(cfg.N):
            for j in range(cfg.N):
                dist = np.sqrt(np.sum((rx_pos[i] - tx_pos[j]) ** 2)) + 1.0
                # Path loss + small-scale Rayleigh fading
                path_loss = dist ** (-cfg.path_loss_exp)
                fading = rng.exponential(1.0)  # Rayleigh
                H[i, j] = path_loss * fading
    else:
        # Pure random channel gains
        H = np.zeros((cfg.N, cfg.N))
        for i in range(cfg.N):
            for j in range(cfg.N):
                if i == j:
                    H[i, j] = rng.exponential(cfg.direct_gain_mean)
                else:
                    H[i, j] = rng.exponential(cfg.cross_gain_mean)

    return ChannelRealization(H=H, N=cfg.N)


def compute_sinr(p: np.ndarray, H: np.ndarray, sigma2: float) -> np.ndarray:
    """
    Compute SINR for all receivers.

    SINR_i = H[i,i] * p[i] / (sigma2 + sum_{j≠i} H[i,j] * p[j])

    Parameters
    ----------
    p : np.ndarray, shape (N,)
        Transmit power vector.
    H : np.ndarray, shape (N, N)
        Channel power gain matrix.
    sigma2 : float
        Noise power.

    Returns
    -------
    np.ndarray, shape (N,)
        SINR values (linear, not dB).
    """
    N = len(p)
    sinr = np.zeros(N)
    for i in range(N):
        # I_i = σ² + Σ_{j≠i} h_{ij} p_j；分母下界防止除零
        interference = sigma2 + np.sum(H[i, :] * p) - H[i, i] * p[i]
        sinr[i] = H[i, i] * p[i] / max(interference, 1e-30)
    return sinr


def utility(p: np.ndarray, H: np.ndarray, cfg: GameConfig) -> np.ndarray:
    """
    Compute individual utility for each player.

    U_i(p) = B * log2(1 + SINR_i(p)) - alpha * p_i

    Parameters
    ----------
    p : np.ndarray, shape (N,)
        Power vector.
    H : np.ndarray, shape (N, N)
        Channel power gain matrix.
    cfg : GameConfig
        Configuration.

    Returns
    -------
    np.ndarray, shape (N,)
        Utility values for each player.
    """
    sinr = compute_sinr(p, H, cfg.sigma2)
    # Rate: B * log2(1 + SINR) in bps
    rate = cfg.B * np.log2(1 + sinr)
    # Utility = rate - cost
    return rate - cfg.alpha * p


def sum_utility(p: np.ndarray, H: np.ndarray, cfg: GameConfig) -> float:
    """Compute sum utility (social welfare)."""
    return float(np.sum(utility(p, H, cfg)))


def sum_rate(p: np.ndarray, H: np.ndarray, cfg: GameConfig) -> float:
    """Compute sum rate in bps."""
    sinr = compute_sinr(p, H, cfg.sigma2)
    return float(np.sum(cfg.B * np.log2(1 + sinr)))


def best_response_i(i: int, p_others: np.ndarray, H: np.ndarray,
                    cfg: GameConfig) -> float:
    """
    Compute best response of player i given others' powers.

    Derivation:
        U_i(p) = B * log2(1 + SINR_i) - alpha * p_i
        SINR_i = H[i,i] * p_i / (sigma2 + Σ_{j≠i} H[i,j] * p_j) = H_ii * p_i / I_i

        ∂U_i/∂p_i = (B / ln 2) * H_ii / (I_i + H_ii * p_i) - alpha = 0
        => p_i* = B / (alpha * ln 2) - I_i / H_ii

    Parameters
    ----------
    i : int
        Player index.
    p_others : np.ndarray, shape (N-1,)
        Powers of all other players.
    H : np.ndarray, shape (N, N)
        Channel matrix.
    cfg : GameConfig
        Configuration.

    Returns
    -------
    float
        Best-response power for player i.
    """
    N = H.shape[0]
    # Compute interference at receiver i
    interference = cfg.sigma2
    idx = 0
    for j in range(N):
        if j == i:
            continue
        interference += H[i, j] * p_others[idx]
        idx += 1

    h_ii = H[i, i]
    # 由 ∂U_i/∂p_i = (B/ln2)·h_ii/(I_i + h_ii p_i) − α = 0 得闭式解：
    #   p_i* = WL − I_i/h_ii，其中 WL = B/(α·ln2) 为“水位”
    water_level = cfg.B / (cfg.alpha * np.log(2))
    p_opt = water_level - interference / h_ii

    # 无约束解可能为负或超 P_max，投影到可行集 [P_min, P_max]
    return float(np.clip(p_opt, cfg.P_min, cfg.P_max))


def best_response_vector(p: np.ndarray, H: np.ndarray,
                         cfg: GameConfig) -> np.ndarray:
    """
    Compute the full best-response vector for all players.

    p_i^BR = [B/(alpha*ln 2) - (sigma² + Σ_{j≠i} H_ij * p_j) / H_ii]_{P_min}^{P_max}

    Parameters
    ----------
    p : np.ndarray, shape (N,)
        Current power vector.
    H : np.ndarray, shape (N, N)
        Channel matrix.
    cfg : GameConfig
        Configuration.

    Returns
    -------
    np.ndarray, shape (N,)
        Best-response power vector.
    """
    N = len(p)
    p_br = np.zeros(N)
    water_level = cfg.B / (cfg.alpha * np.log(2))

    for i in range(N):
        interference = cfg.sigma2
        for j in range(N):
            if j != i:
                interference += H[i, j] * p[j]
        p_opt = water_level - interference / H[i, i]
        p_br[i] = np.clip(p_opt, cfg.P_min, cfg.P_max)

    return p_br


def compute_potential(p: np.ndarray, H: np.ndarray, cfg: GameConfig,
                      high_sinr: bool = True) -> float:
    """
    Compute the potential function value.

    For the exact potential game (high-SINR regime):
        Φ(p) = Σ_i [B * ln(p_i) / ln(2) - alpha * p_i] - Σ_i [B * ln(I_i(p_{-i})) / ln(2)]

    where I_i = sigma² + Σ_{j≠i} H_ij * p_j

    In the high-SINR regime, this IS an exact potential game, meaning:
        Φ(p_i, p_{-i}) - Φ(q_i, p_{-i}) = U_i(p_i, p_{-i}) - U_i(q_i, p_{-i})

    Parameters
    ----------
    p : np.ndarray
        Power vector.
    H : np.ndarray
        Channel matrix.
    cfg : GameConfig
        Configuration.
    high_sinr : bool
        If True, compute the exact potential (high-SINR approximation).

    Returns
    -------
    float
        Potential function value.
    """
    N = len(p)
    if high_sinr:
        # 高 SINR 近似下 log2(1+γ) ≈ log2(γ)，博弈为精确势博弈，势函数：
        #   Φ(p) = Σ_i [ (B/ln2)·ln p_i − α·p_i ] − Σ_i [ (B/ln2)·ln I_i(p_{−i}) ]
        # NE 即 Φ 的局部极大点；BR 动态在适当阻尼下沿 Φ 单调上升。
        phi = 0.0
        for i in range(N):
            phi += (cfg.B / np.log(2)) * np.log(max(p[i], 1e-30)) - cfg.alpha * p[i]

            # I_i：接收机 i 处除自身信号外的干扰加噪声
            I_i = cfg.sigma2
            for j in range(N):
                if j != i:
                    I_i += H[i, j] * p[j]
            phi -= (cfg.B / np.log(2)) * np.log(max(I_i, 1e-30))
    else:
        # General case: Φ is NOT an exact potential, but we can still compute
        # the "pseudo-potential" as sum of utilities
        phi = sum_utility(p, H, cfg)

    return float(phi)
