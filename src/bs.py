"""Black-Scholes helpers in forward form: option prices, implied volatility, cash-at-expiry one-touch."""

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def black_forward_price(F: float, K: float, sigma: float, tau: float, call: bool = True) -> float:
    """Undiscounted Black price of a call/put on forward F (multiply by D for the discounted price)."""
    if sigma <= 0 or tau <= 0:
        return max(F - K, 0.0) if call else max(K - F, 0.0)
    s = sigma * np.sqrt(tau)
    d1 = (np.log(F / K) + 0.5 * s * s) / s
    d2 = d1 - s
    if call:
        return F * norm.cdf(d1) - K * norm.cdf(d2)
    return K * norm.cdf(-d2) - F * norm.cdf(-d1)


def implied_vol(price: float, F: float, K: float, tau: float, call: bool = True) -> float:
    """Implied volatility from an undiscounted option price; NaN when the price is outside no-arbitrage bounds."""
    intrinsic = max(F - K, 0.0) if call else max(K - F, 0.0)
    upper = F if call else K
    if not (intrinsic < price < upper) or tau <= 0:
        return float("nan")
    f = lambda s: black_forward_price(F, K, s, tau, call) - price
    try:
        return brentq(f, 1e-4, 5.0, xtol=1e-8)
    except ValueError:
        return float("nan")


def one_touch_cash_at_expiry(S0: float, B: float, sigma: float, tau: float, c: float, D: float = 1.0) -> float:
    """Price per unit of cash paid at expiry T if S touches B before T (Rubinstein-Reiner 1991 'cash at expiry').

    Spot follows dS/S = (c) dt + sigma dW under the pricing measure with cost of carry c (so the model forward is
    S0*exp(c*tau)); drift of the log price is nu = c - sigma^2/2. The payoff is paid at T, so the value is
    D * P(touch) with P(touch) the first-passage probability of the drifted Brownian motion.
    """
    if tau <= 0 or sigma <= 0:
        raise ValueError("tau and sigma must be positive")
    up = B > S0
    if (up and S0 >= B) or ((not up) and S0 <= B):
        return D
    nu = c - 0.5 * sigma**2
    s = sigma * np.sqrt(tau)
    a = np.log(B / S0)  # distance in log space (positive for an upper barrier)
    eta = 1.0 if up else -1.0
    # P(max_{u<=T} W_u + nu u >= a) for up; mirror for down (Reiner-Rubinstein, cash-at-expiry one-touch)
    p = norm.cdf(eta * (-a + nu * tau) / s) + np.exp(2 * nu * a / sigma**2) * norm.cdf(eta * (-a - nu * tau) / s)
    return float(D * min(max(p, 0.0), 1.0))
