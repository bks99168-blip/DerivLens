
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq


def black_scholes(
    S, K, T, r, sigma, option_type="call", q=0.0
):
    """
    Calculate European option price using Black-Scholes.

    S: Current underlying asset price
    K: Strike price
    T: Time to expiry in years
    r: Annual risk-free interest rate (decimal)
    sigma: Annual volatility (decimal)
    option_type: 'call' or 'put'
    q: Annual dividend yield (decimal)
    """

    option_type = option_type.lower()

    if S <= 0 or K <= 0:
        raise ValueError("Asset price and strike must be positive.")

    if T < 0 or sigma < 0:
        raise ValueError("Time and volatility cannot be negative.")

    if option_type not in ("call", "put"):
        raise ValueError("Option type must be call or put.")

    # Expiry
    if T == 0:
        if option_type == "call":
            return max(S - K, 0)
        return max(K - S, 0)

    # Zero-volatility case
    if sigma == 0:
        discounted_spot = S * np.exp(-q * T)
        discounted_strike = K * np.exp(-r * T)

        if option_type == "call":
            return max(discounted_spot - discounted_strike, 0)

        return max(discounted_strike - discounted_spot, 0)

    # Black-Scholes calculations
    d1 = (
        np.log(S / K) +
        (r - q + 0.5 * sigma ** 2) * T
    ) / (sigma * np.sqrt(T))

    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "call":
        price = (
            S * np.exp(-q * T) * norm.cdf(d1)
            - K * np.exp(-r * T) * norm.cdf(d2)
        )

    else:
        price = (
            K * np.exp(-r * T) * norm.cdf(-d2)
            - S * np.exp(-q * T) * norm.cdf(-d1)
        )

    return float(price)


def implied_volatility(
    market_price, S, K, T, r,
    option_type="call", q=0.0
):
    """
    Calculate implied volatility using Brent's method.
    Returns annualised volatility as a decimal.
    """

    if market_price < 0 or S <= 0 or K <= 0 or T <= 0:
        raise ValueError("Invalid option inputs.")

    option_type = option_type.lower()

    if option_type not in ("call", "put"):
        raise ValueError("Option type must be call or put.")

    # No-arbitrage price bounds
    discounted_spot = S * np.exp(-q * T)
    discounted_strike = K * np.exp(-r * T)

    if option_type == "call":
        lower_bound = max(discounted_spot - discounted_strike, 0)
        upper_bound = discounted_spot
    else:
        lower_bound = max(discounted_strike - discounted_spot, 0)
        upper_bound = discounted_strike

    if not (lower_bound < market_price < upper_bound):
        raise ValueError("Market price is outside valid theoretical bounds.")

    def objective(volatility):
        return (
            black_scholes(S, K, T, r, volatility, option_type, q)
            - market_price
        )

    return float(brentq(objective, 1e-6, 5.0))
