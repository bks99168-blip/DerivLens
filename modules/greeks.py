
import numpy as np
from scipy.stats import norm


def calculate_greeks(S, K, T, r, sigma, option_type="call", q=0.0):
    """
    Calculate the five Black-Scholes Greeks.

    Theta is expressed per calendar day.
    Vega and Rho are expressed per 1 percentage-point change.
    """

    option_type = option_type.lower()

    if S <= 0 or K <= 0:
        raise ValueError("S and K must be positive.")

    if T <= 0 or sigma <= 0:
        raise ValueError("T and sigma must be positive.")

    if option_type not in ("call", "put"):
        raise ValueError("Option type must be call or put.")

    sqrt_T = np.sqrt(T)

    d1 = (
        np.log(S / K) +
        (r - q + 0.5 * sigma**2) * T
    ) / (sigma * sqrt_T)

    d2 = d1 - sigma * sqrt_T

    discount_q = np.exp(-q * T)
    discount_r = np.exp(-r * T)

    pdf_d1 = norm.pdf(d1)

    # Gamma and Vega are common to calls and puts
    gamma = (
        discount_q * pdf_d1 /
        (S * sigma * sqrt_T)
    )

    vega = (
        S * discount_q * pdf_d1 * sqrt_T / 100
    )

    if option_type == "call":

        delta = discount_q * norm.cdf(d1)

        theta = (
            -S * discount_q * pdf_d1 * sigma / (2 * sqrt_T)
            - r * K * discount_r * norm.cdf(d2)
            + q * S * discount_q * norm.cdf(d1)
        ) / 365

        rho = (
            K * T * discount_r * norm.cdf(d2) / 100
        )

    else:

        delta = discount_q * (norm.cdf(d1) - 1)

        theta = (
            -S * discount_q * pdf_d1 * sigma / (2 * sqrt_T)
            + r * K * discount_r * norm.cdf(-d2)
            - q * S * discount_q * norm.cdf(-d1)
        ) / 365

        rho = (
            -K * T * discount_r * norm.cdf(-d2) / 100
        )

    return {
        "Delta": float(delta),
        "Gamma": float(gamma),
        "Theta": float(theta),
        "Vega": float(vega),
        "Rho": float(rho)
    }
