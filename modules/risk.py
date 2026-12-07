
import numpy as np
from scipy.stats import norm


def historical_var_cvar(returns, portfolio_value, confidence=0.95):
    """
    Historical VaR and CVaR using portfolio return observations.

    returns: Array of decimal returns, e.g. -0.02 = -2%
    portfolio_value: Current portfolio value
    confidence: 0.95 or 0.99

    VaR and CVaR are returned as positive loss amounts.
    """

    returns = np.asarray(returns, dtype=float)

    if len(returns) < 2 or not np.all(np.isfinite(returns)):
        raise ValueError("Provide at least two valid return observations.")

    if portfolio_value <= 0:
        raise ValueError("Portfolio value must be positive.")

    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between 0 and 1.")

    losses = -returns * portfolio_value

    var = np.quantile(losses, confidence)

    tail_losses = losses[losses >= var]

    cvar = np.mean(tail_losses)

    return {
        "VaR": float(var),
        "CVaR": float(cvar)
    }


def parametric_var_cvar(returns, portfolio_value, confidence=0.95):
    """
    Parametric VaR and CVaR assuming normally distributed returns.

    Uses sample standard deviation (ddof=1).
    """

    returns = np.asarray(returns, dtype=float)

    if len(returns) < 2 or not np.all(np.isfinite(returns)):
        raise ValueError("Provide at least two valid return observations.")

    if portfolio_value <= 0:
        raise ValueError("Portfolio value must be positive.")

    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between 0 and 1.")

    mean_return = np.mean(returns)
    volatility = np.std(returns, ddof=1)

    z_score = norm.ppf(confidence)

    var = portfolio_value * (
        -mean_return + volatility * z_score
    )

    cvar = portfolio_value * (
        -mean_return
        + volatility * norm.pdf(z_score) / (1 - confidence)
    )

    return {
        "VaR": float(var),
        "CVaR": float(cvar),
        "Mean Return": float(mean_return),
        "Volatility": float(volatility)
    }


def stress_test(portfolio_value, scenarios):
    """
    Calculate portfolio P&L under user-defined market shocks.

    Scenarios must contain decimal returns.
    Example: -0.10 represents a 10% decline.
    """

    if portfolio_value <= 0:
        raise ValueError("Portfolio value must be positive.")

    results = {}

    for scenario, shock in scenarios.items():

        if not np.isfinite(shock):
            raise ValueError("Scenario shocks must be finite.")

        pnl = portfolio_value * shock

        results[scenario] = {
            "Market Shock (%)": shock * 100,
            "Portfolio P&L": pnl,
            "Portfolio Value": portfolio_value + pnl
        }

    return results


# Illustrative scenarios, not calibrated historical forecasts.
DEFAULT_STRESS_SCENARIOS = {
    "Market Crash": -0.20,
    "Severe Correction": -0.15,
    "Market Correction": -0.10,
    "Moderate Decline": -0.05,
    "Flat Market": 0.00,
    "Moderate Rally": 0.05,
    "Strong Rally": 0.10,
    "Extreme Rally": 0.15
}
