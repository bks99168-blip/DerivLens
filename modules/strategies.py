
import numpy as np


def calculate_strategy_payoff(
    strategy,
    spot_prices,
    strike_1,
    premium_1,
    strike_2=None,
    premium_2=0.0
):
    """
    Calculate options strategy P&L at expiry.

    All values are per unit, excluding brokerage and taxes.

    For spreads:
    K1 = Lower strike
    K2 = Higher strike

    Bull Call Spread:
    Premium 1 = Long lower-strike call
    Premium 2 = Short higher-strike call

    Bear Put Spread:
    Premium 1 = Short lower-strike put
    Premium 2 = Long higher-strike put

    Long Straddle:
    Premium 1 = Call premium
    Premium 2 = Put premium

    Short Strangle:
    Premium 1 = Short put premium received
    Premium 2 = Short call premium received
    """

    prices = np.asarray(spot_prices, dtype=float)

    if np.any(prices < 0):
        raise ValueError("Spot prices cannot be negative.")

    if strike_1 <= 0 or premium_1 < 0 or premium_2 < 0:
        raise ValueError("Invalid strike or premium.")

    if strategy in ["Bull Call Spread", "Bear Put Spread"]:
        if strike_2 is None or strike_2 <= strike_1:
            raise ValueError("K2 must be greater than K1.")

    if strategy in ["Long Straddle", "Short Strangle"]:
        if strategy == "Long Straddle":
            strike_2 = strike_1
        elif strike_2 is None or strike_2 <= strike_1:
            raise ValueError("Short Strangle requires K2 > K1.")

    if strategy == "Long Call":

        pnl = np.maximum(prices - strike_1, 0) - premium_1

    elif strategy == "Long Put":

        pnl = np.maximum(strike_1 - prices, 0) - premium_1

    elif strategy == "Bull Call Spread":

        pnl = (
            np.maximum(prices - strike_1, 0)
            - np.maximum(prices - strike_2, 0)
            - premium_1 + premium_2
        )

    elif strategy == "Bear Put Spread":

        pnl = (
            np.maximum(strike_2 - prices, 0)
            - np.maximum(strike_1 - prices, 0)
            - premium_2 + premium_1
        )

    elif strategy == "Long Straddle":

        pnl = (
            np.maximum(prices - strike_1, 0)
            + np.maximum(strike_1 - prices, 0)
            - premium_1 - premium_2
        )

    elif strategy == "Short Strangle":

        pnl = (
            premium_1 + premium_2
            - np.maximum(strike_1 - prices, 0)
            - np.maximum(prices - strike_2, 0)
        )

    else:
        raise ValueError("Unsupported options strategy.")

    return pnl
