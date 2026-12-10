# DerivLens
# DerivLens
### Options Analytics & Derivatives Risk Intelligence

DerivLens is a Python-based options analytics project built to explore how option prices, volatility, Greeks and market risk can be analysed in one place.

The idea behind the project was simple: instead of switching between different tools to calculate option prices, understand strategy payoffs and estimate portfolio risk, I wanted to bring these calculations together in an interactive dashboard.

The application currently focuses on Indian index derivatives, particularly NIFTY and BANKNIFTY.

**Live application:** https://derivlens.streamlit.app/

## What it does

The application brings together several areas of options and derivatives analysis:

- **Live Market Terminal:** Displays option-chain information, open interest, changes in open interest, implied volatility and market indicators. When the NSE feed is unavailable, the application can fall back to demonstration data.
- **Options Pricing:** Calculates European call and put prices using the Black–Scholes model and estimates implied volatility.
- **Greeks Analysis:** Calculates Delta, Gamma, Theta, Vega and Rho to understand how option prices respond to changes in market variables.
- **Strategy Analysis:** Models the payoff and profit/loss profiles of strategies such as Long Call, Long Put, Bull Call Spread, Bear Put Spread, Long Straddle and Short Strangle.
- **Portfolio Risk:** Estimates Value at Risk (VaR) and Conditional Value at Risk (CVaR) using historical and parametric approaches.
- **Stress Testing:** Examines how hypothetical market movements could affect portfolio value.
- **Market News and Strategy Research:** Includes dedicated sections for market news and strategy backtesting.

## Technology used

- Python
- Streamlit
- NumPy and Pandas
- SciPy
- Plotly
- Requests
- yfinance

## How to run locally

Clone the repository:

```bash
git clone https://github.com/bks99168-blip/DerivLens.git
cd DerivLens
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Start the application:

```bash
streamlit run app.py
```

## A note on market data

The market terminal attempts to retrieve data from available external sources. Access to NSE data can be restricted or unavailable, so the application includes a fallback demonstration dataset.

Please check the data-source indicator displayed in the application before interpreting any market figures. Some analytics, including dealer gamma exposure and sentiment indicators, are estimates based on assumptions rather than confirmed market positioning.

## Current scope

DerivLens is an independent learning and development project. Its pricing, strategy and risk calculations are intended for research and educational exploration, not as trading recommendations.

The project is still evolving. Improvements to data reliability, additional analytics and further testing are part of the development process.

## Repository

Source code: https://github.com/bks99168-blip/DerivLens

Built as a personal project to develop practical skills in financial modelling, derivatives analytics and Python-based application development.
