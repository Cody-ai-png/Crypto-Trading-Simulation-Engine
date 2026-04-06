# Crypto Trading Simulation Engine

An experimental cryptocurrency portfolio simulation that combines:
- market data from Binance
- LLM-generated actions (OpenAI)
- a simple portfolio/risk constraint loop

This repository is intended for simulation and software experimentation.

## Project Scope

- Current mode: **simulation only** (paper portfolio accounting)
- Data source: Binance market data APIs
- Action engine: constrained command output from an LLM
- Trade frequency: loop-based execution (default every 30 minutes)
- Live-trading toggle exists as future scaffolding, but real order placement is disabled in this public build

Live order placement is not implemented in this public version.

## Features

- Multi-asset simulation over a fixed symbol universe
- Portfolio tracking with fees and holdings
- Basic technical indicators (SMA/EMA/RSI/volatility)
- LLM decision prompt with command parsing and validation
- Portfolio value logging and trend plot output

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Create a local `.env` file in the repository root:

   ```env
   OPENAI_API_KEY=your_openai_key
   BINANCE_API_KEY=for_market_data
   BINANCE_API_SECRET=for_market_data
   ```

## Run

```bash
python .\CryptoPrinter\main.py
```

## Example Results

![AI Trading Simulation Results](assets/trading_results.png)

## Limitations

- Not production trading infrastructure
- No real execution engine in this public build
- Simplified fills/fees and no slippage model
- Limited performance metrics (currently focused on total return)

## Safety Note

This project is presented as a simulation prototype for portfolio and engineering demonstration. It is **not** investment advice.

## License

MIT (see `LICENSE`).
