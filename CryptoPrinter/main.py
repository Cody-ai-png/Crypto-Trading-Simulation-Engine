######### main.py ######
#  python -m venv crypto
# .\crypto\Scripts\Activate
# .\crypto\Scripts\python.exe .\CryptoPrinter\main.py

#########################################################################
## ----------------------------- IMPORTS ----------------------------- ##
#########################################################################
from binance.client import Client
from binance.enums import *
import os
from datetime import datetime, timedelta, timezone
import time
import re
from CryptoPrinter.prompts import PROMPT_FOR_AI  # Import the updated prompt
from dotenv import load_dotenv  # Import dotenv
import matplotlib.pyplot as plt
import pandas as pd
import json
import tiktoken  # For estimating token counts
from math import isclose
import statistics  # For calculating volatility
from openai import OpenAI

#########################################################################
## --------------------------- DEFINITIONS --------------------------- ##
#########################################################################
load_dotenv()  # Load environment variables from .env file

LIVE_TRADING = False
TRADE_HISTORY = 10
TRADING_FEE = 0.001  # 0.10% fee for trading
MAX_ADVICE_RETRIES = 3

if LIVE_TRADING:
    raise RuntimeError(
        "LIVE_TRADING is not supported in this public build. "
        "Set LIVE_TRADING = False to run in simulation mode."
    )

openai_api_key = os.getenv("OPENAI_API_KEY")
if not openai_api_key:
    raise RuntimeError("OPENAI_API_KEY is required to run this project.")

clientAI = OpenAI(
    api_key=openai_api_key
)
# Initialize Binance client
binance_api_key = os.getenv("BINANCE_API_KEY")
binance_api_secret = os.getenv("BINANCE_API_SECRET")
client = Client(binance_api_key, binance_api_secret)

# Define tradable symbols as per prompts
symbols = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT",
           "ADAUSDT", "SOLUSDT", "DOTUSDT", "LINKUSDT"]

# Simulated portfolio
portfolio = {
    "balance": 1000,  # Starting balance in dollars
    "positions": {symbol: 0 for symbol in symbols},  # Initialize positions to zero
    "hold_periods": {symbol: 0 for symbol in symbols},  # Track holding periods
    "total_fees": 0.0  # Track total fees paid
}

past_trades = []
portfolio_history = []
initial_balance = portfolio["balance"]

#########################################################################
## --------------------------- FUNCTIONS ----------------------------- ##
#########################################################################

def round_float(value, decimals=8):
    factor = 10 ** decimals
    return int(value * factor) / factor

def serialize_positions(positions):
    serialized_positions = []
    for pos in positions:
        serialized_positions.append({
            'sym': pos['symbol'],
            'qty': pos['quantity'],
            'avg_buy_pr': pos['average_buy_price'],
            'cb': pos['cost_basis'],
            'pp': pos['direct_portfolio_percentage'],
            'upl': pos['unrealized_profit_loss'],
            'hp': pos['holding_period'],
            'tr': pos['trend']  # 'u' or 'd'
        })
    return serialized_positions

def record_trade(action, symbol, amount, fee, limit=None):
    trade_info = {
        "action": action,
        "symbol": symbol,
        "amount": amount,
        "fee": fee,
        "time": datetime.now().isoformat(),
    }
    if limit is not None:
        trade_info["limit"] = limit
    past_trades.append(trade_info)
    if len(past_trades) > TRADE_HISTORY:  # Keep only the last TRADE_HISTORY trades
        past_trades.pop(0)

def calculate_sma(prices, window):
    if len(prices) < window:
        return None
    return sum(prices[-window:]) / window

def calculate_volatility(prices):
    if len(prices) < 2:
        return 0.0
    returns = [prices[i+1] - prices[i] for i in range(len(prices)-1)]
    volatility = statistics.stdev(returns)
    return volatility

def calculate_ema(prices, window):
    if len(prices) < window:
        return None
    ema = prices[0]
    k = 2 / (window + 1)
    for price in prices[1:]:
        ema = price * k + ema * (1 - k)
    return ema

def calculate_rsi(prices, period=14):
    if len(prices) < period + 1:
        return None
    deltas = [prices[i] - prices[i - 1] for i in range(1, len(prices))]
    gains = [delta if delta > 0 else 0 for delta in deltas]
    losses = [-delta if delta < 0 else 0 for delta in deltas]
    avg_gain = sum(gains[-period:]) / period
    avg_loss = sum(losses[-period:]) / period
    if avg_loss == 0:
        return 100
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def compute_market_indicators():
    indicators = {}
    symbols_to_include = symbols.copy()  # Include all symbols

    # Calculate start and end timestamps in milliseconds with timezone awareness
    end_time = datetime.now(timezone.utc)
    start_time = end_time - timedelta(hours=7)  # Fetch data for the last 7 hours
    start_ts = int(start_time.timestamp() * 1000)
    end_ts = int(end_time.timestamp() * 1000)

    for symbol in symbols_to_include:
        try:
            # Fetch historical data
            candles = client.get_historical_klines(
                symbol,
                Client.KLINE_INTERVAL_15MINUTE,
                start_ts,
                end_ts
            )

            if not candles:
                print(f"No candles returned for {symbol}")
                continue

            closing_prices = [float(candle[4]) for candle in candles]

            # Ensure enough data is available
            if len(closing_prices) < 28:
                print(f"Not enough data to calculate indicators for {symbol}")
                continue

            # Calculate percentage changes
            pct_change_15m = ((closing_prices[-1] - closing_prices[-2]) / closing_prices[-2]) * 100
            pct_change_30m = ((closing_prices[-1] - closing_prices[-3]) / closing_prices[-3]) * 100
            pct_change_1h = ((closing_prices[-1] - closing_prices[-5]) / closing_prices[-5]) * 100
            pct_change_2h = ((closing_prices[-1] - closing_prices[-9]) / closing_prices[-9]) * 100

            # Calculate SMAs and EMAs
            sma_7 = calculate_sma(closing_prices, 7)
            sma_14 = calculate_sma(closing_prices, 14)
            ema_7 = calculate_ema(closing_prices, 7)
            ema_14 = calculate_ema(closing_prices, 14)

            # Calculate RSI
            rsi = calculate_rsi(closing_prices, period=14)

            # Calculate volatility
            volatility = calculate_volatility(closing_prices)

            # Determine trend based on EMA crossover
            if ema_7 > ema_14:
                trend = 'u'  # Uptrend
            elif ema_7 < ema_14:
                trend = 'd'  # Downtrend
            else:
                trend = 'n'  # Neutral

            indicators[symbol] = {
                'sym': symbol,
                'price': round_float(closing_prices[-1], 2),
                'pct_change_15m': round_float(pct_change_15m, 2),
                'pct_change_30m': round_float(pct_change_30m, 2),
                'pct_change_1h': round_float(pct_change_1h, 2),
                'pct_change_2h': round_float(pct_change_2h, 2),
                'sma_7': round_float(sma_7, 2),
                'sma_14': round_float(sma_14, 2),
                'ema_7': round_float(ema_7, 2),
                'ema_14': round_float(ema_14, 2),
                'rsi': round_float(rsi, 2),
                'volatility': round_float(volatility, 4),
                'trend': trend  # Include the trend
            }
            # Uncomment the next line if you want to see the indicators printed
            # print(f"Indicators for {symbol}: {indicators[symbol]}")
        except Exception as e:
            print(f"Error computing indicators for {symbol}: {e}")
            import traceback
            traceback.print_exc()

    return indicators


def get_balance():
    if LIVE_TRADING:
        raise NotImplementedError("Live account balance is not supported in this public build.")
    else:
        return portfolio["balance"]

def simulate_buy(symbol, amount):
    amount = float(amount)
    balance = portfolio["balance"]

    # Round down the amount to the available balance
    if amount > balance:
        amount = round_float(balance, 2)
        print(f"Adjusted buy amount to available balance: ${amount}")

    # Ensure amount meets the minimum trade size
    if amount < 10:
        print(f"Trade amount ${amount} is below the minimum trade size.")
        return

    price = float(client.get_symbol_ticker(symbol=symbol)['price'])
    quantity = (amount / price) * (1 - TRADING_FEE)
    fee = amount * TRADING_FEE

    portfolio["balance"] -= amount
    portfolio["positions"][symbol] += quantity
    portfolio["hold_periods"][symbol] = 0  # Reset hold period on new purchase
    portfolio["total_fees"] += fee  # Update total fees

    # Update average buy price
    total_cost = portfolio.get("total_cost", {}).get(symbol, 0) + amount
    total_quantity = portfolio["positions"][symbol]
    average_buy_price = total_cost / total_quantity if total_quantity != 0 else 0

    # Store in portfolio
    portfolio.setdefault("average_buy_price", {})[symbol] = average_buy_price
    portfolio.setdefault("total_cost", {})[symbol] = total_cost

    record_trade("buy_crypto_amount", symbol, amount, fee)
    print(f"Simulated buying ${amount} of {symbol} at {price} with fee ${fee}")

def simulate_sell(symbol, quantity):
    quantity = float(quantity)
    available_quantity = portfolio["positions"].get(symbol, 0)

    # Round down the quantity to available holdings
    if quantity > available_quantity:
        quantity = round_float(available_quantity, 8)
        print(f"Adjusted sell quantity to available holdings: {quantity} units")

    if quantity <= 0:
        print(f"No {symbol} holdings available to sell.")
        return

    price = float(client.get_symbol_ticker(symbol=symbol)['price'])
    amount = quantity * price * (1 - TRADING_FEE)
    fee = quantity * price * TRADING_FEE

    portfolio["balance"] += amount
    portfolio["positions"][symbol] -= quantity
    portfolio["hold_periods"][symbol] = 0  # Reset hold period on sell
    portfolio["total_fees"] += fee  # Update total fees

    # Adjust total cost and average buy price
    total_cost = portfolio["total_cost"][symbol]
    average_buy_price = portfolio["average_buy_price"][symbol]
    total_cost -= average_buy_price * quantity

    if portfolio["positions"][symbol] == 0:
        # Reset average buy price if no more holdings
        portfolio["average_buy_price"][symbol] = 0
        portfolio["total_cost"][symbol] = 0
    else:
        portfolio["total_cost"][symbol] = total_cost

    record_trade("sell_crypto_amount", symbol, amount, fee)
    print(f"Simulated selling {quantity} of {symbol} at {price} with fee ${fee}")

def buy_crypto_amount(symbol, amount):
    if LIVE_TRADING:
        raise NotImplementedError("Live buy order placement is not supported in this public build.")
    else:
        simulate_buy(symbol, amount)

def sell_crypto_amount(symbol, quantity):
    if LIVE_TRADING:
        raise NotImplementedError("Live sell order placement is not supported in this public build.")
    else:
        simulate_sell(symbol, quantity)

def get_positions(market_indicators=None):
    if market_indicators is None:
        market_indicators = {}
    positions = []
    portfolio_worth = calculate_portfolio_worth()
    for symbol, quantity in portfolio["positions"].items():
        if quantity > 0:
            average_buy_price = portfolio.get("average_buy_price", {}).get(symbol, 0)
            cost_basis = average_buy_price * quantity
            current_price = float(client.get_symbol_ticker(symbol=symbol)['price'])
            current_value = quantity * current_price
            unrealized_profit_loss = ((current_value - cost_basis) / cost_basis) * 100 if cost_basis != 0 else 0
            direct_portfolio_percentage = (cost_basis / portfolio_worth) * 100 if portfolio_worth != 0 else 0
            trend = market_indicators.get(symbol, {}).get('trend', 'n')  # Use 'n' if trend not found
            positions.append({
                'symbol': symbol,
                'quantity': quantity,
                'average_buy_price': average_buy_price,
                'cost_basis': cost_basis,
                'direct_portfolio_percentage': direct_portfolio_percentage,
                'unrealized_profit_loss': unrealized_profit_loss,
                'holding_period': portfolio['hold_periods'][symbol],
                'trend': trend
            })
    return positions

def calculate_portfolio_worth():
    total_worth = 0.0
    if LIVE_TRADING:
        raise NotImplementedError("Live portfolio valuation is not supported in this public build.")
    else:
        # Use simulated portfolio
        total_worth += portfolio["balance"]  # Start with the cash balance
        for symbol, quantity in portfolio["positions"].items():
            if quantity > 0:
                price = float(client.get_symbol_ticker(symbol=symbol)['price'])
                total_worth += quantity * price
    return total_worth

def estimate_token_count(text):
    encoding = tiktoken.encoding_for_model('gpt-4')
    tokens = encoding.encode(text)
    return len(tokens)

def get_trade_advice():
    # Get all the necessary information
    market_indicators = compute_market_indicators()

    balance = get_balance()
    positions = serialize_positions(get_positions(market_indicators))

    # Prepare market data string
    market_data_list = []
    for sym, data in market_indicators.items():
        # Compress data using short keys and remove unnecessary characters
        data_str = f"{sym}:p{data['price']},pc1h{data['pct_change_1h']}%,rsi{data['rsi']},vol{data['volatility']}"
        market_data_list.append(data_str)
    market_data_str = ";".join(market_data_list)

    # Build info string
    info_str = f"MarketData:{market_data_str};Balance:{round_float(balance)};Positions:{json.dumps(positions)};Fees:{round_float(portfolio['total_fees'],2)}"

    # Prepare prompt
    prompt = PROMPT_FOR_AI + "\n\n" + info_str

    # Estimate token count
    total_tokens = estimate_token_count(prompt)
    print(f"Estimated total tokens: {total_tokens}")

    # Adjust data if necessary
    MAX_TOKENS = 1000  # Adjust to your desired limit
    if total_tokens > MAX_TOKENS:
        # Handle token overflow by removing less relevant symbols
        print("Total tokens exceed the limit. Reducing data...")
        # Sort symbols by priority (positions first, then by absolute pct_change_1h)
        positions_symbols = [pos['sym'] for pos in positions]
        remaining_symbols = [sym for sym in market_indicators.keys() if sym not in positions_symbols]
        remaining_symbols.sort(key=lambda x: abs(market_indicators[x]['pct_change_1h']), reverse=True)
        # Include only top N symbols to reduce token count
        top_symbols = positions_symbols + remaining_symbols[:5]  # Adjust number as needed

        # Rebuild market data string with top symbols
        market_data_list = []
        for sym in top_symbols:
            data = market_indicators[sym]
            data_str = f"{sym}:p{data['price']},pc1h{data['pct_change_1h']}%,rsi{data['rsi']},vol{data['volatility']}"
            market_data_list.append(data_str)
        market_data_str = ";".join(market_data_list)

        # Rebuild info_str and re-estimate token count
        info_str = f"MarketData:{market_data_str};Balance:{round_float(balance)};Positions:{json.dumps(positions)};Fees:{round_float(portfolio['total_fees'],2)}"
        prompt = PROMPT_FOR_AI + "\n\n" + info_str
        total_tokens = estimate_token_count(prompt)
        print(f"Adjusted total tokens: {total_tokens}")

    # Feed the prompt to the AI
    try:
        response = clientAI.chat.completions.create(
            messages=[
                {"role": "system", "content": prompt}
            ],
            model="gpt-4",
            temperature=0.3,
            max_tokens=200  # Limit the response length
        )
        res = response.choices[0].message.content
        print(f"AI Response: {res}")  # Log the AI's response
    except Exception as e:
        print(f"Error during OpenAI API call: {e}")
        res = "do_nothing()"

    return res


def should_sell(position):
    # Only sell if holding period > minimum or if certain conditions are met
    min_holding_period = 2  # Minimum number of iterations to hold an asset
    holding_period = portfolio['hold_periods'][position['symbol']]
    if holding_period < min_holding_period:
        return False
    # Sell if profit > 7%, loss > 2%, or trend is 'd' (downtrend)
    if position['unrealized_profit_loss'] > 7 or position['unrealized_profit_loss'] < -2 or position['trend'] == 'd':
        return True
    return False

def check_auto_sell():
    positions = get_positions()
    for position in positions:
        if should_sell(position):
            sell_crypto_amount(position['symbol'], position['quantity'])

def execute_response(response):
    commands = re.findall(r'(\w+_?\w*\(.*?\))', response)
    if not commands:
        print("Invalid response:", response)
        return False
    executed_any = False
    for cmd in commands:
        match = re.match(r'(\w+_?\w*)\((.*?)\)', cmd)
        if match:
            command = match.group(1)
            args_str = match.group(2).strip()
            if args_str == '':
                args = []
            else:
                args = []
                for arg in args_str.split(','):
                    arg = arg.strip().strip('\'"')
                    try:
                        arg_value = float(arg)
                        args.append(str(arg_value))
                    except ValueError:
                        # It's a string (symbol), keep it as is
                        args.append(arg)
            command_map = {
                "buy_crypto_amount": buy_crypto_amount,
                "sell_crypto_amount": sell_crypto_amount,
                "do_nothing": lambda: None  # No action needed
            }
            function_to_execute = command_map.get(command)
            if function_to_execute:
                symbol = args[0] if len(args) > 0 else None
                if symbol and symbol not in symbols:
                    print(f"{symbol} is not in the list of tradable symbols.")
                    continue
                print(f"Executing command {command} with args {args} in 5 seconds.")
                time.sleep(5)
                # Additional validation and adjustments
                if command == "buy_crypto_amount":
                    if len(args) < 2:
                        print(f"Invalid args for {command}: {args}")
                        continue
                    amount = float(args[1])
                    balance = get_balance()
                    portfolio_worth = calculate_portfolio_worth()
                    max_allocation = portfolio_worth * 0.5  # Do not allocate more than 50% to a single asset
                    current_allocation = portfolio['positions'].get(symbol, 0) * float(client.get_symbol_ticker(symbol=symbol)['price'])
                    max_additional_allocation = max_allocation - current_allocation

                    if amount > max_additional_allocation:
                        amount = round_float(max_additional_allocation, 2)
                        args[1] = str(amount)
                        print(f"Adjusted buy amount to maximum allocation for {symbol}: ${amount}")

                    if amount > balance:
                        amount = round_float(balance, 2)
                        args[1] = str(amount)
                        print(f"Adjusted buy amount to available balance: ${amount}")

                    if amount < 10:
                        print(f"Amount ${amount} is below the minimum trade size.")
                        continue

                    args[1] = str(amount)  # Update the amount in args

                if command == "sell_crypto_amount":
                    if len(args) < 2:
                        print(f"Invalid args for {command}: {args}")
                        continue
                    quantity = float(args[1])
                    positions = get_positions()
                    position = next((pos for pos in positions if pos['symbol'] == symbol), None)
                    if position:
                        available_quantity = position['quantity']
                        if quantity > available_quantity:
                            quantity = round_float(available_quantity, 8)
                            args[1] = str(quantity)
                            print(f"Adjusted sell quantity to available holdings: {quantity} units")
                        if quantity <= 0:
                            print(f"No holdings available to sell for {symbol}.")
                            continue

                        # Enforce holding period restrictions
                        min_holding_period = 2  # Minimum number of iterations to hold an asset
                        holding_period = portfolio['hold_periods'][symbol]
                        if holding_period < min_holding_period:
                            # Check if stop-loss or take-profit conditions are met
                            upl = position['unrealized_profit_loss']
                            if upl > 7 or upl < -2:
                                # Allow sell
                                print(f"Stop-loss or take-profit condition met for {symbol}; proceeding to sell.")
                            else:
                                print(f"Holding period for {symbol} not met; skipping sell command.")
                                continue
                    else:
                        print(f"No holdings found for {symbol}. Cannot sell.")
                        continue
                function_to_execute(*args)
                executed_any = True
            else:
                print("Invalid command:", command)
        else:
            print("Invalid command format:", cmd)
    return executed_any

def print_portfolio_summary():
    balance = portfolio["balance"]
    positions = portfolio["positions"]
    total_fees = portfolio["total_fees"]

    summary = f"Portfolio Summary:\nCash Balance: ${balance:.2f}\nTotal Fees Paid: ${total_fees:.2f}\n"
    for symbol, quantity in positions.items():
        if quantity > 0:
            summary += f"{symbol}: {quantity} units (Held for {portfolio['hold_periods'][symbol]} iterations)\n"

    print(summary)

def track_portfolio_worth():
    timestamp = datetime.now().isoformat()
    worth = calculate_portfolio_worth()
    portfolio_history.append({"timestamp": timestamp, "worth": worth})
    return worth

def save_portfolio_plot():
    # Create a DataFrame from portfolio history
    df = pd.DataFrame(portfolio_history)
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # Plot the portfolio worth over time
    plt.figure(figsize=(10, 6))
    plt.plot(df['timestamp'], df['worth'], marker='o', linestyle='-')
    plt.title('GPT-4 Portfolio Worth Over Time')
    plt.xlabel('Time')
    plt.ylabel('Portfolio Worth ($)')
    plt.grid(True)

    # Create "plots" directory if it doesn't exist
    os.makedirs("plots", exist_ok=True)
    plot_path = "plots/gpt4_trend.png"
    plt.savefig(plot_path)
    plt.close()
    print(f"Saved portfolio trend plot to {plot_path}")

def update_hold_periods():
    for symbol in portfolio["positions"]:
        if portfolio["positions"][symbol] > 0:
            portfolio["hold_periods"][symbol] += 1

def calculate_performance_metrics():
    total_return = ((calculate_portfolio_worth() - initial_balance) / initial_balance) * 100
    print(f"Total Return: {total_return:.2f}%")

#########################################################################
## ---------------------------- MAIN LOOP ---------------------------- ##
#########################################################################

iteration_count = 0  # Counter for iterations
time_elapsed = 0  # Initialize time elapsed in minutes

# Create "data" directory if it doesn't exist
os.makedirs("data", exist_ok=True)
output_file_path = "data/portfolio_data.txt"

while True:
    # Check for automatic sell conditions
    check_auto_sell()

    # Execute AI trade advice and record portfolio worth
    executed = False
    for attempt in range(1, MAX_ADVICE_RETRIES + 1):
        if execute_response(get_trade_advice()):
            executed = True
            break
        print(f"Retrying command parsing ({attempt}/{MAX_ADVICE_RETRIES})...")
        time.sleep(2)
    if not executed:
        print("No valid command received after retries; skipping trade actions this cycle.")

    portfolio_worth = track_portfolio_worth()  # Track worth each loop
    print(f"Current portfolio worth: ${portfolio_worth:.2f}")
    print_portfolio_summary()
    calculate_performance_metrics()

    # Update hold periods for positions
    update_hold_periods()

    # Save time_elapsed and portfolio_worth to the file
    with open(output_file_path, "a") as f:
        f.write(f"{time_elapsed},{portfolio_worth:.2f}\n")

    # Increment time_elapsed by 30 minutes per iteration
    time_elapsed += 30

    # Save portfolio trend plot every 2 iterations (~1 hour)
    iteration_count += 1
    if iteration_count % 2 == 0:
        save_portfolio_plot()

    time.sleep(1800)  # Sleep for 30 minutes
