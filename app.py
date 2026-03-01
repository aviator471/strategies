import matplotlib
matplotlib.use('Agg')

from flask import Flask, render_template, request, jsonify
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import io
import base64
import ta

import yfinance as yf
from datetime import datetime, timedelta
from backtesting import load_market_data, BacktestingEngine

app = Flask(__name__)

SCAN_TICKERS = [
    # Technology
    'AAPL', 'MSFT', 'NVDA', 'GOOGL', 'META', 'AMZN', 'TSLA', 'AMD', 'INTC', 'CRM',
    'ORCL', 'ADBE', 'QCOM', 'TXN', 'NOW', 'PANW', 'AMAT', 'MU', 'LRCX', 'KLAC',
    # Finance
    'JPM', 'BAC', 'WFC', 'GS', 'MS', 'BLK', 'SCHW', 'C', 'AXP', 'V', 'MA',
    # Healthcare
    'JNJ', 'UNH', 'PFE', 'ABBV', 'MRK', 'TMO', 'ABT', 'DHR', 'BMY', 'AMGN',
    # Consumer
    'WMT', 'HD', 'MCD', 'NKE', 'SBUX', 'COST', 'LOW', 'TGT', 'EBAY', 'DG',
    # Energy
    'XOM', 'CVX', 'COP', 'SLB', 'EOG', 'MPC', 'VLO', 'PSX', 'OXY', 'HAL',
    # Industrial
    'BA', 'CAT', 'GE', 'HON', 'MMM', 'UPS', 'FDX', 'LMT', 'RTX', 'DE',
    # ETFs
    'SPY', 'QQQ', 'IWM', 'DIA', 'GLD', 'TLT', 'XLF', 'XLK', 'XLE', 'XLV',
]


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/run', methods=['POST'])
def run_backtest():
    body = request.get_json()
    symbol = body.get('symbol', '').upper().strip()
    start_date = body.get('start_date', '')
    end_date = body.get('end_date', '')

    if not symbol or not start_date or not end_date:
        return jsonify({'error': 'All fields are required'}), 400

    data = load_market_data(symbol, start_date, end_date)
    if data is None or data.empty:
        return jsonify({'error': f'No data returned for {symbol}. Check ticker and date range.'}), 400

    strategy = body.get('strategy', 'sma_crossover')

    # Flatten MultiIndex columns returned by yfinance >= 0.2
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    try:
        data['signal'] = _apply_strategy(data, strategy)
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    data.name = symbol

    engine = BacktestingEngine(data)
    initial_value = engine.get_portfolio_value(data.iloc[0]['Close'])
    engine.run_backtest()

    final_value = engine.get_portfolio_value(data.iloc[-1]['Close'])
    returns = engine.get_portfolio_returns()

    total_returns = (final_value - initial_value) / initial_value
    annualized_returns = (1 + total_returns) ** (252 / len(data)) - 1
    volatility = float(np.std(returns) * np.sqrt(252))
    sharpe_ratio = float((annualized_returns - 0.02) / volatility) if volatility != 0 else 0.0

    if len(engine.trades) < 2:
        total_pnl, avg_trade_return, win_ratio = 0.0, 0.0, 0.0
    else:
        total_pnl, avg_trade_return, win_ratio = engine.calculate_performance()

    chart_b64 = _render_chart(engine, data)

    return jsonify({
        'metrics': {
            'total_returns': f'{total_returns:.2%}',
            'annualized_returns': f'{annualized_returns:.2%}',
            'volatility': f'{volatility:.2%}',
            'sharpe_ratio': f'{float(sharpe_ratio):.2f}',
            'total_pnl': f'{float(total_pnl):.2f}',
            'avg_trade_return': f'{float(avg_trade_return):.2%}',
            'win_ratio': f'{float(win_ratio):.2%}',
        },
        'chart': chart_b64,
    })


@app.route('/scan')
def scan_market():
    end_date = datetime.today().strftime('%Y-%m-%d')
    start_date = (datetime.today() - timedelta(days=400)).strftime('%Y-%m-%d')

    try:
        raw = yf.download(SCAN_TICKERS, start=start_date, end=end_date,
                          group_by='ticker', progress=False, threads=True)
    except Exception as e:
        return jsonify({'error': f'Download failed: {str(e)}'}), 500

    above_cloud = []
    below_cloud = []

    for ticker in SCAN_TICKERS:
        try:
            df = raw[ticker].dropna(subset=['Close', 'High', 'Low']) if isinstance(raw.columns, pd.MultiIndex) else raw.dropna(subset=['Close', 'High', 'Low'])
            if len(df) < 60:
                continue

            ichimoku = ta.trend.IchimokuIndicator(
                high=df['High'], low=df['Low'],
                window1=9, window2=26, window3=52,
            )
            tenkan  = ichimoku.ichimoku_conversion_line()
            kijun   = ichimoku.ichimoku_base_line()
            span_a  = ichimoku.ichimoku_a()
            span_b  = ichimoku.ichimoku_b()
            close   = df['Close']

            cloud_top = np.maximum(span_a, span_b)
            cloud_bot = np.minimum(span_a, span_b)

            # Scan the last 5 trading days for a TK cross
            for i in range(-5, 0):
                tk_bull = (tenkan.iloc[i] > kijun.iloc[i]) and (tenkan.iloc[i - 1] <= kijun.iloc[i - 1])
                tk_bear = (tenkan.iloc[i] < kijun.iloc[i]) and (tenkan.iloc[i - 1] >= kijun.iloc[i - 1])
                current_price = float(close.iloc[-1])
                ctop = float(cloud_top.iloc[-1])
                cbot = float(cloud_bot.iloc[-1])
                days_ago = abs(i)

                if tk_bull and current_price > ctop:
                    above_cloud.append({
                        'ticker': ticker,
                        'price': round(current_price, 2),
                        'days_ago': days_ago,
                        'cloud_top': round(ctop, 2),
                        'pct_above': round((current_price - ctop) / ctop * 100, 2),
                    })
                    break
                elif tk_bear and current_price < cbot:
                    below_cloud.append({
                        'ticker': ticker,
                        'price': round(current_price, 2),
                        'days_ago': days_ago,
                        'cloud_bot': round(cbot, 2),
                        'pct_below': round((cbot - current_price) / cbot * 100, 2),
                    })
                    break
        except Exception:
            continue

    above_cloud.sort(key=lambda x: (x['days_ago'], -x['pct_above']))
    below_cloud.sort(key=lambda x: (x['days_ago'], -x['pct_below']))

    return jsonify({
        'above_cloud': above_cloud[:10],
        'below_cloud': below_cloud[:10],
    })


def _apply_strategy(data, strategy):
    close = data['Close']
    if strategy == 'sma_crossover':
        sma_short = ta.trend.sma_indicator(close, window=50)
        sma_long = ta.trend.sma_indicator(close, window=200)
        return np.where(sma_short > sma_long, 1, -1)
    elif strategy == 'rsi':
        rsi = ta.momentum.rsi(close, window=14)
        return np.where(rsi < 30, 1, np.where(rsi > 70, -1, 0))
    elif strategy == 'macd':
        macd = ta.trend.MACD(close)
        return np.where(macd.macd() > macd.macd_signal(), 1, -1)
    elif strategy == 'bollinger_bands':
        bb = ta.volatility.BollingerBands(close)
        return np.where(close < bb.bollinger_lband(), 1,
               np.where(close > bb.bollinger_hband(), -1, 0))
    elif strategy == 'ichimoku':
        ichimoku = ta.trend.IchimokuIndicator(
            high=data['High'], low=data['Low'],
            window1=9,   # Tenkan-sen (conversion line)
            window2=26,  # Kijun-sen (base line)
            window3=52,  # Senkou Span B
        )
        tenkan = ichimoku.ichimoku_conversion_line()
        kijun  = ichimoku.ichimoku_base_line()
        span_a = ichimoku.ichimoku_a()
        span_b = ichimoku.ichimoku_b()

        cloud_top = np.maximum(span_a, span_b)
        cloud_bot = np.minimum(span_a, span_b)

        # Detect TK cross on current bar vs previous bar
        tk_bull = (tenkan > kijun) & (tenkan.shift(1) <= kijun.shift(1))
        tk_bear = (tenkan < kijun) & (tenkan.shift(1) >= kijun.shift(1))

        # Only act when price confirms cloud position
        buy  = tk_bull & (close > cloud_top)
        sell = tk_bear & (close < cloud_bot)

        return np.where(buy, 1, np.where(sell, -1, 0))
    elif strategy == 'triple_confirmation':
        # Trend: price above/below SMA-50
        sma50 = ta.trend.sma_indicator(close, window=50)
        # Momentum: MACD histogram (positive = bullish pressure building)
        macd_hist = ta.trend.MACD(close).macd_diff()
        # Overbought/oversold filter: RSI
        rsi = ta.momentum.rsi(close, window=14)
        buy  = (close > sma50) & (macd_hist > 0) & (rsi < 65)
        sell = (close < sma50) | (macd_hist < 0) | (rsi > 75)
        return np.where(buy, 1, np.where(sell, -1, 0))
    else:
        raise ValueError(f'Unknown strategy: {strategy}')


def _render_chart(engine, data):
    portfolio_value = [engine.get_portfolio_value(row['Close']) for _, row in data.iterrows()]

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(data.index, portfolio_value, label='Portfolio Value')
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Portfolio Value')
    ax1.set_title('Portfolio Value Over Time')

    ax2 = ax1.twinx()
    ax2.plot(data.index, data['signal'], 'r-', label='Buy/Sell Signal')
    ax2.set_ylabel('Signal')
    ax2.grid(None)

    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')


if __name__ == '__main__':
    app.run(debug=True)
