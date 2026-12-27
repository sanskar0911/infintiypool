import numpy as np
import pandas as pd

TRADING_DAYS = 252


def cagr(equity: pd.Series) -> float:
    if len(equity) < 2:
        return np.nan
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    if years <= 0:
        return np.nan
    return (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1


def ann_vol(returns: pd.Series) -> float:
    return returns.std() * np.sqrt(TRADING_DAYS)


def sharpe(returns: pd.Series, rf=0.0) -> float:
    excess = returns - rf / TRADING_DAYS
    sd = excess.std()
    if sd == 0 or sd != sd:
        return np.nan
    return (excess.mean() / sd) * np.sqrt(TRADING_DAYS)


def sortino(returns: pd.Series, rf=0.0) -> float:
    excess = returns - rf / TRADING_DAYS
    downside = excess[excess < 0]
    dd = downside.std()
    if dd == 0 or dd != dd:
        return np.nan
    return (excess.mean() / dd) * np.sqrt(TRADING_DAYS)


def max_drawdown(equity: pd.Series) -> float:
    running_max = equity.cummax()
    dd = equity / running_max - 1
    return dd.min()


def max_drawdown_duration(equity: pd.Series) -> int:
    running_max = equity.cummax()
    in_dd = equity < running_max
    if not in_dd.any():
        return 0
    grp = (~in_dd).cumsum()
    durations = in_dd.groupby(grp).sum()
    return int(durations.max())


def calmar(equity: pd.Series, returns: pd.Series) -> float:
    mdd = max_drawdown(equity)
    if mdd == 0 or mdd != mdd:
        return np.nan
    return cagr(equity) / abs(mdd)


def win_rate(trade_pnls) -> float:
    trade_pnls = pd.Series(trade_pnls, dtype=float)
    if len(trade_pnls) == 0:
        return np.nan
    return (trade_pnls > 0).mean()


def profit_factor(trade_pnls) -> float:
    trade_pnls = pd.Series(trade_pnls, dtype=float)
    gains = trade_pnls[trade_pnls > 0].sum()
    losses = -trade_pnls[trade_pnls < 0].sum()
    if losses == 0:
        return np.nan
    return gains / losses


def avg_win(trade_pnls) -> float:
    """Mean P&L of winning trades only. NaN if there are no winning trades."""
    trade_pnls = pd.Series(trade_pnls, dtype=float)
    wins = trade_pnls[trade_pnls > 0]
    return float(wins.mean()) if len(wins) else np.nan


def avg_loss(trade_pnls) -> float:
    """Mean P&L of losing trades only (negative number). NaN if there are
    no losing trades."""
    trade_pnls = pd.Series(trade_pnls, dtype=float)
    losses = trade_pnls[trade_pnls < 0]
    return float(losses.mean()) if len(losses) else np.nan


def risk_reward_ratio(trade_pnls) -> float:
    """Average Winning Trade / |Average Losing Trade|.
    Returns NaN (not inf) when there are no winning trades, no losing
    trades, or fewer than one trade in total -- an undefined ratio should
    never be silently reported as a number."""
    aw = avg_win(trade_pnls)
    al = avg_loss(trade_pnls)
    if aw != aw or al != al or al == 0:
        return np.nan
    return aw / abs(al)


def expectancy(trade_pnls) -> float:
    """Expectancy = (Win Rate * Average Win) - (Loss Rate * |Average Loss|).
    Handles the case of zero winners or zero losers without letting a NaN
    avg_win/avg_loss poison the result: if the win (loss) rate is exactly
    zero, that term contributes zero regardless of avg_win/avg_loss being
    undefined."""
    trade_pnls = pd.Series(trade_pnls, dtype=float)
    n = len(trade_pnls)
    if n == 0:
        return np.nan
    wr = win_rate(trade_pnls)
    lr = 1.0 - wr
    aw = avg_win(trade_pnls)
    al = avg_loss(trade_pnls)
    win_term = wr * aw if wr > 0 else 0.0
    loss_term = lr * abs(al) if lr > 0 else 0.0
    return win_term - loss_term


def turnover(fill_notionals, equity: pd.Series, trading_days_per_year=TRADING_DAYS) -> float:
    """Annualized turnover = (total traded notional / average portfolio
    value) / years covered. A turnover of 1.0 means the portfolio's value
    was fully "turned over" in traded notional once per year on average."""
    if equity is None or len(equity) == 0:
        return np.nan
    total_notional = float(pd.Series(fill_notionals, dtype=float).sum()) if len(fill_notionals) else 0.0
    avg_equity = float(equity.mean())
    n_days = len(equity)
    years = n_days / trading_days_per_year
    if avg_equity == 0 or avg_equity != avg_equity or years <= 0:
        return np.nan
    return (total_notional / avg_equity) / years


def var_cvar(returns: pd.Series, alpha=0.05):
    var = returns.quantile(alpha)
    cvar = returns[returns <= var].mean()
    return var, cvar


def tail_ratio(returns: pd.Series) -> float:
    right = np.percentile(returns.dropna(), 95)
    left = np.percentile(returns.dropna(), 5)
    if left == 0:
        return np.nan
    return abs(right / left)


def skew_kurt(returns: pd.Series):
    return returns.skew(), returns.kurt()


def transaction_cost_summary(transaction_costs, starting_cash=None) -> dict:
    """transaction_costs: list of per-fill slippage+impact costs (buy and sell)."""
    costs = pd.Series(transaction_costs, dtype=float)
    total = float(costs.sum()) if len(costs) else 0.0
    out = {
        "Total Transaction Costs": total,
        "Avg Transaction Cost per Trade": float(costs.mean()) if len(costs) else np.nan,
        "Num Fills": len(costs),
    }
    if starting_cash:
        out["Transaction Cost % of Starting Capital"] = total / starting_cash
    return out


def portfolio_value_series(equity: pd.Series) -> list:
    """Time series of portfolio value for reporting/plotting: [{date, value}, ...]."""
    return [
        {"date": idx.strftime("%Y-%m-%d"), "value": float(val)}
        for idx, val in equity.items()
    ]


def full_report(equity: pd.Series, returns: pd.Series, trade_pnls=None,
                 transaction_costs=None, starting_cash=None, fill_notionals=None) -> dict:
    trade_pnls = trade_pnls if trade_pnls is not None else []
    var95, cvar95 = var_cvar(returns)
    skew, kurt = skew_kurt(returns)
    report = {
        "CAGR": cagr(equity),
        "Annualized Vol": ann_vol(returns),
        "Sharpe": sharpe(returns),
        "Sortino": sortino(returns),
        "Calmar": calmar(equity, returns),
        "Max Drawdown": max_drawdown(equity),
        "Max DD Duration (days)": max_drawdown_duration(equity),
        "Win Rate": win_rate(trade_pnls),
        "Profit Factor": profit_factor(trade_pnls),
        "Average Win": avg_win(trade_pnls),
        "Average Loss": avg_loss(trade_pnls),
        "Risk-Reward Ratio": risk_reward_ratio(trade_pnls),
        "Expectancy": expectancy(trade_pnls),
        "Turnover": turnover(fill_notionals or [], equity),
        "Num Trades": len(trade_pnls),
        "VaR 95%": var95,
        "CVaR 95%": cvar95,
        "Tail Ratio": tail_ratio(returns),
        "Skew": skew,
        "Excess Kurtosis": kurt,
        "Total Return": equity.iloc[-1] / equity.iloc[0] - 1 if len(equity) else np.nan,
        "Ending Portfolio Value": float(equity.iloc[-1]) if len(equity) else np.nan,
        "Peak Portfolio Value": float(equity.max()) if len(equity) else np.nan,
    }
    if transaction_costs is not None:
        report.update(transaction_cost_summary(transaction_costs, starting_cash))
    return report
