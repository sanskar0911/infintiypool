"""Compatibility layer; all financial calculations delegated to IPM8."""
from pathlib import Path
import pandas as pd
from .engine.runner import run_stock_csv
from .engine.sf_model import SFConfig

def run_signal_file_backtest(file_input, config, output_dir=None):
    mode = getattr(config, "sizing_mode", "legacy")
    value = getattr(config, "sizing_value", None)
    if mode not in ("legacy", "pct_init", "pct_eq", "pct_cash"):
        raise ValueError("IPM8 supports percentage of available cash only; fixed sizing is unsupported.")
    if getattr(config, "allow_short_selling", False):
        raise ValueError("IPM8 is long-only.")
    cfg = SFConfig(initial_capital=config.initial_capital,
        allocation_pct=float(value)/100 if value is not None else config.position_size,
        risk_free_rate=config.risk_free_rate, slippage=config.slippage_bps/10000,
        buy_charge=(config.brokerage_bps*1.18+1.5)/10000,
        sell_charge=(config.brokerage_bps*1.18+10)/10000)
    r = run_stock_csv(file_input, cfg)
    if output_dir:
        r.save(output_dir)
    t = r.trades_log
    m = dict(r.metrics)
    aliases = {"Total Return %":"Total Return (%)", "CAGR %":"CAGR (%)",
        "Win Rate %":"Win Rate (%)", "Loss Rate %":"Loss Rate (%)",
        "Maximum Drawdown %":"Maximum Drawdown (%)", "Maximum Drawdown (INR)":"Maximum Drawdown (Rs)",
        "Profit Factor":"Profit Factor (Gross Profit / Gross Loss)",
        "Risk/Reward Ratio":"Risk/Reward Ratio (Avg Win / |Avg Loss|)",
        "Winning Trades":"Win Trades", "Losing Trades":"Loss Trades",
        "Expectancy Value (EV)":"Expectancy Value", "Calendar Days":"Trading Period (days)"}
    for k,v in aliases.items(): m[k]=m.get(v)
    m["Annual Volatility %"]=None
    m["Average Holding Period (Days)"]=t.DurationDays.mean() if len(t) else None
    m["Net Profit"]=m["Total P&L"]
    m["Total Return"]=m["Total Return %"]/100
    m["CAGR"]=m["CAGR %"]/100
    m["Max Drawdown %"]=m["Maximum Drawdown %"]
    m["Max Drawdown"]=m["Maximum Drawdown %"]/100
    m["Sizing Method"]="Percentage of available cash, inclusive of buy charges"
    m["Valuation Method"]="Realized-event equity"
    trades=t.rename(columns={"TradeNo":"trade_id","Symbol":"stock","EntryDate":"entry_date","ExitDate":"exit_date",
        "SignalEntryPrice":"entry_price","SignalExitPrice":"exit_price","ExecutionEntryPrice":"entry_fill_price",
        "ExecutionExitPrice":"exit_fill_price","Quantity":"quantity","BuyCharges":"buy_costs","SellCharges":"sell_costs",
        "BuyCashOutflow":"buy_debit","NetSellProceeds":"net_proceeds","PnL":"pnl","DurationDays":"duration_days",
        "CumulativePnL":"cumulative_profit_loss","RealizedEquityAfterExit":"equity",
        "CumulativeReturnOnInitialCapitalPct":"cumulative_return_pct"}).copy()
    trades["transaction_costs"]=trades.buy_costs+trades.sell_costs
    trades["gross_pnl"]=(trades.exit_price-trades.entry_price)*trades.quantity
    events=[]
    lookup={row.CsvRow:row for row in t.itertuples()}
    for e in r.cash_ledger.itertuples():
        x=lookup[e.CsvRow]; buy=e.Event=="BUY"
        price=x.ExecutionEntryPrice if buy else x.ExecutionExitPrice
        events.append({"Date":e.Date,"Symbol":e.Symbol,"BUY/SELL":"BUY" if buy else "SELL",
            "Type":"BUY" if buy else "SELL","Shares":x.Quantity,"Price":price,
            "Value":price*x.Quantity,"Transaction Cost":x.BuyCharges if buy else x.SellCharges,
            "Remaining Cash":e.Cash,"Realized PnL":e.PnL,"Net P&L":e.PnL})
    log=pd.DataFrame(events,columns=["Date","Symbol","BUY/SELL","Type","Shares","Price","Value","Transaction Cost","Remaining Cash","Realized PnL","Net P&L"]).set_index("Date")
    portfolio=r.equity_curve.rename("Portfolio Value").to_frame()
    portfolio.index.name="Date"
    return {"metrics":m,"trades_df":trades,"trade_log_df":log,"portfolio_df":portfolio,
            "approved_metrics":r.metrics,"approved_trades":t,"cash_ledger":r.cash_ledger,
            "skipped_trades":r.skipped_trades,"monthly_returns":r.monthly_returns,
            "drawdown_curve":r.drawdown_curve,"engine":"IPM8"}
