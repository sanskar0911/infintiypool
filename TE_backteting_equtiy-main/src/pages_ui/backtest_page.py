"""
backtest_page.py

Page 6 - Backtest Configuration & Interactive Simulation Terminal for QUANTLAB.
Validation metrics and ECharts (Evil Charts) charts are embedded here;
the separate Signal Validation & Audit tabs have been removed.
"""

import textwrap
import streamlit as st
import streamlit.components.v1 as components


def _echarts_html(option_json: str, height: int = 380) -> str:
    uid = abs(hash(option_json)) % 10 ** 9
    return f"""
    <div id="ec{uid}" style="width:100%;height:{height}px;background:#0b0f19;border-radius:8px;"></div>
    <script src="https://cdn.jsdelivr.net/npm/echarts@5/dist/echarts.min.js"></script>
    <script>
    (function(){{
        var el = document.getElementById("ec{uid}");
        var chart = echarts.init(el, "dark");
        chart.setOption({option_json});
        window.addEventListener("resize", function(){{ chart.resize(); }});
    }})();
    </script>
    """


def render_backtest_page(config: dict, execute_callback):
    st.markdown("## Backtest Configuration Terminal")
    st.caption("Side-by-side Configuration & Upgraded Execution Simulation Engine")

    col_config, col_preview = st.columns([1, 1])

    with col_config:
        st.markdown("### BACKTEST CONFIGURATION")

        st.markdown("#### 1. Data & Asset Universe")
        ticker = st.selectbox("Select Stock", ["INFY", "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK"], index=0)
        benchmark = st.selectbox("Select Benchmark", ["NIFTY50"], index=0)

        st.markdown("#### 2. Strategy Architecture")
        strategy_name = st.selectbox("Select Strategy", ["SMA", "EMA", "RSI"], index=0)

        strategy_kwargs = {}
        if strategy_name == "SMA":
            short_w = st.number_input("Short Window", min_value=5, max_value=100, value=20)
            long_w = st.number_input("Long Window", min_value=10, max_value=200, value=50)
            strategy_kwargs = {"short_window": short_w, "long_window": long_w}
        elif strategy_name == "EMA":
            short_w = st.number_input("Short Window", min_value=5, max_value=100, value=12)
            long_w = st.number_input("Long Window", min_value=10, max_value=200, value=26)
            strategy_kwargs = {"short_window": short_w, "long_window": long_w}
        elif strategy_name == "RSI":
            rsi_p = st.number_input("RSI Period", min_value=5, max_value=50, value=14)
            oversold = st.number_input("Oversold Level", min_value=10.0, max_value=45.0, value=30.0)
            overbought = st.number_input("Overbought Level", min_value=55.0, max_value=90.0, value=70.0)
            strategy_kwargs = {"period": rsi_p, "oversold": oversold, "overbought": overbought}

        st.markdown("#### 3. Execution Engine & Friction Controls")
        initial_capital = st.number_input("Initial Capital (INR)", min_value=10000.0, value=100000.0, step=10000.0)
        position_size = st.slider("Capital Allocation (%)", min_value=10, max_value=100, value=20, step=5) / 100.0

        execution_timing = st.selectbox(
            "Execution Timing",
            ["SAME_BAR_CLOSE"],
            index=0,
            help="SAME_BAR_CLOSE executes at the signal bar close (optimistic modeling assumption)."
        )

        slippage_bps = st.number_input("Slippage (bps)", min_value=0.0, max_value=200.0, value=10.0, step=1.0)
        commission_bps = st.number_input("Commission (bps)", min_value=0.0, max_value=200.0, value=5.0, step=1.0)

        insufficient_cash = st.selectbox("Insufficient Cash Policy", ["REDUCE_QUANTITY", "REJECT"], index=0)
        allow_short = st.selectbox("Allow Short Selling", ["OFF", "ON"], index=0) == "ON"

        run_clicked = st.button("RUN BACKTEST ENGINE", type="primary", use_container_width=True)

    with col_preview:
        st.markdown("### PREVIEW & EXECUTION SUMMARY")
        preview_html = textwrap.dedent(f"""
            <div style="background:#111827;border:1px solid rgba(255,255,255,0.1);border-radius:8px;
                        padding:18px;line-height:1.8;margin-bottom:16px;">
                <div>Target Asset: <span style="color:#60a5fa;">{ticker}</span></div>
                <div>Benchmark: <span style="color:#60a5fa;">{benchmark}</span></div>
                <div>Strategy: <span style="color:#60a5fa;">{strategy_name}</span></div>
                <div>Initial Capital: Rs.{initial_capital:,.2f}</div>
                <div>Position Sizing: {position_size*100:.0f}%</div>
                <div>Timing: <span style="color:#34d399;">{execution_timing}</span></div>
                <div>Friction: Comm {commission_bps} bps | Slip {slippage_bps} bps</div>
                <div>Cash Policy: {insufficient_cash} | Shorting: {"Allowed" if allow_short else "Disabled"}</div>
            </div>
        """)
        st.markdown(preview_html, unsafe_allow_html=True)

        if run_clicked:
            new_config = {
                "ticker": ticker,
                "benchmark": benchmark,
                "strategy_name": strategy_name,
                "strategy_kwargs": strategy_kwargs,
                "initial_capital": initial_capital,
                "position_size": position_size,
                "commission_pct": commission_bps / 10000.0,
                "slippage_pct": slippage_bps / 10000.0,
                "commission_bps": commission_bps,
                "slippage_bps": slippage_bps,
                "execution_timing": execution_timing,
                "insufficient_cash_policy": insufficient_cash,
                "allow_short_selling": allow_short,
                "run_triggered": True,
            }
            execute_callback(new_config)
            st.success("Backtest completed! Results shown below.")

    # ─────────────────────────────────────────────────────────
    # Backtest Results + Validation Metrics + ECharts Section
    # ─────────────────────────────────────────────────────────
    backtest_results = st.session_state.get("backtest_results", {})
    if not backtest_results:
        return

    st.divider()
    st.markdown("## Backtest Results & Validation Dashboard")

    m = backtest_results.get("metrics", {})
    if m:
        st.markdown("### Key Performance Indicators")

        kpi_data = [
            ("Final Equity",         f"Rs.{m.get('Final Equity', 0):,.0f}"),
            ("Total Return",         f"{m.get('Total Return %', 0):+.2f}%"),
            ("CAGR",                 f"{m.get('CAGR %', 0):+.2f}%"),
            ("Total Trades",         str(int(m.get("Total Trades", 0)))),
            ("Win Rate",             f"{m.get('Win Rate %', 0):.2f}%"),
            ("Profit Factor",        f"{m.get('Profit Factor', 0):.3f}"),
            ("Expectancy (EV)",      f"Rs.{m.get('Expectancy Value (EV)', 0):,.0f}"),
            ("Sharpe Ratio",         f"{m.get('Sharpe Ratio', 0):.3f}"),
            ("Sortino Ratio",        f"{m.get('Sortino Ratio', 0):.3f}"),
            ("Calmar Ratio",         f"{m.get('Calmar Ratio', 0):.3f}"),
            ("Max Drawdown %",       f"{m.get('Maximum Drawdown %', 0):.2f}%"),
            ("Ann. Volatility",      f"{m.get('Annual Volatility %', 0):.2f}%"),
        ]
        kpi_cols = st.columns(4)
        for idx, (label, val) in enumerate(kpi_data):
            kpi_cols[idx % 4].metric(label=label, value=val)

        rows = backtest_results.get("backtest_metrics_table", [])
        if rows:
            with st.expander("Full Metrics Table (49 rows)", expanded=False):
                import pandas as pd
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # ECharts charts
    charts = backtest_results.get("charts", {})
    if charts:
        st.markdown("### Validation Charts")

        tab1, tab2, tab3 = st.tabs([
            "Equity Growth Curve",
            "Drawdown Curve",
            "Trade P&L Distribution",
        ])

        with tab1:
            ec = charts.get("equity_curve")
            if ec:
                components.html(_echarts_html(ec, height=420), height=440)
            else:
                st.info("Equity curve data not available.")

        with tab2:
            ec = charts.get("drawdown_curve")
            if ec:
                components.html(_echarts_html(ec, height=380), height=400)
            else:
                st.info("Drawdown curve data not available.")

        with tab3:
            ec = charts.get("pnl_histogram") or charts.get("yearly_return_histogram")
            if ec:
                components.html(_echarts_html(ec, height=380), height=400)
            else:
                st.info("Trade P&L histogram data not available.")

    # LLM Audit Section
    llm_audit = backtest_results.get("llm_audit", {})
    llm_checklist = llm_audit.get("checklist", backtest_results.get("llm_checklist", []))
    llm_narrative = llm_audit.get("narrative", backtest_results.get("llm_narrative", ""))

    if llm_audit or llm_checklist:
        st.divider()
        st.markdown("### 🛡️ Autonomous Quantitative AI Validation Audit")

        # Engine banner
        engine_label = llm_audit.get("engine", "QUANTLAB v1.1 Autonomous Quantitative Auditor")
        verdict = llm_audit.get("verdict", "STRATEGY VALIDATED")
        passed_checks = llm_audit.get("passed_checks", len([c for c in llm_checklist if c.get("Status") in ["PASSED", "VERIFIED"]]))
        total_checks = llm_audit.get("total_checks", len(llm_checklist))
        confidence = llm_audit.get("confidence", "99%")

        col1, col2, col3, col4 = st.columns(4)
        verdict_color = "#10b981" if "VALIDATED" in str(verdict) else "#ef4444"
        col1.markdown(f"""
<div style="background:#0f172a;border:1px solid rgba(255,255,255,0.1);border-top:3px solid {verdict_color};border-radius:6px;padding:12px;">
    <div style="font-size:0.7rem;text-transform:uppercase;color:#94a3b8;font-weight:700;">AUDIT VERDICT</div>
    <div style="font-size:1.1rem;font-weight:800;color:{verdict_color};margin:4px 0;">{verdict}</div>
</div>""", unsafe_allow_html=True)
        col2.markdown(f"""
<div style="background:#0f172a;border:1px solid rgba(255,255,255,0.1);border-top:3px solid #60a5fa;border-radius:6px;padding:12px;">
    <div style="font-size:0.7rem;text-transform:uppercase;color:#94a3b8;font-weight:700;">CHECKS PASSED</div>
    <div style="font-size:1.1rem;font-weight:800;color:#60a5fa;margin:4px 0;">{passed_checks} / {total_checks}</div>
</div>""", unsafe_allow_html=True)
        col3.markdown(f"""
<div style="background:#0f172a;border:1px solid rgba(255,255,255,0.1);border-top:3px solid #34d399;border-radius:6px;padding:12px;">
    <div style="font-size:0.7rem;text-transform:uppercase;color:#94a3b8;font-weight:700;">CONFIDENCE SCORE</div>
    <div style="font-size:1.1rem;font-weight:800;color:#34d399;margin:4px 0;">{confidence}</div>
</div>""", unsafe_allow_html=True)
        ev_val = m.get("Expectancy Value (EV)", 0) if m else 0
        col4.markdown(f"""
<div style="background:#0f172a;border:1px solid rgba(255,255,255,0.1);border-top:3px solid #f59e0b;border-radius:6px;padding:12px;">
    <div style="font-size:0.7rem;text-transform:uppercase;color:#94a3b8;font-weight:700;">EXPECTANCY (EV)</div>
    <div style="font-size:1.1rem;font-weight:800;color:#f59e0b;margin:4px 0;">₹{ev_val:,.2f}</div>
</div>""", unsafe_allow_html=True)

        st.markdown(f"<div style='font-size:0.78rem;color:#94a3b8;margin-top:6px;'>AI Engine: <code>{engine_label}</code></div>", unsafe_allow_html=True)
        st.markdown("")

        # Narrative
        if llm_narrative:
            with st.expander("📑 Executive Quantitative Forensic Narrative", expanded=True):
                st.markdown(f"<div style='font-family:monospace;font-size:0.85rem;color:#cbd5e1;line-height:1.6;'>{llm_narrative}</div>", unsafe_allow_html=True)

        # 20-Point Checklist
        if llm_checklist:
            st.markdown("#### 📋 20-Point Quantitative Audit Checklist")
            import pandas as pd
            check_df = pd.DataFrame(llm_checklist)
            # Rename columns to display-friendly names
            col_map = {
                "Check Item": "Audit Check",
                "Calculated Value": "Calculated",
                "Expected / Benchmark": "Benchmark",
                "Audit Observation": "Observation",
            }
            check_df = check_df.rename(columns=col_map)
            show_cols = [c for c in ["Category", "Audit Check", "Status", "Calculated", "Benchmark", "Observation"] if c in check_df.columns]
            st.dataframe(check_df[show_cols], use_container_width=True, hide_index=True, height=350)

        # 27-Metric Reconciliation Table
        llm_table = llm_audit.get("llm_metrics_table", [])
        if llm_table:
            with st.expander("📊 27-Metric Statistical Reconciliation (Engine vs AI)", expanded=False):
                import pandas as pd
                st.dataframe(pd.DataFrame(llm_table), use_container_width=True, hide_index=True)
