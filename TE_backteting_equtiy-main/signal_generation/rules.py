import math

def validate_rules(entry_conditions=None, trade_rules=None):
    rules = trade_rules or {}
    if not isinstance(rules, dict) or not isinstance(entry_conditions or [], list):
        raise ValueError("Invalid rule configuration")
    if rules.get("entry_price", "next_open") not in ("next_open", "close"):
        raise ValueError("Invalid entry price convention")
    mode = rules.get("sizing_mode", "legacy")
    if mode not in ("legacy", "pct_eq", "pct_init", "pct_cash"):
        raise ValueError("IPM8 supports percentage of available cash only (pct_cash)")
    for key in ("sizing_value", "stop_loss_pct", "target_pct", "max_hold_days"):
        if rules.get(key) is not None:
            value = float(rules[key])
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be positive and finite")
            if (key == "max_hold_days" or (key == "sizing_value" and mode == "fixed_qty")) and not value.is_integer():
                raise ValueError(f"{key} must be a whole number")
            if key == "sizing_value" and mode.startswith("pct_") and value > 100:
                raise ValueError("Allocation cannot exceed 100%")
            if key == "stop_loss_pct" and value >= 100:
                raise ValueError("Stop loss must be below 100%")
    for r in entry_conditions or []:
        if r.get("id") not in ("chg","h52","l52","vol","rsi","macd","sma50","sma200","x50200") or r.get("op") not in (">","<","b"):
            raise ValueError("Unknown entry condition")
        a = float(r["v1"])
        if not math.isfinite(a):
            raise ValueError("Invalid entry threshold")
        if r["op"] == "b":
            b = float(r["v2"])
            if not math.isfinite(b) or b < a:
                raise ValueError("Invalid between range")
