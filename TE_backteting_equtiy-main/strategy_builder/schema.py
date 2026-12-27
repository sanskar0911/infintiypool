
"""
Unified strategy configuration and validation.
Supports ready-made and user-defined equity strategies.
"""

from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional
import math
import re

from strategy_builder.extended_indicators import NEW_INDICATORS


SUPPORTED_INDICATORS = {
    # Existing indicators
    "SMA",
    "EMA",
    "RSI",
    "MACD",
    "BBANDS",
    "ATR",
    "VWAP",

    # Additional indicators
    "SUPERTREND",
    "STOCH",
    "ROC",
    "ZSCORE",
    "DONCHIAN",
    "RVOL",
    "PRICE_RANGE"
} | set(NEW_INDICATORS)

SUPPORTED_OPERATORS = {
    ">", "<", ">=", "<=", "==", "!=",
    "crosses_above", "crosses_below"
}

SUPPORTED_PRICE_FIELDS = {
    "Open", "High", "Low", "Close",
    "Adj Close", "Volume"
}

# IPM8 sizes whole shares using a percentage of available cash, inclusive of charges.
SUPPORTED_SIZING_MODES = {"pct_cash"}
LEGACY_SIZING_ALIASES = {"pct_init", "pct_eq", "legacy"}


def validate_number(name, value, maximum=None, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")

    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")

    if maximum is not None and value > maximum:
        raise ValueError(f"{name} cannot exceed {maximum}")

    if integer and int(value) != value:
        raise ValueError(f"{name} must be a whole number")


@dataclass
class IndicatorConfig:
    id: str
    type: str
    params: Dict[str, Any] = field(default_factory=dict)
    source: str = "Close"

    def validate(self):
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.id):
            raise ValueError(f"Invalid indicator ID: {self.id}")

        self.type = self.type.upper()

        if self.type not in SUPPORTED_INDICATORS:
            raise ValueError(f"Unsupported indicator: {self.type}")

        if self.source not in SUPPORTED_PRICE_FIELDS:
            raise ValueError(f"Invalid source: {self.source}")

        if not isinstance(self.params, dict):
            raise ValueError("Indicator params must be a dictionary")

        for key, value in self.params.items():
            validate_number(
                key,
                value,
                integer=key in {
                    "period",
                    "fast",
                    "slow",
                    "signal",
                    "k_period",
                    "d_period",
                    "atr_period"
                }
            )

        if self.type in NEW_INDICATORS:
            if self.source != "Close":
                raise ValueError(f"{self.type} uses fixed OHLCV fields")
            if self.type == "CHOP" and self.params.get("period", 14) < 2:
                raise ValueError("CHOP period must be at least 2")
            for key, value in self.params.items():
                if key in {"period", "atr_period"} and value > 100000:
                    raise ValueError("Indicator period is too large")

        if self.type == "MACD":
            fast = self.params.get("fast", 12)
            slow = self.params.get("slow", 26)

            if fast >= slow:
                raise ValueError("MACD fast period must be below slow period")


@dataclass
class Operand:
    type: str
    value: Any

    def validate(self, indicator_ids):
        if self.type == "indicator":
            if not isinstance(self.value, str):
                raise ValueError("Invalid indicator reference")

            indicator_id = self.value.split(".")[0]

            if indicator_id not in indicator_ids:
                raise ValueError(
                    f"Unknown indicator: {self.value}"
                )

        elif self.type == "price":
            if self.value not in SUPPORTED_PRICE_FIELDS:
                raise ValueError(f"Unknown price field: {self.value}")

        elif self.type == "constant":
            if (
                isinstance(self.value, bool)
                or not isinstance(self.value, (int, float))
                or not math.isfinite(self.value)
            ):
                raise ValueError("Constant must be a finite number")

        else:
            raise ValueError(f"Invalid operand type: {self.type}")


@dataclass
class Condition:
    left: Operand
    operator: str
    right: Operand

    def validate(self, indicator_ids):
        if self.operator not in SUPPORTED_OPERATORS:
            raise ValueError(f"Unsupported operator: {self.operator}")

        self.left.validate(indicator_ids)
        self.right.validate(indicator_ids)

        if (
            self.left.type == "constant"
            and self.right.type == "constant"
        ):
            raise ValueError("At least one operand must use market data")


@dataclass
class ConditionGroup:
    logic: str = "AND"
    conditions: List[Condition] = field(default_factory=list)

    def validate(self, indicator_ids):
        self.logic = self.logic.upper()

        if self.logic not in {"AND", "OR"}:
            raise ValueError("Logic must be AND or OR")

        if not self.conditions:
            raise ValueError("Condition group cannot be empty")

        for condition in self.conditions:
            condition.validate(indicator_ids)


@dataclass
class TradeRules:
    entry_price: str = "next_open"
    exit_price: str = "next_open"

    stop_loss_pct: Optional[float] = None
    target_pct: Optional[float] = None
    max_hold_days: Optional[int] = None

    sizing_mode: str = "pct_cash"
    sizing_value: float = 5.0

    def validate(self):
        if self.entry_price not in {"next_open", "close"}:
            raise ValueError("Invalid entry execution mode")

        if self.exit_price not in {"next_open", "close"}:
            raise ValueError("Invalid exit execution mode")

        # Existing saved configurations used these labels despite IPM8 using cash.
        if self.sizing_mode in LEGACY_SIZING_ALIASES:
            self.sizing_mode = "pct_cash"
        if self.sizing_mode not in SUPPORTED_SIZING_MODES:
            raise ValueError("IPM8 supports percentage of available cash only (pct_cash)")

        validate_number(
            "sizing_value",
            self.sizing_value,
            maximum=100
        )

        if self.stop_loss_pct is not None:
            validate_number("stop_loss_pct", self.stop_loss_pct)

            if self.stop_loss_pct >= 100:
                raise ValueError("Stop loss must be below 100%")

        if self.target_pct is not None:
            validate_number("target_pct", self.target_pct)

        if self.max_hold_days is not None:
            validate_number(
                "max_hold_days",
                self.max_hold_days,
                integer=True
            )


@dataclass
class StrategyConfig:
    name: str
    entry: ConditionGroup
    exit: ConditionGroup

    description: str = ""
    strategy_type: str = "custom"
    indicators: List[IndicatorConfig] = field(default_factory=list)
    trade_rules: TradeRules = field(default_factory=TradeRules)
    direction: str = "long"
    version: str = "1.0"
    source_template_id: Optional[str] = None

    def validate(self):
        if not self.name.strip():
            raise ValueError("Strategy name cannot be empty")

        if self.strategy_type not in {"template", "custom"}:
            raise ValueError("Invalid strategy type")

        if self.direction != "long":
            raise ValueError("Only long positions are supported")
        if self.source_template_id is not None and (
            not isinstance(self.source_template_id, str)
            or not re.fullmatch(r"[A-Z][A-Z0-9_]*", self.source_template_id)
        ):
            raise ValueError("Invalid source template ID")

        indicator_ids = set()

        for indicator in self.indicators:
            indicator.validate()

            if indicator.id in indicator_ids:
                raise ValueError(
                    f"Duplicate indicator ID: {indicator.id}"
                )

            indicator_ids.add(indicator.id)

        self.entry.validate(indicator_ids)
        self.exit.validate(indicator_ids)
        self.trade_rules.validate()

        return self

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        def parse_group(group):
            return ConditionGroup(
                logic=group.get("logic", "AND"),
                conditions=[
                    Condition(
                        left=Operand(**condition["left"]),
                        operator=condition["operator"],
                        right=Operand(**condition["right"])
                    )
                    for condition in group.get("conditions", [])
                ]
            )

        config = cls(
            name=data["name"],
            description=data.get("description", ""),
            strategy_type=data.get("strategy_type", "custom"),
            indicators=[
                IndicatorConfig(**indicator)
                for indicator in data.get("indicators", [])
            ],
            entry=parse_group(data["entry"]),
            exit=parse_group(data["exit"]),
            trade_rules=TradeRules(**data.get("trade_rules", {})),
            direction=data.get("direction", "long"),
            version=data.get("version", "1.0"),
            source_template_id=data.get("source_template_id")
        )

        return config.validate()
