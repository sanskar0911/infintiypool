
"""
REST API for ready-made and custom strategies.
Compatible with Python's BaseHTTPRequestHandler.
"""

import json
import math
import traceback
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from strategy_builder.service import StrategyBuilderService
from strategy_builder.storage import StrategyStorage
from strategy_builder.composer import StrategyComposer
from strategy_builder.registry import StrategyRegistry
from strategy_builder.indicators import IndicatorEngine

from strategy_builder.schema import (
    StrategyConfig,
    SUPPORTED_OPERATORS,
    SUPPORTED_PRICE_FIELDS,
    SUPPORTED_SIZING_MODES
)


PREFIX = "/api/strategy-builder"

MAX_BODY_SIZE = 2 * 1024 * 1024


def json_safe(value):

    if isinstance(value, pd.DataFrame):

        return json_safe(
            value.reset_index().to_dict(
                orient="records"
            )
        )

    if isinstance(value, pd.Series):
        return json_safe(value.to_dict())

    if isinstance(value, dict):
        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_safe(v) for v in value]

    if value is pd.NA or value is pd.NaT:
        return None

    if isinstance(value, np.generic):
        return json_safe(value.item())

    if isinstance(value, float):
        return value if math.isfinite(value) else None

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if isinstance(value, Path):
        return str(value)

    return value


def send_json(handler, status_code, data):

    body = json.dumps(
        json_safe(data),
        allow_nan=False,
        default=str
    ).encode("utf-8")

    handler.send_response(status_code)

    handler.send_header(
        "Content-Type",
        "application/json; charset=utf-8"
    )

    handler.send_header(
        "Content-Length",
        str(len(body))
    )

    handler.end_headers()

    handler.wfile.write(body)


def read_payload(handler):

    length = int(
        handler.headers.get("Content-Length", 0)
    )

    if length < 0 or length > MAX_BODY_SIZE:
        raise ValueError("Invalid request body size")

    if length == 0:
        return {}

    payload = json.loads(
        handler.rfile.read(length).decode("utf-8")
    )

    if not isinstance(payload, dict):
        raise ValueError(
            "Request body must be a JSON object"
        )

    return payload


def resolve_config(payload):

    sources = [
        key for key in (
            "strategy_id",
            "template_id",
            "config"
        )
        if key in payload
    ]

    if len(sources) != 1:

        raise ValueError(
            "Provide exactly one of strategy_id, "
            "template_id or config"
        )

    if "strategy_id" in payload:

        return StrategyStorage.load_config(
            payload["strategy_id"]
        )

    if "template_id" in payload:

        if "updates" in payload:

            return StrategyComposer.customize_template(
                payload["template_id"],
                payload["updates"]
            )

        return StrategyRegistry.get_template(
            payload["template_id"]
        )

    return StrategyComposer.validate(
        StrategyConfig.from_dict(
            payload["config"]
        )
    )


def indicator_metadata():

    indicators = []

    for name, defaults in (
        IndicatorEngine.DEFAULT_PARAMS.items()
    ):

        if name == "MACD":

            outputs = [
                "line",
                "signal",
                "histogram"
            ]

        elif name == "BBANDS":

            outputs = [
                "upper",
                "middle",
                "lower"
            ]

        else:
            outputs = ["value"]

        indicators.append({

            "type": name,

            "default_params": defaults,

            "outputs": outputs,

            "supported_sources": (
                ["Close"]
                if name in {"ATR", "VWAP"}
                else sorted(SUPPORTED_PRICE_FIELDS)
            )
        })

    return {
        "indicators": indicators,

        "operators": sorted(
            SUPPORTED_OPERATORS
        ),

        "price_fields": sorted(
            SUPPORTED_PRICE_FIELDS
        ),

        "sizing_modes": sorted(
            SUPPORTED_SIZING_MODES
        ),

        "condition_logic": ["AND", "OR"],

        "execution_modes": [
            "next_open",
            "close"
        ],

        "directions": ["long"]
    }


def dispatch(method, path, payload):

    service = StrategyBuilderService

    if method == "GET":

        if path == "/templates":

            return 200, {
                "status": "SUCCESS",
                "templates": service.list_templates()
            }

        if path == "/indicators":

            return 200, {
                "status": "SUCCESS",
                **indicator_metadata()
            }

        if path == "/strategies":

            return 200, {
                "status": "SUCCESS",
                "strategies": (
                    StrategyStorage.list_strategies()
                )
            }

        if path.startswith("/strategies/"):

            strategy_id = path.split("/")[-1]

            return 200, {
                "status": "SUCCESS",
                "strategy": StrategyStorage.get(
                    strategy_id
                )
            }

    if method == "POST":

        if path == "/validate":

            result = StrategyComposer.validate_payload(
                payload.get("config", payload)
            )

            return (
                200 if result["valid"] else 400,
                result
            )

        if path == "/customize":

            config = service.customize_template(
                payload["template_id"],
                payload.get("updates", {})
            )

            return 200, {
                "status": "SUCCESS",
                "config": config.to_dict()
            }

        if path == "/preview":

            config = resolve_config(payload)

            result = service.preview(
                symbol=payload["symbol"],
                config=config
            )

            return 200, {
                "status": "SUCCESS",
                "preview": result
            }

        if path == "/generate":

            config = resolve_config(payload)

            result = service.generate_signals(
                symbols=payload["symbols"],
                config=config,
                start_date=payload.get("start_date"),
                end_date=payload.get("end_date")
            )

            files = service.export_signals(result)

            return 200, {
                **result,
                "files": files
            }

        if path == "/backtest":

            config = resolve_config(payload)

            result = service.run_backtest(

                symbols=payload["symbols"],

                config=config,

                start_date=payload.get("start_date"),

                end_date=payload.get("end_date"),

                initial_capital=payload.get(
                    "initial_capital", 10000000
                ),

                risk_free_rate=payload.get(
                    "risk_free_rate", 0.06
                ),

                slippage_bps=payload.get(
                    "slippage_bps", 5
                ),

                brokerage_bps=payload.get(
                    "brokerage_bps", 3
                )
            )

            result["metric_validation"] = {
                "trade_accounting": "INTEGRATION_TESTED",
                "time_series_metrics": "PROVISIONAL",
                "valuation_frequency": "TRADE_EVENT_DATES",
                "active_trades_included": False
            }

            return 200, result

        if path == "/strategies":

            config = resolve_config(payload)

            record = StrategyStorage.save(config)

            return 201, {
                "status": "SUCCESS",
                "strategy": record
            }

    if method == "PUT":

        if path.startswith("/strategies/"):

            strategy_id = path.split("/")[-1]

            record = StrategyStorage.update(
                strategy_id,
                payload.get("updates", payload)
            )

            return 200, {
                "status": "SUCCESS",
                "strategy": record
            }

    if method == "DELETE":

        if path.startswith("/strategies/"):

            strategy_id = path.split("/")[-1]

            return 200, StrategyStorage.delete(
                strategy_id
            )

    return 404, {
        "status": "ERROR",
        "message": "Strategy Builder endpoint not found"
    }


def handle_strategy_builder_request(handler, method):

    path = urlparse(handler.path).path.rstrip("/")

    if not (
        path == PREFIX
        or path.startswith(PREFIX + "/")
    ):
        return False

    route = path[len(PREFIX):]

    try:

        payload = (
            read_payload(handler)
            if method in {"POST", "PUT"}
            else {}
        )

        status_code, result = dispatch(
            method,
            route,
            payload
        )

    except FileNotFoundError as error:

        status_code = 404

        result = {
            "status": "ERROR",
            "message": str(error)
        }

    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError
    ) as error:

        status_code = 400

        result = {
            "status": "ERROR",
            "message": str(error)
        }

    except Exception:

        traceback.print_exc()

        status_code = 500

        result = {
            "status": "ERROR",
            "message": "Internal Strategy Builder error"
        }

    send_json(
        handler,
        status_code,
        result
    )

    return True
