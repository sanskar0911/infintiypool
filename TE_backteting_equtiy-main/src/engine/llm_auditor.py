"""
llm_auditor.py

LLM Quantitative Validation & Audit bridge for QUANTLAB v1.1.
Delegates to the authoritative implementation in src/llm/llm_validator.py.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import pandas as pd

# Import from authoritative llm package
SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from llm.llm_validator import QuantitativeLLMValidator, run_llm_validation_audit, fmt_inr


def run_quantitative_llm_audit(
    metrics: Dict[str, Any],
    trade_log_df: pd.DataFrame,
    portfolio_df: Optional[pd.DataFrame] = None,
    initial_capital: float = 10000000.0,
    model_name: str = "GPT-4o-mini / Gemini-1.5",
    source_file_name: str = "signalsmain2.py.csv",
    out_dir: Optional[Path] = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Execute rigorous mathematical verification and forensic quantitative checks.
    Uses the authoritative validator implementation from src/llm/llm_validator.py.

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, Any]]
        (audit_table_df, summary_dict)
    """
    validator = QuantitativeLLMValidator(
        risk_free_rate=0.06,
        model_name=model_name
    )
    result = validator.run_audit(
        trades=trade_log_df,
        metrics=metrics,
        initial_capital=initial_capital,
        source_file_name=source_file_name,
        out_dir=out_dir
    )
    audit_df = pd.DataFrame(result["checklist"])
    return audit_df, result["summary"]
