"""
llm package for QUANTLAB.
Contains strategy analysis, prompt templates, and the authoritative Quantitative LLM Validator.
"""

from .analyzer import LLMStrategyAnalyzer
from .llm_validator import QuantitativeLLMValidator, run_llm_validation_audit, fmt_inr

__all__ = [
    "LLMStrategyAnalyzer",
    "QuantitativeLLMValidator",
    "run_llm_validation_audit",
    "fmt_inr"
]

