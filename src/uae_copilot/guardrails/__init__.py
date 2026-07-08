"""Post-generation guardrails: citation-trace faithfulness checking."""

from .checks import check_faithfulness

__all__ = ["check_faithfulness"]
