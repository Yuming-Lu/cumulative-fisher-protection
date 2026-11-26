"""Cumulative Fisher Protection (CFP): preserve selected capabilities of a model during post-training by
correcting, after every optimizer update, the displacement accumulated from the initial model along
directions to which those capabilities are sensitive."""
from .correction import DiagonalCFP
from .fisher import (anchor_from_ids, collect_scores, estimate_diag_fisher, fisher_stats, load_anchors, load_fisher,
                     response_logprob, save_fisher, tokenize_anchor)
from .lowrank import LowRankCFP
from .penalty import add_fisher_penalty_grad_
from .posthoc import cfp_retract, measured_ratio, min_ratio, remaining_ratio, solve_strength, uniform_retract

__version__ = "0.1.0"

__all__ = [
    "DiagonalCFP", "LowRankCFP", "add_fisher_penalty_grad_",
    "anchor_from_ids", "tokenize_anchor", "load_anchors", "response_logprob", "estimate_diag_fisher",
    "collect_scores", "save_fisher", "load_fisher", "fisher_stats",
    "remaining_ratio", "min_ratio", "solve_strength", "cfp_retract", "uniform_retract", "measured_ratio",
]
