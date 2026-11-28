"""Model-level checks for per-fold sheet scores and purpose-swap gating."""
import sys

sys.path.insert(0, "/workspace/backend")

from domain.demo_cards import portfolios
from domain.quality_model import (
    CUTOFF,
    SWAP_EXCHANGE_CUTOFF,
    purpose_swap_eligibility,
    reference_digest,
    run_model,
    usable_archive,
)

archive = [card.model_dump() for card in portfolios()]
pair = [
    # Measurements mirror the ALGA-1129 demo pair in domain/seed.py.
    {"side": "retained", "scan_dpi": 450, "background": "neutral", "edge_clearance_mm": 13.5,
     "fold_pct": 2.4, "reflection_pct": 1.8, "label_visible": True},
    {"side": "exchange", "scan_dpi": 450, "background": "neutral", "edge_clearance_mm": 7.8,
     "fold_pct": 8.0, "reflection_pct": 7.5, "label_visible": True},
]

scores, evidence = run_model(archive, pair)
assert set(scores) == {"retained", "exchange"}, scores
assert len(evidence["fold_sheets"]) == 3, evidence["fold_sheets"]
for fold in evidence["fold_sheets"]:
    assert set(fold["sheets"]) == {"retained", "exchange"}, fold
    assert fold["left_out"] and "balanced_accuracy" in fold
assert evidence["purpose_swap"]["retained_floor"] == CUTOFF
assert evidence["purpose_swap"]["exchange_floor"] == SWAP_EXCHANGE_CUTOFF
assert evidence["purpose_swap"]["full_fit_retained"] == scores["retained"]
assert evidence["purpose_swap"]["full_fit_exchange"] == scores["exchange"]
# The demo pair clears the ordinary visa line and is swap-eligible: the
# retained side wins every held-out fold and both full-sample floors pass.
assert min(scores.values()) >= CUTOFF
assert evidence["purpose_swap"]["eligible"] is True

# Stored digest must be reproducible from the same cards (backfill precondition).
usable = usable_archive(archive)
assert reference_digest(usable) == evidence["reference_sha256"]
# Rerunning the model is deterministic at fixed seed and yields the same evidence.
scores_2, evidence_2 = run_model(archive, pair)
assert scores_2 == scores
assert evidence_2["reference_sha256"] == evidence["reference_sha256"]
assert evidence_2["fold_sheets"] == evidence["fold_sheets"]

# Eligibility unit cases.
base_folds = [
    {"sheets": {"retained": 0.9, "exchange": 0.8}},
    {"sheets": {"retained": 0.85, "exchange": 0.7}},
    {"sheets": {"retained": 0.8, "exchange": 0.65}},
]
ok = purpose_swap_eligibility({"retained": 0.9, "exchange": 0.7}, base_folds)
assert ok["eligible"] is True and ok["retained_higher_in_each_fold"] is True

# One fold ranks the exchange copy higher -> swap refused regardless of floors.
flipped = [dict(fold, sheets=dict(fold["sheets"])) for fold in base_folds]
flipped[1]["sheets"] = {"retained": 0.6, "exchange": 0.9}
assert purpose_swap_eligibility({"retained": 0.9, "exchange": 0.7}, flipped)["eligible"] is False

# Full-sample retained side below the original exchange line 0.72 -> refused.
assert purpose_swap_eligibility({"retained": 0.71, "exchange": 0.7}, base_folds)["eligible"] is False
# Full-sample former copy below the 0.60 swap floor -> refused.
assert purpose_swap_eligibility({"retained": 0.9, "exchange": 0.59}, base_folds)["eligible"] is False
# Exactly on both floors passes.
boundary = purpose_swap_eligibility({"retained": 0.72, "exchange": 0.60}, base_folds)
assert boundary["eligible"] is True

# Tampering with one reference card changes the digest, so a backfill would be rejected.
tampered = [dict(row) for row in usable]
tampered[0] = {**tampered[0], "fold_pct": tampered[0]["fold_pct"] + 0.1}
assert reference_digest(tampered) != evidence["reference_sha256"]

print("demo pair scores:", scores)
print("swap eligibility:", evidence["purpose_swap"])
print("fold sheets:", evidence["fold_sheets"])
print("ALL MODEL CHECKS PASSED")
