"""Rank archival scan features by mutual information and train a naive Bayes model."""
from collections import defaultdict
import hashlib
import json

import numpy as np
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import GaussianNB

from core.errors import DomainError
from domain.measurements import DISCRETE_FEATURES, FEATURE_NAMES, encode

CUTOFF = 0.72
MIN_VALIDATION = 0.75
# A purpose swap lets the former exchange copy stay in the building, so it
# clears against a lower floor, while the retained sheet still leaves behind
# a partner that must beat the original exchange threshold.
SWAP_EXCHANGE_CUTOFF = 0.60
SELECTED = 4
RANDOM_SEED = 27


def fit(inputs, targets):
    scores = mutual_info_classif(inputs, targets, discrete_features=DISCRETE_FEATURES,
                                 random_state=RANDOM_SEED, n_neighbors=3)
    chosen = sorted(range(len(scores)), key=lambda idx: (-scores[idx], idx))[:SELECTED]
    return GaussianNB().fit(inputs[:, chosen], targets), chosen, scores


def _sheet_probabilities(fitted, chosen, pair):
    probabilities = {}
    for row in pair:
        vector = np.array(encode(row))
        probabilities[row["side"]] = round(
            float(fitted.predict_proba(vector[chosen][None, :])[0, 1]), 5)
    return probabilities


def purpose_swap_eligibility(scores_by_side, fold_sheets):
    """A swap needs every held-out fold to rank retention ahead of exchange,
    then the full-sample fit must keep the retained side over the original
    exchange line and the former copy over the lower 0.60 floor."""
    retained_higher_in_each_fold = all(
        fold["sheets"]["retained"] > fold["sheets"]["exchange"] for fold in fold_sheets
    )
    full_fit_floors = (
        scores_by_side["retained"] >= CUTOFF
        and scores_by_side["exchange"] >= SWAP_EXCHANGE_CUTOFF
    )
    return {
        "eligible": bool(retained_higher_in_each_fold and full_fit_floors),
        "retained_higher_in_each_fold": bool(retained_higher_in_each_fold),
        "retained_floor": CUTOFF,
        "exchange_floor": SWAP_EXCHANGE_CUTOFF,
        "full_fit_retained": scores_by_side["retained"],
        "full_fit_exchange": scores_by_side["exchange"],
    }


def usable_archive(archive):
    by_portfolio = defaultdict(list)
    for record in archive:
        by_portfolio[record["archive_portfolio"]].append(record)
    complete = {name for name, rows in by_portfolio.items()
                if len(rows) >= 8 and {row["accepted"] for row in rows} == {False, True}}
    usable = [record for record in archive if record["archive_portfolio"] in complete]
    if len(complete) < 3:
        raise DomainError(409, "At least three mixed-label archive portfolios are needed")
    return usable


def reference_digest(usable):
    return hashlib.sha256(json.dumps(
        [(row["benchmark_code"], row["archive_portfolio"], encode(row), row["accepted"]) for row in usable],
        separators=(",", ":"),
    ).encode()).hexdigest()


def run_model(archive, pair):
    usable = usable_archive(archive)
    inputs = np.array([encode(row) for row in usable])
    accepted = np.array([row["accepted"] for row in usable])
    groups = [row["archive_portfolio"] for row in usable]
    folds = []
    fold_sheets = []
    for train, test in GroupKFold(n_splits=3).split(inputs, accepted, groups):
        fitted, chosen, _ = fit(inputs[train], accepted[train])
        accuracy = balanced_accuracy_score(accepted[test], fitted.predict(inputs[test][:, chosen]))
        held_out = sorted({groups[index] for index in test})
        folds.append({"left_out": held_out, "balanced_accuracy": float(accuracy)})
        fold_sheets.append({
            "left_out": held_out,
            "balanced_accuracy": round(float(accuracy), 5),
            "sheets": _sheet_probabilities(fitted, chosen, pair),
        })
    quality = round(sum(fold["balanced_accuracy"] for fold in folds) / len(folds), 5)
    fitted, chosen, scores = fit(inputs, accepted)
    scores_by_side = _sheet_probabilities(fitted, chosen, pair)
    digest = reference_digest(usable)
    return scores_by_side, {
        "features": [{"metric": FEATURE_NAMES[idx], "mutual_information": round(float(scores[idx]), 6)}
                     for idx in chosen],
        "validation": folds,
        "fold_sheets": fold_sheets,
        "balanced_accuracy": quality,
        "cards": len(usable),
        "reference_sha256": digest,
        "probability_threshold": CUTOFF,
        "validation_threshold": MIN_VALIDATION,
        "purpose_swap": purpose_swap_eligibility(scores_by_side, fold_sheets),
    }
