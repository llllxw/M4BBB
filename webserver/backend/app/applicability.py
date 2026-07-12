"""Applicability-domain rules for M4BBB predictions."""

from __future__ import annotations

from typing import Dict, Tuple

from .config import CONFIG, TRAINING_PROPERTY_RANGES


def property_region(value: float, prop: str) -> str:
    ranges = TRAINING_PROPERTY_RANGES[prop]
    if value < ranges.extended[0] or value > ranges.extended[1]:
        return "outside"
    if ranges.core[0] <= value <= ranges.core[1]:
        return "core"
    return "boundary"


def classify_applicability(properties: Dict[str, float], max_similarity: float) -> Tuple[str, Dict[str, str]]:
    regions = {prop: property_region(float(properties[prop]), prop) for prop in TRAINING_PROPERTY_RANGES}

    # AD is primarily a similarity-domain statement. Property ranges are kept as
    # transparent alerts, but mild property-boundary deviations should not mask
    # an exact or near-exact match to the training chemical space.
    if max_similarity >= CONFIG.high_similarity_threshold:
        return "Core", regions
    if max_similarity < CONFIG.boundary_similarity_threshold:
        return "Out-of-domain", regions

    has_outside_property = any(region == "outside" for region in regions.values())
    if max_similarity >= CONFIG.core_similarity_threshold:
        if has_outside_property:
            return "Boundary", regions
        return "Core", regions
    if has_outside_property:
        return "Out-of-domain", regions
    return "Boundary", regions


def ad_rules() -> Dict[str, object]:
    return {
        "Core": (
            "max training-set Tanimoto similarity >= high-similarity threshold, or similarity >= core threshold "
            "without properties outside the extended training coverage ranges"
        ),
        "Boundary": (
            "similarity between boundary and core thresholds, or core-level similarity with at least one property "
            "outside the extended training coverage ranges"
        ),
        "Out-of-domain": (
            "similarity < boundary threshold, or only boundary-level similarity together with a property outside "
            "the extended training coverage ranges"
        ),
        "note": (
            "MW/TPSA/LogP core/boundary regions are returned as property alerts and do not demote an exact or "
            "near-exact training-set match from Core AD."
        ),
        "property_ranges": {
            key: {"core": value.core, "extended": value.extended}
            for key, value in TRAINING_PROPERTY_RANGES.items()
        },
        "similarity_thresholds": {
            "high": CONFIG.high_similarity_threshold,
            "core": CONFIG.core_similarity_threshold,
            "boundary": CONFIG.boundary_similarity_threshold,
        },
    }
