"""Prediction triage recommendations written for medicinal chemists."""

from __future__ import annotations

from typing import Iterable, List

from .config import CONFIG


MILD_PROPERTY_FLAGS = {
    "high or low LogP",
}

STRUCTURAL_RISK_FLAGS = {
    "high TPSA",
    "high or low LogP",
    "high molecular weight",
    "strong ionization risk",
    "permanent charge or quaternary ammonium",
    "carboxylate",
    "guanidine or amidine",
    "phosphate-like groups",
    "high hydrogen-bonding burden",
    "possible P-gp/BCRP efflux risk",
    "salt/prodrug-like input",
    "out-of-domain scaffold",
}

SEVERE_STRUCTURAL_RISK_FLAGS = STRUCTURAL_RISK_FLAGS - MILD_PROPERTY_FLAGS
ENSEMBLE_UNCERTAINTY_FLAGS = {
    "high five-fold disagreement",
}


def confidence_label(confidence: float) -> str:
    if confidence >= CONFIG.high_confidence_threshold:
        return "High"
    if confidence >= CONFIG.medium_confidence_threshold:
        return "Medium"
    return "Low"


def make_recommendation(
    probability: float,
    confidence: float,
    ad_status: str,
    warning_flags: Iterable[str],
    max_similarity: float | None = None,
) -> str:
    flags = set(warning_flags)
    risk_count = len(flags & STRUCTURAL_RISK_FLAGS)
    severe_risk_count = len(flags & SEVERE_STRUCTURAL_RISK_FLAGS)
    has_ensemble_uncertainty = bool(flags & ENSEMBLE_UNCERTAINTY_FLAGS)
    high_similarity = max_similarity is not None and max_similarity >= CONFIG.high_similarity_threshold
    near_threshold = 0.40 <= probability <= 0.60
    if ad_status == "Out-of-domain":
        return "Do not rely"
    if near_threshold or confidence < CONFIG.medium_confidence_threshold or has_ensemble_uncertainty:
        return "Experimental validation"
    if (
        probability >= 0.70
        and confidence >= CONFIG.high_confidence_threshold
        and ad_status == "Core"
        and severe_risk_count == 0
    ):
        return "Advance"
    if probability < 0.30 and confidence >= CONFIG.high_confidence_threshold and high_similarity and severe_risk_count == 0:
        return "Do not rely"
    if risk_count >= 2 or ad_status == "Boundary":
        return "Manual review"
    if probability < 0.50 and confidence >= CONFIG.high_confidence_threshold:
        return "Do not rely"
    return "Manual review"


def rank_score(probability: float, confidence: float, ad_status: str, recommendation: str, warning_flags: List[str]) -> float:
    rec_bonus = {"Advance": 3.0, "Manual review": 2.0, "Experimental validation": 1.0, "Do not rely": 0.0}
    ad_bonus = {"Core": 1.0, "Boundary": 0.4, "Out-of-domain": -0.8}
    risk_penalty = 0.08 * len(warning_flags)
    return round(rec_bonus.get(recommendation, 0.0) + probability + confidence + ad_bonus.get(ad_status, 0.0) - risk_penalty, 4)


def interpretation_text(
    probability: float,
    confidence: float,
    ad_status: str,
    recommendation: str,
    warning_flags: List[str],
    max_similarity: float | None = None,
    recommendation_reasons: List[str] | None = None,
) -> str:
    predicted = "BBB+" if probability >= CONFIG.probability_threshold else "BBB-"
    parts = [
        f"The M4BBB model assigns this compound to {predicted} with BBB+ probability {probability:.3f}.",
        f"Calibrated confidence is {confidence:.3f}, so the prediction is labelled {confidence_label(confidence).lower()} confidence.",
        f"Applicability-domain status is {ad_status}.",
    ]
    if warning_flags:
        parts.append("Key caution flags are: " + ", ".join(warning_flags[:5]) + ".")
    else:
        parts.append("No major structural caution flag was triggered by the configurable rule set.")
    parts.append(f"Recommended triage action: {recommendation}.")
    if recommendation_reasons:
        parts.append("Reason: " + " ".join(recommendation_reasons))
    return " ".join(parts)


def recommendation_reason_sentences(
    probability: float,
    confidence: float,
    ad_status: str,
    recommendation: str,
    warning_flags: List[str],
    max_similarity: float | None = None,
    known_high_confidence_error: bool = False,
    error_pattern_notes: List[str] | None = None,
) -> List[str]:
    flags = set(warning_flags)
    reasons: List[str] = []
    high_similarity = max_similarity is not None and max_similarity >= CONFIG.high_similarity_threshold
    near_threshold = 0.40 <= probability <= 0.60
    has_ensemble_uncertainty = bool(flags & ENSEMBLE_UNCERTAINTY_FLAGS)
    risk_flags = sorted(flags & STRUCTURAL_RISK_FLAGS)
    mild_flags = sorted(flags & MILD_PROPERTY_FLAGS)
    severe_flags = sorted(flags & SEVERE_STRUCTURAL_RISK_FLAGS)

    if recommendation == "Advance":
        reasons.append(
            "The molecule has a high BBB+ probability, high calibrated confidence, Core applicability-domain status, "
            "low model-disagreement risk, and no major structural caution flag."
        )
        if mild_flags:
            reasons.append(
                "Only mild property-range caution flags were detected: " + ", ".join(mild_flags[:3]) + "."
            )
        return reasons

    if recommendation == "Experimental validation":
        if near_threshold:
            reasons.append("The BBB+ probability is close to the decision boundary, so the model is not making a clear call.")
        if confidence < CONFIG.medium_confidence_threshold:
            reasons.append("Calibrated confidence is below the medium-confidence threshold.")
        if has_ensemble_uncertainty:
            reasons.append("The five-fold ensemble shows high disagreement.")
        if not reasons:
            reasons.append("The prediction is uncertain enough that experimental evidence should be prioritized.")
        return reasons

    if recommendation == "Do not rely":
        if known_high_confidence_error:
            reasons.append(
                "This submitted structure/name matches a benchmark high-confidence error case, so the model score should "
                "not be used as a standalone go/no-go signal."
            )
        elif ad_status == "Out-of-domain":
            reasons.append("The molecule is outside the model applicability domain.")
        elif error_pattern_notes:
            reasons.append(
                "The molecule matches an error-prone pattern observed among high-confidence benchmark mistakes."
            )
        elif probability < 0.50 and confidence >= CONFIG.high_confidence_threshold:
            reasons.append("The model gives a high-confidence BBB- prediction.")
        else:
            reasons.append("The available model signals are not reliable enough for triage.")
        return reasons

    if recommendation == "Manual review":
        if ad_status == "Boundary":
            reasons.append("The molecule lies in the boundary region of the applicability domain.")
        if known_high_confidence_error:
            reasons.append("It matches a benchmark high-confidence error case.")
        if error_pattern_notes:
            reasons.extend(error_pattern_notes[:2])
        if severe_flags:
            reasons.append("Structural or physicochemical caution flags are present: " + ", ".join(severe_flags[:4]) + ".")
        elif mild_flags:
            reasons.append(
                "The prediction is favorable, but a mild property-range caution flag is present: "
                + ", ".join(mild_flags[:3])
                + "."
            )
        if high_similarity and not known_high_confidence_error:
            if not reasons and probability >= 0.70 and confidence < CONFIG.high_confidence_threshold:
                reasons.append(
                    "The molecule has favorable BBB+ probability and Core in-domain support, but calibrated "
                    "confidence is below the high-confidence threshold."
                )
            elif reasons:
                reasons.append("High training-set similarity supports in-domain use.")
        if not reasons:
            reasons.append("The prediction is not clearly unsafe, but additional medicinal-chemistry review is recommended.")
        return reasons

    return reasons
