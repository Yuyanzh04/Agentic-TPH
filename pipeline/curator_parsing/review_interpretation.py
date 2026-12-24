"""Validate a human-review hypothesis without asserting scientific correctness."""

from collections.abc import Mapping

INTERPRETATION_CONTRACT = "curator-human-interpretation-v1"


def validate_interpretation(candidate, *, record_ids, field_paths=None, observed_ids=None):
    if (
        not isinstance(candidate, Mapping)
        or not isinstance(candidate.get("summary"), str)
        or not candidate["summary"].strip()
    ):
        raise ValueError("preferred_interpretation needs a nonempty summary")
    if candidate.get("confidence") not in {"low", "moderate", "high"}:
        raise ValueError("preferred_interpretation confidence must be low, moderate, or high")
    refs = []

    def evidence(value, *, allow_empty=False):
        if (
            not isinstance(value, list)
            or (not value and not allow_empty)
            or any(not isinstance(uid, str) or not uid.strip() for uid in value)
        ):
            raise ValueError("preferred_interpretation evidence_ids must name observed evidence")
        refs.extend(value)

    evidence(candidate.get("evidence_ids"))
    fields = candidate.get("field_candidates")
    if not isinstance(fields, list) or (record_ids and not fields):
        raise ValueError("record-level preferred_interpretation needs field_candidates")
    for item in fields:
        if not isinstance(item, Mapping):
            raise ValueError("field_candidates must contain objects")
        rid, path = item.get("record_id"), item.get("field_path")
        if rid not in record_ids or not isinstance(path, str) or not path.startswith("/"):
            raise ValueError("field_candidates must name a deferred record and JSON Pointer")
        if "candidate_value" not in item:
            raise ValueError(
                "field candidate must explicitly include candidate_value; null is allowed"
            )
        if not isinstance(item.get("rationale"), str) or not item["rationale"].strip():
            raise ValueError("field candidate needs a nonempty rationale")
        if field_paths and path not in field_paths.get(rid, []):
            raise ValueError("field candidate is outside the deferred field_paths")
        evidence(item.get("evidence_ids"))
    alternatives = candidate.get("alternatives")
    if not isinstance(alternatives, list) or not alternatives:
        raise ValueError("preferred_interpretation must retain alternatives")
    for item in alternatives:
        if not isinstance(item, Mapping) or any(
            not isinstance(item.get(key), str) or not item[key].strip()
            for key in ("summary", "reason_less_likely")
        ):
            raise ValueError("each alternative needs a summary and reason_less_likely")
        evidence(item.get("evidence_ids"), allow_empty=True)
    refs = list(dict.fromkeys(refs))
    if observed_ids is not None and set(refs) - set(observed_ids):
        raise ValueError("preferred_interpretation cites evidence not observed in this session")
    return refs


def validated_saved_interpretation(review, record_id):
    """Accept only a complete explanation persisted by the source-aware host."""
    if not isinstance(review, Mapping) or record_id not in (review.get("record_ids") or []):
        return False
    marker = review.get("interpretation_validation") or {}
    if marker.get("contract") != INTERPRETATION_CONTRACT:
        return False
    marker_refs = marker.get("evidence_ids")
    if (
        not isinstance(marker_refs, list)
        or not marker_refs
        or any(not isinstance(uid, str) or not uid.strip() for uid in marker_refs)
    ):
        return False
    try:
        refs = validate_interpretation(
            review.get("preferred_interpretation"),
            record_ids=review["record_ids"],
            field_paths=review.get("field_paths"),
            observed_ids=marker_refs,
        )
    except (KeyError, TypeError, ValueError):
        return False
    source_ids = {
        source.get("unit_id")
        for source in review.get("sources", [])
        if isinstance(source, Mapping) and source.get("locator")
    }
    # The host marker records exactly the observation IDs it checked, and the
    # persisted human task must retain each cited source locator.
    return bool(refs) and set(refs) == set(marker_refs) and set(refs) <= source_ids
