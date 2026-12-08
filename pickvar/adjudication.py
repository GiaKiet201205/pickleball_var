"""Conservative, opt-in VAR decisions; never promote a heuristic to evidence."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Evidence:
    calibration_valid: bool = False
    camera_stable: bool = False
    ground_contact_valid: bool = False
    independent_views: bool = False
    synchronization_valid: bool = False


def adjudicate(distance_m, uncertainty_m, evidence, contact_radius_m=0.0):
    """Distance is positive inside; uncertainty must bound effective distance."""
    for field in Evidence.__dataclass_fields__:
        if getattr(evidence, field, False) is not True:
            return {"verdict": "UNKNOWN", "reason": field, "needs_review": True}
    try:
        d, u, r = map(float, (distance_m, uncertainty_m, contact_radius_m))
    except (TypeError, ValueError, OverflowError):
        return {"verdict": "UNKNOWN", "reason": "invalid_geometry", "needs_review": True}
    if not all(map(math.isfinite, (d, u, r))) or u <= 0 or r < 0:
        return {"verdict": "UNKNOWN", "reason": "invalid_geometry", "needs_review": True}
    d += r
    if not math.isfinite(d + u) or not math.isfinite(d - u):
        return {"verdict": "UNKNOWN", "reason": "invalid_geometry", "needs_review": True}
    verdict = "IN" if d-u >= 0 else "OUT" if d+u < 0 else "CLOSE"
    return {"verdict": verdict, "reason": "bounded_contact_distance",
            "needs_review": verdict == "CLOSE", "distance_interval_m": [d-u, d+u]}


def strict_candidate(candidate):
    """Legacy 2D estimates are review candidates, not certified VAR calls."""
    result = dict(candidate)
    result["candidate"] = {k: result[k] for k in
                           ("verdict", "court_xy", "signed_dist_m", "close_call", "final")
                           if k in result}
    result.update(verdict="UNKNOWN", needs_review=True,
                  line_call_reason="validated_3d_evidence_unavailable")
    if "final" in result:
        result["final"] = {"verdict": "UNKNOWN", "needs_review": True,
                           "reason": "validated_3d_evidence_unavailable"}
    if "spatial_verdict" in result:
        result["spatial_verdict"] = "UNKNOWN"
    return result
