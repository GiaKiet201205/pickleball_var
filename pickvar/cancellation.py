"""Cooperative cancellation of an obsolete uploaded-video analysis."""

class AnalysisCancelled(Exception):
    """The user replaced or closed this analysis; this is not a model error."""
