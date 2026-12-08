# VAR v2 — strict review mode (experimental)

This branch introduces a fail-closed decision boundary without claiming that
the existing 2D pipeline can certify a landing.

- Default legacy mode is retained for exploratory analysis. Its IN/OUT labels
  are estimates, not independently validated officiating decisions.
- Set analyze.court.strict_var to true in configs/project.yaml, or use the
  --strict-var flag in scripts/07_analyze_video.py. Restart the backend after
  changing configuration. Strict mode withholds legacy 2D landing verdicts
  as UNKNOWN and preserves the candidate for review.
- Strict mode is deliberately review-only. It does not yet produce certified
  IN/OUT or CLOSE from real camera observations. The new standalone adjudicate
  function accepts externally validated evidence and an effective-distance
  uncertainty bound; the current pipeline does not supply that evidence.
- A missing calibration fit error is no longer treated as a valid fit by
  compute_events. A fit RMS alone is still not independent validation.
- Fusion now tolerates missing SIDE court coordinates and the CLI uses the
  calibration source recorded by the actual analysis.
- No training datasets or model weights changed.

## Testing
Run from repository root:
    python -m unittest discover -s tests -p test_strict_var.py -v
    python -m pytest tests/ -q

The four isolated decision-engine tests passed using byte-identical copies of
the new module and its tests. Full-suite, UI, real-video and integration
validation have not been performed in the ChatGPT environment.

## Remaining gates before certified officiating
Independent surveyed calibration and drift monitoring; camera intrinsics and
extrinsics; timestamp synchronization and distinct-camera provenance;
triangulation of measured observations; physical bounce fitting at ball radius;
validated uncertainty and contact footprint; full API/UI and scoring audit.
Do not merge for production officiating until these gates are validated.
