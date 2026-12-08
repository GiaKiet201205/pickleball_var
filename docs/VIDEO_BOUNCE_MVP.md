# Video-only court + bounce MVP

This is a separate, offline workflow. It does not use camera configuration,
saved calibration, player/paddle inference, multi-view fusion, or IN/OUT rules.
The original React layout, styling, playback and replay tools are preserved; the uploaded-video analysis uses the focused pipeline.

## Default web workflow (no generated video)

Start the existing backend from the repository root:

    python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

In another terminal, start the existing frontend:

    cd frontend
    npm run dev

Open http://localhost:5173 and choose a video in the original interface.
Analysis starts automatically, as before. The existing canvas draws court lines,
measured balls and candidate contact points after completion. Clicking an event
in the existing landing panel opens the original slow-motion replay.

The web endpoint receives a raw file body and uses only one temporary input
file (in the system temporary directory). It is removed on completion, handled
failure or cancellation. No output MP4 or JSON is written; results stay in RAM
and are discarded when closing or replacing the video. An abrupt kill may leave
a temporary file. If the temporary filesystem is full, the upload fails.
The UI does not download weights. Use an existing ball_best.pt or
ball_side_primary.pt in models/. Court-only analysis without weights remains
available via the optional CLI. Player, paddle, scoring, heatmap and IN/OUT
analysis are not performed in the new uploaded-video path; their existing
panels are retained. The legacy live camera and API implementation remain.
Startup warm-up for legacy models is disabled unless PICKVAR_LEGACY_WARMUP=1.

## Optional CLI for development

    python -m pickvar.video_bounce --video /path/to/input.mp4 --court-only
    python -m pickvar.video_bounce --video /path/to/input.mp4 --model models/ball_best.pt

By default the CLI also writes nothing. Add --output outputs/bounce_demo
only if a JSON file is wanted, and add --save-video only if a new MP4 is
explicitly wanted. The web workflow never uses these options.

The detector tries both existing court geometries, including rotated images.
A rectangle alone is insufficient: interior painted lines must be supported.
Partial side-on court detections are explicitly flagged. Geometry is refreshed
every half second; missing or inconsistent snapshots prevent interpolation.
No saved homography is reused. The A/B court orientation is arbitrary.

The bounce fit needs three real detections on either side of the estimated
impact. Smooth arcs, long gaps, and cross-scene fits are rejected. A distinct
shadow convergence may independently support a candidate. Neither signal is
proof of floor contact; volleys, net touches, reflections and occlusion can
still produce false positives or missed events. Image-box bottom or overhead
center are approximate contact proxies, not a 3D reconstruction. The result
does not provide a certified uncertainty or line verdict. All candidates need review.

Tests (synthetic, not physical accuracy):

    python -m pytest -q tests/test_video_bounce.py

Real validation: use multiple unrelated clips with visible court paint and
manually mark actual court corners, ball bounces, and non-bounce turns. Compare
court overlay, bounce recall/precision and pixel contact error. A cropped,
obstructed or unsuitable video may return no court or no candidate. Missing
results are preferable to inventing geometry or an impact.
