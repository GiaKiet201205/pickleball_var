# Video-only court + bounce MVP

This is a separate, offline workflow. It does not use camera configuration,
saved calibration, player/paddle inference, multi-view fusion, or IN/OUT rules.
The legacy web interface and training assets remain unchanged.

From the repository root in the existing Python environment:

    python -m pickvar.video_bounce --video /path/to/input.mp4 --model models/ball_best.pt --output outputs/bounce_demo

To test court recognition without any model weights:

    python -m pickvar.video_bounce --video /path/to/input.mp4 --court-only --output outputs/court_demo

If you have a specialized side ball model, pass its path instead. The
repository does not distribute model weights. To smoke-test using the generic
COCO sports-ball detector (may download weights and frequently miss pickleballs):

    python -m pickvar.video_bounce --video /path/to/input.mp4 --allow-generic --max-frames 300

Outputs:
* annotated.mp4: yellow estimated court lines, green observed ball, red candidate
  impact marker; silent constant-FPS review video.
* result.json: source timestamps, observed ball centers, per-video court
  projections (null when unavailable), fractional-frame candidate impacts,
  visual evidence, approximate contact pixels and optional metric court points.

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
