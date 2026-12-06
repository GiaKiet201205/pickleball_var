"""Check visibility across a whole video and export player-only overlays.

Counts measure continuity, not accuracy: inspect boxes against the footage.
Use a raw source video for an unbiased check (drawn overlays can affect models).
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import cv2
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.app.main import _assign_player_labels, _player_tracks
from pickvar.court import CourtHomography
from pickvar.detectors import PoseTracker
from pickvar.pipeline import _add_court_feet
from pickvar.player_recovery import CourtForeground
from pickvar.tracker import PlayerTracker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', required=True)
    parser.add_argument('--model', default='models/player_top_best.pt')
    parser.add_argument('--cache', help='Replay saved detections instead of running a model')
    parser.add_argument('--calibration', help='Explicit calibration for this exact video/camera only')
    parser.add_argument('--stride', type=int, default=2)
    parser.add_argument('--view', choices=['side','topdown'], default='topdown')
    parser.add_argument('--mode', choices=['singles','doubles'], default='doubles')
    parser.add_argument('--start', type=float, default=0, help='Start time in seconds')
    parser.add_argument('--duration', type=float, default=0, help='0 = remaining video')
    parser.add_argument('--output', default='outputs/player_stability/after')
    args = parser.parse_args()
    if args.stride < 1:
        parser.error('--stride must be positive')
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    destination = Path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    cached = json.loads(Path(args.cache).read_text()) if args.cache else None
    count = 2 if args.mode == 'singles' else 4
    if cached is None:
        detector = PoseTracker(view=args.view, device='cpu', top_player_model=args.model, player_count=count)
    else:
        detector = PoseTracker.__new__(PoseTracker)
        detector.view, detector.scene, detector._scene_initialized = args.view, None, False
        detector.tracker = PlayerTracker(max_missed=30, max_players=count if args.view=='topdown' else None,
                                         hold_missed=2 if args.view=='topdown' else 0)
    homography = CourtHomography.load(args.calibration) if args.calibration else None
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not cap.isOpened() or fps <= 0:
        raise RuntimeError(f'Cannot open {args.video}')
    detector.prepare_video(args.video, start_frame=max(0, round(args.start*fps)),
                           max_frames=round(args.duration*fps) if args.duration > 0 else 0)
    writer = cv2.VideoWriter(str(destination / 'players.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                             fps / args.stride, (width, height))
    observed, label_history, report, detections = {}, {}, [], {}
    frame_index = max(0, round(args.start * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    stop = round((args.start+args.duration)*fps) if args.duration > 0 else None
    try:
        while True:
            if stop is not None and frame_index >= stop:
                break
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index % args.stride:
                frame_index += 1
                continue
            if cached is not None:
                detector.prepare_frame(frame)
                raw = detector._scene_filter(cached.get(str(frame_index), []))
            else:
                raw = detector.detect(frame)
            detections[frame_index] = raw
            people = _add_court_feet(detector.track(frame, raw), homography, view=args.view)
            observed[frame_index] = people
            labels = _assign_player_labels(_player_tracks({'players': observed}), homography is not None,
                                           height, args.mode, width,
                                           active_ids={p['id'] for p in people}, previous_labels=label_history)
            label_history.update(labels)
            visible = [p for p in people if p['id'] in labels]
            report.append({'frame': frame_index, 'time': frame_index / fps, 'detections': len(raw),
                           'tracked': len(people), 'visible': len(visible),
                           'players': [dict(p, label=labels[p['id']]) for p in visible]})
            for person in visible:
                a, b, c, d = map(round, person['bbox'])
                color = (40, 220, 40) if person['state'] == 'det' else (0, 180, 255)
                cv2.rectangle(frame, (a, b), (c, d), color, 3)
                cv2.putText(frame, labels[person['id']], (a, max(20, b-8)),
                            cv2.FONT_HERSHEY_SIMPLEX, .8, color, 2)
            writer.write(frame)
            if frame_index % 30 == 0:
                print(f'frame {frame_index}: visible={len(visible)}', flush=True)
            if frame_index in (0, 240, 480, 540):
                cv2.imwrite(str(destination / f'frame_{frame_index:04d}.jpg'), frame)
            frame_index += 1
    finally:
        cap.release()
        writer.release()
    summary = {'video': args.video, 'model': args.model, 'sampled_frames': len(report),
               'detector': getattr(detector,'note','cached detections'), 'view':args.view, 'mode':args.mode,
               'calibration': args.calibration,
               'visible_counts': dict(Counter(row['visible'] for row in report)),
               'four_player_fraction': sum(row['visible'] == 4 for row in report) / max(1, len(report)),
               'tracker_ids': len({p['id'] for row in report for p in row['players']}),
               'note': 'Continuity counts only; raw source and manual review are needed to assess accuracy.'}
    (destination / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (destination / 'frames.json').write_text(json.dumps(report) + '\n')
    (destination / 'detections.json').write_text(json.dumps(detections) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
