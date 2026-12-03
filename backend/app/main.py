"""HTTP API for uploading and analyzing pickleball match videos."""
from __future__ import annotations

import threading
import uuid
from collections import defaultdict
from pathlib import Path

import cv2
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from pickvar.config import ROOT, load_config
from pickvar.court import COURT_L, COURT_W, NET_Y, CourtHomography
from pickvar.events import compute_events
from pickvar.pipeline import analyze_camera
from pickvar.tracker import finalize_track
from pickvar.video_io import VIDEO_EXTS, sanitize

app = FastAPI(title="Pickleball Match Analyzer", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()
_job_frames: dict[str, bytes] = {}
_HEATMAP_COLUMNS = 24
_HEATMAP_ROWS = 53


def _update_job(job_id: str, **values) -> None:
    with _jobs_lock:
        _jobs[job_id].update(values)


def _player_tracks(result: dict) -> dict[int, dict]:
    tracks: dict[int, dict] = defaultdict(lambda: {"samples": [], "image_y": []})
    for frame_people in result["players"].values():
        for person in frame_people:
            track = tracks[person["id"]]
            track["image_y"].append((person["bbox"][1] + person["bbox"][3]) / 2)
            ankles = [point for point in person.get("ankles_court", []) if point is not None]
            if ankles:
                track["samples"].append(
                    (
                        sum(point[0] for point in ankles) / len(ankles),
                        sum(point[1] for point in ankles) / len(ankles),
                    )
                )
    return tracks


def _assign_player_labels(
    tracks: dict[int, dict], calibrated: bool, height: int, mode: str
) -> dict[int, str]:
    sides: dict[str, list[tuple[int, dict]]] = {"A": [], "B": []}
    for tracker_id, track in tracks.items():
        if calibrated and track["samples"]:
            mean_y = sum(point[1] for point in track["samples"]) / len(track["samples"])
            side = "A" if mean_y < NET_Y else "B"
        else:
            mean_y = sum(track["image_y"]) / max(1, len(track["image_y"]))
            side = "A" if mean_y >= height / 2 else "B"
        sides[side].append((tracker_id, track))

    player_ids = (
        {"A": ("P1",), "B": ("P2",)}
        if mode == "singles"
        else {"A": ("P1", "P2"), "B": ("P3", "P4")}
    )
    labels: dict[int, str] = {}
    for side, side_labels in player_ids.items():
        candidates = sorted(sides[side], key=lambda item: len(item[1]["image_y"]), reverse=True)[
            : len(side_labels)
        ]
        candidates.sort(
            key=lambda item: (
                sum(point[0] for point in item[1]["samples"]) / len(item[1]["samples"])
                if item[1]["samples"]
                else 0
            )
        )
        for (tracker_id, _), label in zip(candidates, side_labels):
            labels[tracker_id] = label
    return labels


def _team_for_player(label: str, mode: str) -> str:
    if mode == "singles":
        return "A" if label == "P1" else "B"
    return "A" if label in ("P1", "P2") else "B"


def _player_summary(
    result: dict, mode: str = "doubles"
) -> tuple[list[dict], list[dict], list[dict]]:
    tracks = _player_tracks(result)
    labels = _assign_player_labels(
        tracks, result["meta"]["calibrated"], result["meta"]["height"], mode
    )
    hits: dict[str, int] = {label: 0 for label in ("P1", "P2", "P3", "P4")}
    events = []
    for event in result["events"]:
        public_event = dict(event)
        if event["type"] == "hit":
            label = labels.get(event["player_id"])
            public_event["player_label"] = label
            if label:
                hits[label] += 1
        events.append(public_event)

    players = [
        {
            "id": label,
            "team": _team_for_player(label, mode),
            "hit_count": hits[label],
            "tracked_frames": len(tracks[tracker_id]["image_y"]),
        }
        for tracker_id, label in labels.items()
    ]
    players.sort(key=lambda player: player["id"])

    heat: dict[tuple[int, int], int] = defaultdict(int)
    if result["meta"]["calibrated"]:
        selected_ids = set(labels)
        for frame_people in result["players"].values():
            for person in frame_people:
                if person["id"] not in selected_ids:
                    continue
                ankles = [point for point in person.get("ankles_court", []) if point is not None]
                if not ankles:
                    continue
                x = sum(point[0] for point in ankles) / len(ankles)
                y = sum(point[1] for point in ankles) / len(ankles)
                column = min(_HEATMAP_COLUMNS - 1, max(0, int(x / COURT_W * _HEATMAP_COLUMNS)))
                row = min(_HEATMAP_ROWS - 1, max(0, int(y / COURT_L * _HEATMAP_ROWS)))
                heat[(column, row)] += 1

    heatmap = [
        {
            "x": round((column + 0.5) / _HEATMAP_COLUMNS * COURT_W, 3),
            "y": round((row + 0.5) / _HEATMAP_ROWS * COURT_L, 3),
            "count": count,
        }
        for (column, row), count in heat.items()
    ]
    return players, events, heatmap


def _run_analysis(
    job_id: str, video_path: Path, camera: str, original_name: str, mode: str
) -> None:
    try:
        cfg = load_config()
        info = {"state": "processing", "stage": "Đang phân tích video", "progress": 5}
        _update_job(job_id, **info)
        raw: list[dict] = []
        observed_players: dict[int, list[dict]] = {}
        annotations: list[dict] = []
        meta: dict = {}

        def update_progress(frame: int, total: int) -> None:
            progress = 5 + int(90 * frame / total) if total else 5
            _update_job(
                job_id,
                stage="Đang nhận diện bóng và người chơi",
                progress=min(progress, 95),
                processed_frames=frame,
                total_frames=total,
            )

        def update_live_frame(
            frame: int,
            ball: dict | None,
            persons: list[dict],
            fps: float,
            video_meta: dict,
            court: CourtHomography | None,
            image,
        ) -> None:
            if ball:
                raw.append(ball)
            if persons:
                observed_players[frame] = persons
            meta.update(
                calibrated=court is not None,
                height=video_meta["height"],
                width=video_meta["width"],
            )
            frame_interval = max(1, round(fps / 8))
            if frame % frame_interval:
                return

            tracks = _player_tracks({"players": observed_players})
            labels = _assign_player_labels(tracks, court is not None, video_meta["height"], mode)
            live_people = []
            for person in persons:
                label = labels.get(person["id"])
                if label:
                    live_people.append(
                        {
                            "bbox": person["bbox"],
                            "id": label,
                            "team": _team_for_player(label, mode),
                        }
                    )

            annotation = {
                "frame": frame,
                "time": round(frame / fps, 3),
                "ball": [round(ball["x"], 1), round(ball["y"], 1)] if ball else None,
                "players": live_people,
            }
            annotations.append(annotation)
            annotated = image.copy()
            for person in live_people:
                x1, y1, x2, y2 = (int(value) for value in person["bbox"])
                color = (255, 167, 98) if person["team"] == "B" else (77, 200, 255)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    annotated,
                    person["id"],
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2,
                    cv2.LINE_AA,
                )
            if annotation["ball"]:
                point = tuple(round(value) for value in annotation["ball"])
                cv2.circle(annotated, point, 9, (75, 235, 205), -1, cv2.LINE_AA)
                cv2.circle(annotated, point, 12, (255, 255, 255), 2, cv2.LINE_AA)
            encoded, jpg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 78])
            if not encoded:
                raise RuntimeError("Không thể tạo khung hình xem trước đã phân tích.")
            with _jobs_lock:
                _job_frames[job_id] = jpg.tobytes()

            changes = {
                "processed_frames": frame,
                "processed_seconds": round(frame / fps, 2),
                "live_frame": {"frame": frame, "time": round(frame / fps, 3)},
            }
            if frame % max(1, round(fps * 1.5)) < frame_interval:
                partial_ball = finalize_track(
                    raw,
                    cfg["analyze"]["tracker"]["max_interp"],
                    cfg["analyze"]["tracker"]["min_seg_len"],
                )
                partial_events = compute_events(
                    partial_ball,
                    observed_players,
                    court,
                    fps,
                    cfg["cameras"][camera]["view"],
                    cfg,
                )
                partial_result = {"meta": meta, "players": observed_players, "events": partial_events}
                summary_players, labeled_events, _ = _player_summary(partial_result, mode)
                hit_events = [event for event in labeled_events if event["type"] == "hit"]
                changes["live_summary"] = {
                    "total_hits": len(hit_events),
                    "total_bounces": sum(event["type"] == "bounce" for event in labeled_events),
                    "players": summary_players,
                }
                changes["live_events"] = hit_events[-8:]
            _update_job(job_id, **changes)

        result = analyze_camera(
            video_path,
            camera,
            cfg,
            progress=update_progress,
            on_frame=update_live_frame,
        )
        players, events, heatmap = _player_summary(result, mode)
        hits = [event for event in events if event["type"] == "hit"]
        bounces = [event for event in events if event["type"] == "bounce"]
        duration = result["meta"]["n_frames_processed"] / result["meta"]["fps"]
        _update_job(
            job_id,
            state="completed",
            stage="Hoàn tất phân tích",
            progress=100,
            result={
                "video_name": original_name,
                "camera": camera,
                "mode": mode,
                "meta": result["meta"],
                "summary": {
                    "duration_seconds": round(duration, 2),
                    "total_hits": len(hits),
                    "total_bounces": len(bounces),
                    "unassigned_hits": sum(not event.get("player_label") for event in hits),
                    "players": players,
                },
                "heatmap": heatmap,
                "events": events,
                "annotations": annotations,
            },
        )
        with _jobs_lock:
            _job_frames.pop(job_id, None)
    except Exception as exc:
        with _jobs_lock:
            _job_frames.pop(job_id, None)
        _update_job(job_id, state="failed", stage="Phân tích thất bại", error=str(exc))
        raise


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/api/analyze", status_code=202)
async def upload_video(
    background_tasks: BackgroundTasks,
    camera: str = "side",
    mode: str = "doubles",
    video: UploadFile = File(...),
) -> dict:
    cfg = load_config()
    if camera not in cfg["cameras"]:
        raise HTTPException(status_code=422, detail=f"Camera không hợp lệ: {camera}")
    if mode not in ("singles", "doubles"):
        raise HTTPException(status_code=422, detail=f"Chế độ thi đấu không hợp lệ: {mode}")
    original_name = Path(video.filename or "").name
    extension = Path(original_name).suffix.lower()
    if extension not in VIDEO_EXTS:
        raise HTTPException(status_code=415, detail="Định dạng video chưa được hỗ trợ.")

    job_id = uuid.uuid4().hex
    upload_dir = ROOT / cfg["paths"]["videos"] / camera
    upload_dir.mkdir(parents=True, exist_ok=True)
    video_path = upload_dir / f"web_{job_id}_{sanitize(Path(original_name).stem)}{extension}"
    try:
        size = 0
        with video_path.open("wb") as target:
            while chunk := await video.read(1024 * 1024):
                target.write(chunk)
                size += len(chunk)
        if size == 0:
            raise HTTPException(status_code=422, detail="Video tải lên đang trống.")
    except Exception:
        video_path.unlink(missing_ok=True)
        raise
    finally:
        await video.close()

    with _jobs_lock:
        _jobs[job_id] = {
            "id": job_id,
            "state": "queued",
            "stage": "Đang chờ xử lý",
            "progress": 0,
            "video_name": original_name,
            "camera": camera,
            "mode": mode,
        }
    background_tasks.add_task(_run_analysis, job_id, video_path, camera, original_name, mode)
    return {"id": job_id, "state": "queued"}


@app.get("/api/analyze/{job_id}")
def get_analysis(job_id: str) -> dict:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy phiên phân tích.")
        return dict(job)


@app.get("/api/analyze/{job_id}/frame")
def get_live_frame(job_id: str) -> Response:
    with _jobs_lock:
        if job_id not in _jobs:
            raise HTTPException(status_code=404, detail="Không tìm thấy phiên phân tích.")
        frame = _job_frames.get(job_id)
        if frame is None:
            raise HTTPException(status_code=404, detail="Chưa có khung hình phân tích.")
    return Response(
        content=frame,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )
