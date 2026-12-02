"""Lưu kết quả: JSON (xem lại / UI) + SQLite (chuỗi toạ độ bóng + người cho tính điểm trình độ sau trận)."""
from __future__ import annotations
import json
import sqlite3
from pathlib import Path

import numpy as np


def _default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def save_json(result: dict, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(result, ensure_ascii=False, default=_default), encoding="utf-8")


def load_json(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_sqlite(result: dict, db_path, match_name="match"):
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()
    cur.executescript("""
    CREATE TABLE IF NOT EXISTS ball (match TEXT, cam TEXT, frame INT, t REAL, x REAL, y REAL, conf REAL, state TEXT);
    CREATE TABLE IF NOT EXISTS player (match TEXT, cam TEXT, frame INT, t REAL, pid INT, bbox TEXT, kpts TEXT, ankles_court TEXT);
    CREATE TABLE IF NOT EXISTS event (match TEXT, cam TEXT, frame INT, t REAL, type TEXT, data TEXT);
    CREATE TABLE IF NOT EXISTS fused_bounce (match TEXT, t REAL, verdict TEXT, close_call INT, court_x REAL, court_y REAL, data TEXT);
    """)
    for cam, r in result["cams"].items():
        fps = r["meta"]["fps"]
        cur.executemany("INSERT INTO ball VALUES (?,?,?,?,?,?,?,?)",
                        [(match_name, cam, b["f"], b["f"] / fps, b["x"], b["y"], b["conf"], b["state"]) for b in r["ball"]])
        rows = []
        for f, persons in r["players"].items():
            for p in persons:
                rows.append((match_name, cam, int(f), int(f) / fps, p["id"], json.dumps(p["bbox"]),
                             json.dumps(p["kpts"]), json.dumps(p.get("ankles_court"))))
        cur.executemany("INSERT INTO player VALUES (?,?,?,?,?,?,?,?)", rows)
        cur.executemany("INSERT INTO event VALUES (?,?,?,?,?,?)",
                        [(match_name, cam, e["frame"], e["t"], e["type"], json.dumps(e, default=_default)) for e in r["events"]])
    for fb in result.get("fused", []):
        fin = fb.get("final") or {}
        cxy = fin.get("court_xy", [None, None])
        cur.execute("INSERT INTO fused_bounce VALUES (?,?,?,?,?,?,?)",
                    (match_name, fb["t"], fin.get("verdict"), int(bool(fin.get("close_call"))), cxy[0], cxy[1], json.dumps(fb, default=_default)))
    con.commit()
    con.close()
