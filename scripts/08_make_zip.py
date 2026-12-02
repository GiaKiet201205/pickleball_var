"""Bước 8: Đóng gói zip.
  python scripts/08_make_zip.py code                 # chỉ mã nguồn + cấu hình (nhẹ, để chia sẻ/backup)
  python scripts/08_make_zip.py dataset --name ball_all   # dataset YOLO để mang lên Colab/Kaggle/máy khác train
  python scripts/08_make_zip.py all                  # code + dataset + model đã train + hiệu chuẩn (KHÔNG gồm video gốc)
  Thêm --with-videos nếu muốn kèm video gốc (rất nặng).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse, datetime, zipfile
from pickvar.config import ROOT, load_config, path_of

EXCLUDE_DIRS = {".venv", "venv", "__pycache__", ".git", ".ipynb_checkpoints", "outputs", "runs"}


def add_tree(z, base: Path, skip=lambda p: False):
    """Mọi file nằm trong 1 thư mục gốc 'pickleball_var/' để giải nén không bị đổ lung tung."""
    for p in sorted(base.rglob("*")):
        if p.is_dir() or any(part in EXCLUDE_DIRS for part in p.relative_to(ROOT).parts) or skip(p):
            continue
        z.write(p, "pickleball_var/" + p.relative_to(ROOT).as_posix())


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["code", "dataset", "all"])
    ap.add_argument("--name", default="ball_all")
    ap.add_argument("--with-videos", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out_dir = path_of(cfg, "outputs"); out_dir.mkdir(exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    data_dir = ROOT / "data"
    if a.what == "dataset":
        ds = path_of(cfg, "datasets") / a.name
        if not ds.exists():
            raise SystemExit(f"Chưa có {ds}. Chạy scripts/04_prepare_dataset.py trước.")
        dest = Path(a.out) if a.out else out_dir / f"dataset_{a.name}_{stamp}.zip"
        with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
            for p in ds.rglob("*"):
                if p.is_file():
                    z.write(p, (Path(a.name) / p.relative_to(ds)).as_posix())
    else:
        dest = Path(a.out) if a.out else out_dir / f"pickleball_var_{a.what}_{stamp}.zip"
        def skip(p):
            rel = p.relative_to(ROOT).parts
            if p.suffix == ".zip":
                return True
            if p.name == ".gitkeep":
                return False
            if rel[0] == "data":
                if a.what == "code":
                    return True
                if len(rel) > 1 and rel[1] in ("videos", "frames", "prelabels") and not a.with_videos:
                    return True   # video & frame rất nặng; dataset đã chứa bản sao ảnh dùng để train
            if rel[0] == "models" and a.what == "code" and p.suffix == ".pt":
                return True
            return False
        with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
            add_tree(z, ROOT, skip=skip)
    print(f"Đã tạo: {dest}  ({dest.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
