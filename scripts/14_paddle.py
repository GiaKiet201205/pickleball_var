"""Prepare, drag-box/polygon-label, validate and train paddle-face segmentation.

Run with .venv/bin/python scripts/14_paddle.py --help.
No missing label is silently treated as a negative image.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pickvar.config import ROOT


VIDEO_SUFFIXES = {'.mp4', '.webm', '.mov', '.avi', '.mkv', '.m4v', '.mts'}


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def save_manifest(root, manifest):
    temporary = root / 'manifest.tmp'
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    temporary.replace(root / 'manifest.json')


def prepare(args):
    if getattr(args, 'append', False):
        return append_videos(args)
    root = args.dataset.resolve()
    if (root / 'manifest.json').exists():
        raise ValueError('Dataset đã tồn tại. Dùng prepare --append để thêm video mới, giữ nguyên nhãn cũ.')
    videos = sorted(p for p in args.videos.rglob('*') if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES)
    if len(videos) < 2:
        raise ValueError('Cần ít nhất 2 video khác nhau để chia train/val theo video.')
    hashes = [digest(p) for p in videos]
    if len(set(hashes)) != len(hashes):
        raise ValueError('Có video trùng nội dung; bỏ bản sao trước khi chia train/val.')
    val = args.val_video.resolve() if args.val_video else videos[-1].resolve()
    if val not in [v.resolve() for v in videos]:
        raise ValueError('--val-video phải nằm trong --videos.')
    manifest = {'images': [], 'class': 'paddle_face', 'version': 1}
    for video, video_hash in zip(videos, hashes):
        split = 'val' if video.resolve() == val else 'train'
        for folder in ('images', 'labels'):
            (root / folder / split).mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(video))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames = np.unique(np.linspace(0, max(0, count-1), min(count, args.max_per_video)).astype(int))
        for frame_number in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_number))
            ok, frame = cap.read()
            if not ok:
                continue
            name = f'{video_hash[:12]}_{frame_number:07d}'
            relative = f'images/{split}/{name}.jpg'
            cv2.imwrite(str(root / relative), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            manifest['images'].append({'image': relative, 'label': f'labels/{split}/{name}.txt',
                                       'source': str(video.resolve()), 'group': video_hash,
                                       'frame': int(frame_number), 'split': split, 'reviewed': False})
        cap.release()
    save_manifest(root, manifest)
    (root / 'data.yaml').write_text(yaml.safe_dump({'path': str(root), 'train': 'images/train',
                                                  'val': 'images/val', 'names': {0: 'paddle_face'}}))
    print(f"Đã trích {len(manifest['images'])} ảnh. Chưa có nhãn; chạy lệnh label.")


def additional_frame_indices(count, used, amount):
    """Spread new samples across the largest gaps between existing frames."""
    import heapq
    if count <= 0 or amount <= 0:
        return []
    anchors = sorted({-1, count} | {int(f) for f in used if 0 <= int(f) < count})
    gaps = [(-(right-left-1), left, right) for left, right in zip(anchors, anchors[1:]) if right-left > 1]
    heapq.heapify(gaps)
    chosen = []
    while gaps and len(chosen) < amount:
        _, left, right = heapq.heappop(gaps)
        middle = (left+right)//2
        chosen.append(middle)
        for a, b in ((left, middle), (middle, right)):
            if b-a > 1:
                heapq.heappush(gaps, (-(b-a-1), a, b))
    return sorted(chosen)


def append_videos(args):
    """Add only new source groups; retain every old image, label and split."""
    import tempfile
    import uuid

    root = args.dataset.resolve()
    manifest_path = root/'manifest.json'
    if not manifest_path.exists():
        raise ValueError('Chưa có dataset. Chạy prepare lần đầu không kèm --append.')
    if args.val_video:
        raise ValueError('Khi --append, dùng --append-split train/val; split cũ được giữ nguyên.')
    original = manifest_path.read_bytes()
    manifest = json.loads(original)
    known = {item['group'] for item in manifest['images']}
    selected_video = getattr(args, 'video', None)
    extra_frames = getattr(args, 'add_frames', 0)
    videos = [selected_video.resolve()] if selected_video else sorted(
        p for p in args.videos.rglob('*') if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES)
    if any(not p.is_file() or p.suffix.lower() not in VIDEO_SUFFIXES for p in videos):
        raise ValueError('Video được chọn không tồn tại hoặc không đúng định dạng.')
    sources = {}
    for video in videos:
        video_hash = digest(video)
        if video_hash in known and not extra_frames:
            continue
        if video_hash in sources:
            raise ValueError('Có video mới trùng nội dung; bỏ bản sao trước khi append.')
        sources[video_hash] = video
    if not sources:
        print('Dataset đã chứa tất cả video trong thư mục; không thay đổi ảnh/nhãn.')
        return
    split = args.append_split
    additions = []
    published = []
    with tempfile.TemporaryDirectory(prefix='.paddle_append_', dir=root) as temporary:
        stage = Path(temporary)
        for video_hash, video in sources.items():
            existing = [item for item in manifest['images'] if item['group'] == video_hash]
            if existing:
                splits = {item['split'] for item in existing}
                if len(splits) != 1:
                    raise ValueError('Video đã nằm ở nhiều split; cần sửa dataset trước khi bổ sung.')
                split = next(iter(splits))
            else:
                split = args.append_split
            print(f'Trích thêm ảnh ({split}): {video.name}', flush=True)
            cap = cv2.VideoCapture(str(video))
            try:
                if not cap.isOpened():
                    raise ValueError(f'Không mở được video: {video}')
                count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if count <= 0:
                    raise ValueError(f'Không xác định được số frame: {video}')
                if extra_frames:
                    used = [item['frame'] for item in existing if 'frame' in item]
                    frames = additional_frame_indices(count, used, extra_frames)
                    if not frames:
                        print('Đã lấy hết frame của video này; không có ảnh mới để thêm.')
                        continue
                else:
                    frames = np.unique(np.linspace(0, count-1, min(count, args.max_per_video)).astype(int))
                before = len(additions)
                for frame_number in frames:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_number))
                    ok, frame = cap.read()
                    if not ok:
                        continue
                    name = f'{video_hash[:12]}_{frame_number:07d}'
                    relative = f'images/{split}/{name}.jpg'
                    target = stage/relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not cv2.imwrite(str(target), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                        raise ValueError(f'Không lưu được ảnh: {target}')
                    additions.append({'image': relative, 'label': f'labels/{split}/{name}.txt',
                                      'source': str(video.resolve()), 'group': video_hash,
                                      'frame': int(frame_number), 'split': split, 'reviewed': False})
                if len(additions) == before:
                    raise ValueError(f'Không trích được ảnh nào từ: {video}')
            finally:
                cap.release()
        if not additions:
            return
        # Do not publish against a manifest changed by an open label window.
        if manifest_path.read_bytes() != original:
            raise ValueError('Nhãn vừa được cập nhật. Đóng cửa sổ label rồi chạy append lại; nhãn cũ vẫn nguyên.')
        for item in additions:
            if (root/item['image']).exists() or (root/item['label']).exists():
                raise ValueError(f"Đường dẫn đã tồn tại, không ghi đè: {item['image']}")
        backup = root/f'manifest.before_append_{uuid.uuid4().hex[:8]}.json'
        backup.write_bytes(original)
        try:
            for item in additions:
                image = root/item['image']
                image.parent.mkdir(parents=True, exist_ok=True)
                (root/item['label']).parent.mkdir(parents=True, exist_ok=True)
                (stage/item['image']).replace(image)
                published.append(image)
            manifest['images'].extend(additions)
            save_manifest(root, manifest)
        except BaseException:
            for image in published:
                image.unlink(missing_ok=True)
            raise
    print(f"Đã thêm {len(additions)} ảnh từ {len(sources)} video. Tổng {len(manifest['images'])} ảnh; giữ nguyên nhãn cũ.")


class PaddleLabelCanvas:
    """Mouse geometry in original-image pixels, independent of zoom and pan."""

    def __init__(self, width, height, scale, polygons=None, mode='box'):
        self.width, self.height = width, height
        self.base_scale = self.scale = scale
        self.offset = np.zeros(2)
        self.polygons = [np.asarray(p, dtype=float).tolist() for p in (polygons or [])]
        self.pending = []
        self.mode = mode
        self.pan_start = self.box_start = None
        self.preview = []

    def world(self, cursor):
        return (np.asarray(cursor, dtype=float)-self.offset)/self.scale

    def screen(self, points):
        return np.int32(np.asarray(points)*self.scale+self.offset)

    def box(self, end, square=False):
        start = self.box_start
        end = np.clip(end, [0, 0], [self.width, self.height])
        if square:
            delta = end-start
            direction = np.where(delta < 0, -1., 1.)
            available = np.where(direction > 0, [self.width, self.height]-start, start)
            side = min(float(np.abs(delta).max()), float(available.min()))
            end = start+direction*side
        lo, hi = np.minimum(start, end), np.maximum(start, end)
        return [[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]]

    def mouse(self, event, x, y, flags, param=None):
        cursor = np.array([x, y], dtype=float)
        if event == cv2.EVENT_MOUSEWHEEL and self.box_start is None:
            point = self.world(cursor)
            self.scale = float(np.clip(self.scale*(1.3 if flags > 0 else 1/1.3), self.base_scale, 12.))
            self.offset = cursor-point*self.scale
        elif event == cv2.EVENT_RBUTTONDOWN and self.box_start is None:
            self.pan_start = cursor
        elif event == cv2.EVENT_RBUTTONUP:
            self.pan_start = None
        elif event == cv2.EVENT_MOUSEMOVE and self.pan_start is not None:
            self.offset += cursor-self.pan_start
            self.pan_start = cursor
        elif event == cv2.EVENT_LBUTTONDOWN:
            point = self.world(cursor)
            if 0 <= point[0] < self.width and 0 <= point[1] < self.height:
                if self.mode == 'polygon':
                    self.pending.append(point.tolist())
                else:
                    self.box_start = point
                    self.preview = []
        elif event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP) and self.box_start is not None:
            self.preview = self.box(self.world(cursor), square=bool(flags & cv2.EVENT_FLAG_SHIFTKEY))
            if event == cv2.EVENT_LBUTTONUP:
                bounds = np.asarray(self.preview)
                # A click without a drag must never create a zero-area label.
                if np.all(bounds.max(0)-bounds.min(0) >= 1.):
                    self.polygons.append(self.preview)
                self.box_start = None
                self.preview = []

    def undo(self):
        if self.box_start is not None:
            self.box_start, self.preview = None, []
        elif self.pending:
            self.pending.pop()
        elif self.polygons:
            self.polygons.pop()

    def clear(self):
        self.polygons.clear()
        self.pending.clear()
        self.box_start, self.preview = None, []

    def rows(self):
        if self.box_start is not None or self.pending:
            raise ValueError('Thả chuột để chốt khung, hoặc Enter chốt polygon trước khi lưu.')
        result = []
        for polygon in self.polygons:
            coords = np.clip(np.asarray(polygon)/[self.width, self.height], 0, 1).ravel()
            result.append('0 '+' '.join(f'{value:.6f}' for value in coords))
        return result


def label(args):
    root = args.dataset.resolve()
    manifest = json.loads((root / 'manifest.json').read_text())
    mode = getattr(args, 'label_mode', 'box')
    window = ('Paddle face | drag box, Shift=square' if mode == 'box' else 'Paddle face | click polygon, Enter=add')
    window += ' | U undo, C clear, S save, N skip, Q quit'
    for item in manifest['images']:
        if item['reviewed'] and not args.review_all:
            continue
        original = cv2.imread(str(root/item['image']))
        if original is None:
            raise ValueError(f"Không đọc được ảnh: {item['image']}")
        height, width = original.shape[:2]
        scale = min(1., 1200/width, 850/height)
        canvas_size = (max(1, round(width*scale)), max(1, round(height*scale)))
        polygons = []
        label_path = root/item['label']
        if label_path.exists():
            for row in label_path.read_text().splitlines():
                coords = np.asarray(list(map(float, row.split()[1:]))).reshape(-1, 2)
                polygons.append((coords*[width, height]).tolist())
        editor = PaddleLabelCanvas(width, height, scale, polygons, mode)
        cv2.namedWindow(window)
        cv2.setMouseCallback(window, editor.mouse)
        print(item['image'], '| Kéo khung sát mặt vợt, Shift = vuông. U hoàn tác, C xoá khung, S lưu. Cuộn phóng to, chuột phải kéo ảnh.')
        while True:
            transform = np.array([[editor.scale, 0, editor.offset[0]],
                                  [0, editor.scale, editor.offset[1]]])
            vis = cv2.warpAffine(original, transform, canvas_size)
            for polygon in editor.polygons:
                cv2.polylines(vis, [editor.screen(polygon)], True, (0, 220, 255), 1)
            if editor.preview:
                cv2.polylines(vis, [editor.screen(editor.preview)], True, (0, 255, 0), 1)
            if editor.pending:
                points = editor.screen(editor.pending)
                cv2.polylines(vis, [points], False, (0, 255, 0), 1)
                for point in points:
                    cv2.circle(vis, tuple(point), 2, (0, 255, 0), -1)
            cv2.imshow(window, vis)
            key = cv2.waitKey(30) & 255
            if key in (13, 10) and len(editor.pending) >= 3:
                editor.polygons.append(editor.pending.copy()); editor.pending.clear()
            elif key == ord('r'):
                editor.scale, editor.offset, editor.pan_start = scale, np.zeros(2), None
            elif key == ord('u'):
                editor.undo()
            elif key == ord('c'):
                editor.clear()
            elif key == ord('s'):
                try:
                    rows = editor.rows()
                except ValueError as exc:
                    print(exc); continue
                label_path.write_text('\n'.join(rows) + ('\n' if rows else ''))
                item.update(reviewed=True, image_hash=digest(root/item['image']), label_hash=digest(label_path),
                            editor_mode=mode)
                # A dataset update may have added videos since this window
                # opened. Merge this review into the current manifest.
                latest = json.loads((root/'manifest.json').read_text())
                current = next(entry for entry in latest['images'] if entry['image'] == item['image'])
                current.update({key: item[key] for key in ('reviewed', 'image_hash', 'label_hash', 'editor_mode')})
                save_manifest(root, latest)
                break
            elif key == ord('n'):
                break
            elif key in (ord('q'), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                cv2.destroyAllWindows(); return
    cv2.destroyAllWindows()


def validate(root):
    root = Path(root)
    manifest = json.loads((root/'manifest.json').read_text())
    groups, counts = {}, {'train': 0, 'val': 0}
    positives = {'train': 0, 'val': 0}
    expected = set()
    for item in manifest['images']:
        image, label_path = root/item['image'], root/item['label']
        expected.add(image.resolve())
        if (not item.get('reviewed') or not label_path.exists()
                or item.get('image_hash') != digest(image) or item.get('label_hash') != digest(label_path)):
            raise ValueError(f"Ảnh/nhãn chưa được duyệt hoặc đã thay đổi: {item['image']}; chạy label.")
        split = item['split']
        if Path(item['image']).parts[:2] != ('images', split):
            raise ValueError('Split manifest không khớp thư mục.')
        if item['group'] in groups and groups[item['group']] != split:
            raise ValueError('Rò rỉ video giữa train và val.')
        groups[item['group']] = split
        counts[split] += 1
        rows = label_path.read_text().splitlines()
        for row in rows:
            values = list(map(float, row.split()))
            if (len(values) < 7 or len(values) % 2 != 1 or values[0] != 0
                    or not np.isfinite(values).all() or not all(0 <= v <= 1 for v in values[1:])):
                raise ValueError(f'Nhãn polygon không hợp lệ: {label_path}')
            polygon = np.asarray(values[1:], np.float32).reshape(-1, 2)
            if cv2.contourArea(polygon) <= 1e-8:
                raise ValueError(f'Polygon không có diện tích: {label_path}')
        positives[split] += bool(rows)
    actual = {p.resolve() for p in (root/'images').rglob('*') if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}}
    if actual != expected:
        raise ValueError('Có ảnh ngoài manifest hoặc thiếu ảnh: chuẩn bị/duyệt lại dataset.')
    if not all(counts.values()) or not all(positives.values()):
        raise ValueError('Train và val đều cần ảnh đã duyệt có vợt thật.')
    return counts


def train(args):
    root = args.dataset.resolve()
    print('Dataset đã duyệt:', validate(root))
    # The training loader must consume exactly the folders we just validated.
    (root/'data.yaml').write_text(yaml.safe_dump({'path': str(root), 'train': 'images/train',
                                                'val': 'images/val', 'names': {0: 'paddle_face'}}))
    from ultralytics import YOLO
    model = YOLO(args.model)
    if model.task != 'segment':
        raise ValueError('Dùng model -seg.pt để train mặt vợt.')
    if args.init_weights:
        initial = Path(args.init_weights)
        if not initial.is_file():
            raise ValueError(f'Không có trọng số khởi tạo tại {initial}')
        model.load(str(initial))
    model.train(data=str(root/'data.yaml'), epochs=args.epochs, imgsz=args.imgsz,
                batch=args.batch, device=args.device, workers=args.workers,
                project=str(ROOT/'runs'/'paddle'), name=args.name, patience=25,
                degrees=180, flipud=.5, scale=.25, mosaic=.3, close_mosaic=10)
    best = Path(model.trainer.best)
    metrics = YOLO(str(best)).val(data=str(root/'data.yaml'), imgsz=args.imgsz, device=args.device)
    output = ROOT/'models'/'paddle_best.pt'
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, output)
    print(f'Mask mAP50-95: {metrics.seg.map:.4f}; đã lưu {output}. Phân tích lại video để dùng model mới.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'label', 'check', 'train'])
    parser.add_argument('--dataset', type=Path, default=ROOT/'data'/'paddle_dataset')
    parser.add_argument('--videos', type=Path, default=ROOT/'data'/'videos')
    parser.add_argument('--val-video', type=Path)
    parser.add_argument('--video', type=Path, help='Chỉ bổ sung ảnh từ video này')
    parser.add_argument('--add-frames', type=int, default=0, help='Số ảnh bổ sung, chọn frame chưa có trong video --video')
    parser.add_argument('--max-per-video', type=int, default=60)
    parser.add_argument('--append', action='store_true', help='Chỉ trích video mới, giữ nguyên dataset/nhãn cũ')
    parser.add_argument('--append-split', choices=['train', 'val'], default='train')
    parser.add_argument('--review-all', action='store_true')
    parser.add_argument('--label-mode', choices=['box', 'polygon'], default='box',
                        help='box: kéo khung, Shift vuông; polygon: click từng điểm như trước')
    parser.add_argument('--model', default='yolo11s-seg.pt')
    parser.add_argument('--init-weights', help='Trọng số local để khởi tạo model -seg.yaml khi train offline')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--imgsz', type=int, default=1280)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--device', default='')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--name', default='paddle_face')
    args = parser.parse_args()
    if args.max_per_video <= 0:
        parser.error('--max-per-video phải > 0')
    if args.add_frames < 0:
        parser.error('--add-frames không được âm')
    if args.add_frames and (args.action != 'prepare' or not args.append or not args.video):
        parser.error('--add-frames cần prepare --append --video đường_dẫn_video')
    try:
        if args.action == 'check': print(validate(args.dataset.resolve()))
        else: {'prepare': prepare, 'label': label, 'train': train}[args.action](args)
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
