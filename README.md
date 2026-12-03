# 🏓 Pickleball VAR – đồ án khởi đầu

Hệ thống xem lại video hỗ trợ trọng tài Pickleball với **2 camera cố định**:

| Camera | Vai trò | Vì sao |
|---|---|---|
| **top** (trên cao quay xuống) | Xác định **VỊ TRÍ** bóng / chân trên mặt sân | Ít méo phối cảnh, đo khoảng cách tới vạch chính xác nhất |
| **side** (góc thường) | Bắt **THỜI ĐIỂM** bóng chạm đất | Thấy được chuyển động lên/xuống của bóng (đổi chiều theo trục dọc) |

> Ý tưởng cốt lõi: tại khoảnh khắc bóng chạm đất, độ cao Z = 0 nên **Homography mặt sân hợp lệ cho cả 2 camera**.
> Camera side cho biết *khi nào* bóng nảy, camera top cho biết *ở đâu* → ghép lại ra phán quyết IN/OUT, và nếu 2 camera lệch nhau > 25 cm thì hệ thống tự gắn cờ "cần xem lại".

---

## 1. Cài môi trường (làm 1 lần)

Cần **Python 3.10–3.12**. Giải nén zip, mở terminal trong thư mục dự án:

**Windows**: bấm đúp `setup.bat` (hoặc chạy trong cmd)  
**Linux / macOS**: `bash setup.sh`

Script tự tạo `.venv`, tự nhận GPU NVIDIA (cài torch CUDA, mặc định `cu128`; nếu card/driver cũ đặt `TORCH_CUDA=cu126` trước khi chạy), cài toàn bộ thư viện rồi chạy `scripts/check_env.py` để kiểm tra.
Dùng conda: `conda env create -f environment.yml`.

> Không có GPU rời? Vẫn chạy được mọi bước trừ **train** (rất chậm trên CPU) → dùng `notebooks/train_colab.ipynb` (Colab miễn phí).

Kích hoạt môi trường: `.venv\Scripts\activate` (Windows) / `source .venv/bin/activate` (Linux, macOS).

## 2. Cách dùng

### Giao diện quy trình VAR bằng Streamlit
```
run_app.bat        (Windows)        bash run_app.sh      (Linux/macOS)
```
7 tab đi đúng quy trình: **Video → Frame → Gán nhãn → Train → Sân → Phân tích → Trọng tài**.

### Giao diện phân tích trận đấu (React)
Frontend và backend được tách riêng: `frontend/` (React + Vite) và `backend/` (FastAPI). Tại thư mục gốc, cài backend một lần:
```bash
python -m pip install -r backend/requirements.txt
```
Mở hai terminal trong thư mục dự án:
```bash
# Terminal 1 — API phân tích
python -m uvicorn backend.app.main:app --reload

# Terminal 2 — giao diện React
cd frontend
npm install
npm run dev
```
Mở địa chỉ Vite hiển thị trong terminal (thường là `http://localhost:5173`). Chọn camera và chế độ **Đơn/Đôi**, sau đó chọn video: hệ thống tự tải lên và bắt đầu phân tích, không cần nút chạy riêng. Trong khi xử lý, giao diện hiển thị tuần tự khung hình AI vừa phân tích với khung người chơi và điểm bóng đánh dấu; khi hoàn tất, video gốc có thể phát lại cùng các dấu nhận diện theo thời gian. Chế độ Đơn ghép P1/P2 ở hai nửa sân; chế độ Đôi ghép P1/P2 và P3/P4. Bảng bên cạnh cập nhật dần số lần chạm, bóng nảy và sự kiện; heatmap tổng hợp sau khi phân tích xong. Số lần chạm dựa trên đổi hướng bóng kết hợp vị trí cổ tay; đây là kết quả hỗ trợ, không thay thế việc xem lại video. Heatmap cần hiệu chuẩn sân cho camera đã chọn.

### Hoặc dùng dòng lệnh
```bash
# 0) Bỏ video vào data/videos/top/ và data/videos/side/
python scripts/01_extract_frames.py --cam all --stride 6        # trích frame
python scripts/02_prelabel.py --cam all                         # gán nhãn tự động (model COCO) để đỡ phải click
python scripts/03_label_ball.py --cam top                       # duyệt/sửa nhãn: 1 cú click / quả bóng
python scripts/03_label_ball.py --cam side
python scripts/04_prepare_dataset.py                            # gộp 2 camera -> dataset YOLO (tách train/val theo khối thời gian)
python scripts/05_train.py                                      # train, imgsz=1280 -> models/ball_best.pt
python scripts/06_calibrate_court.py --cam top                  # click điểm mốc sân (1 lần / camera)
python scripts/06_calibrate_court.py --cam side
python scripts/07_analyze_video.py --side data/videos/side/tran1.mp4 --top data/videos/top/tran1.mp4 --name tran1 --save-video --sqlite
python scripts/08_make_zip.py code                              # đóng gói zip (code | dataset | all)
```

### Vòng lặp gán nhãn nhanh (khuyến nghị)
1. Gán nhãn ~300–500 ảnh đầu (dùng pre-label COCO để có sẵn gợi ý) → train thử 30–50 epoch.
2. Pre-label phần còn lại bằng **chính model vừa train**: `python scripts/02_prelabel.py --cam top --model models/ball_best.pt --classes 0 --force`
3. Duyệt nhanh (bấm `d` liên tục, chỉ sửa ảnh sai) → train lại. Lặp 2–3 vòng là đủ ~2.000+ ảnh/camera.

## 3. Cấu trúc thư mục
```
configs/project.yaml     mọi tham số (stride, imgsz, ngưỡng sự kiện...) – sửa ở đây
data/videos/{top,side}/  <-- BỎ VIDEO VÀO ĐÂY
data/frames/ prelabels/ labels/ dataset/ calibration/
models/                  ball_best.pt sau khi train
outputs/<tên>/           result.json, match.db, *_annotated.mp4
pickvar/                 court.py (Homography, IN/OUT, Kitchen) · tracker.py (Kalman) · events.py (nảy/chạm/lỗi chân/ghép 2 cam)
                         detectors.py (YOLO bóng + pose) · pipeline.py · viz.py · store.py (JSON/SQLite)
scripts/                 01…08 + check_env.py
app/streamlit_app.py     giao diện web
tests/test_core.py       kiểm thử phần lõi:  python tests/test_core.py
tests/test_web_api.py    kiểm thử gán đội và heatmap: python tests/test_web_api.py
```

## 4. Cách hệ thống ra phán quyết
- **Bóng**: YOLO (imgsz 1280) → Kalman + cổng liên kết, loại vật đứng yên, nội suy tối đa 8 frame mất bóng.
- **Bóng chạm đất (camera side)**: tọa độ y của bóng đạt cực đại rồi đổi chiều; thời điểm tính **dưới mức frame** bằng giao điểm 2 đường thẳng fit trước/sau điểm nảy.
- **Bóng chạm đất (camera top)**: chỉ dựa vào mất tốc độ ngang → độ tin cậy thấp, dùng làm dự phòng/đối chiếu.
- **IN/OUT**: chiếu điểm chạm xuống sân bằng Homography → khoảng cách có dấu tới biên; bóng chạm vạch = IN; cách vạch < 4 cm thì gắn cờ **"sát vạch"**.
- **Vợt chạm bóng**: bóng đổi hướng/tăng tốc đột ngột **và** có cổ tay người chơi ở gần.
- **Lỗi Kitchen**: volley (chưa nảy) mà cổ chân nằm trong/sát vùng NVZ → báo **ứng viên** để trọng tài xem lại (không tự kết luận).

## 5. Lưu ý quan trọng để đạt độ chính xác cao
- **FPS**: quay **≥60 fps (tốt nhất 120)**. Bóng bay ~10–20 m/s: ở 30 fps mỗi frame bóng đi 30–60 cm nên không thể bắt khoảnh khắc chạm đất chính xác tới vài cm.
- **Camera cố định** (chân máy chắc, khóa zoom/lấy nét/phơi sáng). Nếu camera xê dịch thì phải hiệu chuẩn lại.
- **Méo ống kính**: camera góc rộng/action cam làm vạch cong → sai số Homography vượt vài cm. Dùng chế độ "Linear/không méo" hoặc undistort trước khi dùng.
- **Hiệu chuẩn**: click ≥8 điểm trải đều khắp sân, xem bảng sai số từng điểm (cm) và ảnh overlay; mục tiêu RMS < 3 cm.
- **Đồng bộ 2 camera**: bắt đầu quay cùng lúc rồi vỗ tay/chớp đèn; ước lượng `--offset` bằng cách so một cú giao bóng ở 2 video. Sai lệch 1 frame ở 60 fps = ~17 ms.
- **Phán quyết mang tính hỗ trợ**: kết quả có cờ `close_call` / `needs_review` thì trọng tài quyết định.

## 6. Hướng phát triển tiếp theo
1. Đo thời gian thật `--offset` tự động (tương quan âm thanh tiếng bóng nảy).
2. Hiệu chuẩn stereo 2 camera → **tam giác hóa 3D** (Z = 0 chính xác thay vì suy luận từ quỹ đạo).
3. Thay YOLO bằng **TrackNet** (dùng chuỗi 3 frame, tốt hơn khi bóng mờ).
4. Pose có điểm **mũi giày/gót** (RTMPose Halpe-26 / wholebody) thay cho cổ chân khi xét lỗi Kitchen.
5. Phân loại điểm nảy bằng mô hình học máy (huấn luyện trên các pha bạn đã gán nhãn) để bớt báo nhầm với cú đánh sát đất.
6. Tính điểm trình độ từ chuỗi tọa độ đã lưu trong `match.db` (bảng `ball`, `player`, `event`).
