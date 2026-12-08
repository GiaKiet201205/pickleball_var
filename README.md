# 🏓 Pickleball VAR – đồ án khởi đầu

**Video-only court + bounce MVP:** [Quick start / hướng dẫn](docs/VIDEO_BOUNCE_MVP.md). Run `python -m pickvar.video_bounce --video input.mp4 --court-only` to test court recognition without weights. For contact candidates, add `--model models/ball_best.pt` instead of `--court-only`. No camera setup or IN/OUT decision is required.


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
Mở địa chỉ Vite hiển thị trong terminal (thường `http://localhost:5173`). Chọn góc Side/Top hoặc tự nhận, chọn Đơn/Đôi rồi chọn video. **Chọn video sẽ tải file lên và chạy phân tích toàn bộ**, có thanh tiến độ **0–100%**. Video phát và tua bình thường trong khi AI xử lý nền; không tự dừng hay tua video để đợi AI. Kết quả xuất hiện ở các khung đã xử lý; sau 100% có thể xem lại toàn bộ với kết quả theo đúng khung hình.

Khi chọn video khác hoặc đóng phiên, tác vụ cũ được hủy ở backend; tác vụ còn xếp hàng được bỏ qua và file upload tạm được dọn. Mỗi tab có mã phiên và thứ tự lựa chọn để upload cũ hoàn tất muộn không thay thế video mới. Nếu bộ xử lý đang phục vụ tab khác, giao diện ghi rõ vị trí hàng đợi. Sau khi cập nhật cơ chế này cần khởi động lại backend một lần; giao diện kiểm tra phiên bản API để tránh gửi tiếp vào backend cũ không hỗ trợ hủy.

Luồng upload đã được khôi phục về phân tích trước với phần trăm tiến độ; không dùng bộ bám màu trong trình duyệt hay WebSocket theo khung đang phát cho video file. P1–P4 được gán trong một bộ theo dõi xuyên suốt video, dùng cùng ID cho thống kê và bản phát lại, không xếp lại số theo vị trí trái/phải ở mỗi khung. Model đã train và dữ liệu gán nhãn được giữ nguyên.

Side chỉ xét nửa sân gần từ lưới đến đường cuối sân và bỏ góc phụ; Top xét toàn sân. Người chơi dùng chấm/số nhỏ, bóng giữ hình thật và đường đi mảnh từ kết quả đã phân tích.

#### Xem lại VAR tạm trong phiên (React)

Sau khi chọn video, AI bắt đầu phân tích file. Bấm **Phát** để xem video bình thường trong khi AI xử lý nền; việc lưu đoạn VAR theo thời gian phát video.

- Mỗi mốc **05:00, 10:00, 15:00…** tự lưu trọn **5 phút ngay trước mốc**, thành các đoạn liên tiếp **00:00–05:00**, **05:00–10:00**, **10:00–15:00**… Tạm dừng không tính thêm thời gian; tua qua mốc không tạo đoạn và phát lại cùng mốc không lưu trùng.
- Bấm **Lưu 5 phút vừa rồi** để lưu thủ công ngay tại vị trí hiện tại. Nếu video mới phát chưa đủ 5 phút, lưu từ đầu video đến vị trí đó. Chọn một đoạn để xem lại; video chính tạm dừng.
- Xem lại với tốc độ **0.25×–2×**, lặp đoạn, thanh tua riêng và tiến/lùi một khung theo FPS phân tích (tạm dùng 30 fps khi chưa có dữ liệu FPS). Khung nhận diện chỉ xuất hiện ở phần đã có kết quả AI.
- **Phóng to 1×–6×**, chọn **Kéo hình** để di chuyển vùng xem; **Về toàn cảnh** để đặt lại. Hình video, khung AI và nét vẽ phóng to cùng nhau.
- Chọn **Đường thẳng / Vòng tròn / Mũi tên** rồi kéo trên khung xem lại. Video tạm dừng khi vẽ; nét gắn với thời điểm khung hình, không đi theo bóng sang các khung khác. Có nút xóa nét của khung hiện tại; tối đa 128 nét mỗi đoạn.
- **Đánh dấu video chính** hoặc **Đánh dấu khung đang xem** để ghim một tình huống với thời gian chính xác. Chọn dấu trong danh sách hoặc trên thanh mốc để quay lại; nếu chưa có đoạn chứa tình huống, giao diện mở khối 5 phút tương ứng từ video gốc. Tối đa 100 dấu gần nhất trong phiên.
- Mỗi tình huống có nhãn, ghi chú và **quyết định trọng tài do người dùng nhập**: Chưa xem / IN / OUT / Lỗi Kitchen / Lỗi khác / Chưa đủ bằng chứng. Đây chưa phải chức năng AI tự kiểm tra lỗi.
- Nút **Bật / tắt toàn màn hình** mở bảng VAR. Bấm vào khung xem lại rồi dùng **Space** để phát/dừng, **←/→** để lùi/tiến khung, **M** để đánh dấu. Phím tắt không can thiệp khi đang nhập ghi chú.
- Chỉ giữ tối đa **24 đoạn gần nhất** dưới dạng mốc thời gian trên video gốc, không mã hóa hay ghi thêm file đoạn ngắn, không lưu danh sách vào localStorage hoặc cơ sở dữ liệu.
- **Đóng phiên · Xóa các đoạn VAR**, chọn video khác, tải lại trang hoặc đóng trang sẽ xóa danh sách, dấu tình huống, nét vẽ và quyết định trọng tài. Video nguồn trên thiết bị không bị xóa. Cơ chế file tạm phục vụ phân tích AI vẫn được backend dọn khi tác vụ phân tích kết thúc.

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

### Nhận diện người ở góc trên cao

Chọn camera **Top** cho video nhìn thẳng xuống sân. Nguồn nhận diện chính là model người tổng quát `yolo11m.pt`; `models/player_top_best.pt` chỉ bổ sung người bị bỏ sót, không thay nguồn chính khi file tồn tại. Vùng sân và vị trí tương đối được tìm lại từ ảnh của video hiện tại. Mỗi lần tải video tạo bộ bám mới; nhận diện không cần giữ hai video mẫu trong thư mục. Các tham số nằm trong `analyze.player` của `configs/project.yaml`.

17 ảnh top trong `data/player_dataset/top_reviewed_boxes.json` đã được kiểm tra và bổ sung đủ 4 người/ảnh. Chuẩn bị dữ liệu và train lại:

```bash
python scripts/10_prepare_top_player.py
python scripts/09_train_player.py --data data/player_top_dataset/data.yaml --model models/player_best.pt --epochs 20 --imgsz 640 --batch 4 --topdown --name player_top_train --output player_top_candidate.pt
python scripts/11_evaluate_player.py --model models/player_top_candidate.pt --pipeline
python scripts/12_check_player_video.py --video data/videos/top/tran1.mp4 --model models/player_top_candidate.pt
```

Chỉ thay `player_top_best.pt` bằng candidate sau khi kiểm tra các khung người và so sánh kết quả. Tập kiểm tra hiện tại có 3 ảnh cùng clip với tập train; cần thêm clip/sân khác để đánh giá khả năng tổng quát. Báo cáo số khung có đủ 4 nhãn đo độ liên tục, còn khung có đúng người hay không cần đối chiếu video.

Camera Top quét thêm hướng/vùng ảnh khi thiếu người, gộp khung lặp từ các hướng và kiểm tra màu nền quanh ứng viên để giảm việc gán bóng đổ thành người khác. Phép kiểm tra bóng đổ chỉ hoạt động khi nền màu đủ đồng nhất. Khôi phục bằng nền video được tắt mặc định. ID được giữ qua khoảng hụt ngắn bằng optical flow; nhãn P1–P4 ưu tiên người đang hiện diện. Không tạo thêm người chỉ để đủ 4 khung. Người ra ngoài ảnh có thể không còn khung hiển thị.

Video tải lên không tự dùng hiệu chuẩn của video trước, kể cả cùng độ phân giải. Nhận diện người vẫn chạy khi chưa hiệu chuẩn. Sân tương đối tự tìm không dùng để phán quyết IN/OUT. Với đúng camera cố định đã hiệu chuẩn, CLI có thể bật `--reuse-calibration`; Streamlit có lựa chọn tương ứng.

Ở góc Side, vị trí chân và vùng sân được dùng để chọn người chơi. Các mẫu đầu của chính video giúp ước lượng sân khi người che vạch; một người đứng ngoài biên cạnh lưới không tự chiếm P1/P2. Người chơi đã được xác nhận vẫn có thể được bám khi chạy ra ngoài biên. Ứng viên ngoài sân chỉ được nối với ID đã biết khi vị trí trên sân phù hợp, không tạo ID mới cho trọng tài. Góc Top kiểm tra kích thước tương đối của bbox và đối chiếu ứng viên nhỏ với detection bóng; ID bóng đổ đã nhận nhầm được loại lại sau khi bám.

Dấu bóng là một vòng rỗng viền mỏng, không tô kín điểm ảnh bóng. Video xuất mặc định không vẽ vệt bóng hoặc vòng sự kiện chồng lên bóng. Công cụ kiểm tra dùng cùng bộ lọc sau bám với API; thêm `--view side --mode singles` khi kiểm tra góc Side đánh đơn, và dùng `--start`/`--duration` để kiểm tra một đoạn ngắn.

Đánh giá trên sân/video khác, không dùng số lượng 4 khung làm bằng chứng nhận đúng người:

```bash
python scripts/12_check_player_video.py --video data/videos/top/new_clip.webm --output outputs/new_clip_check
python scripts/13_check_cross_scene.py --annotations data/player_validation/hawaii_drone.json --result outputs/general_players/cross_scene
```

Nhãn kiểm tra cần khớp đúng video nguồn. Manifest ghi rõ clip có được dùng train trọng số hoặc điều chỉnh thuật toán hay không. Khi mở rộng dataset, chia train/val/test theo video/sân; các frame của cùng một clip không chứng minh độ chính xác trên sân mới. Model bbox không cung cấp cổ tay/mắt cá chân; vị trí suy ra từ bbox được lưu riêng và không coi là khớp cơ thể thật.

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
- **Vợt chạm bóng**: mặt vợt được model segmentation nhận diện, gán được cho người chơi và ở gần vị trí chạm suy ra từ chuyển động bóng đo được trước/sau, kèm đổi hướng/thay đổi tốc độ. Các frame cùng một cú đánh được gộp thành một sự kiện. Thiếu model vợt thì không suy đoán lần chạm từ cổ tay.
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


## 7. Train mặt vợt và đếm chạm theo người

Pipeline đọc `models/paddle_best.pt` ở mỗi lần bắt đầu phân tích. Model phải là **segmentation**, một class `paddle_face`. Chỉ khoanh mặt vợt, không khoanh cả cánh tay/cán vợt. Không tạo class P1/P2: chủ vợt được gán lúc chạy bằng cổ tay thật hoặc khoảng với tới của bbox người. Khi hai người quá gần và không rõ chủ vợt, hệ thống bỏ qua thay vì cộng nhầm. UI hiển thị đường mặt vợt cùng màu chủ vợt.

Hiện repo chưa có trọng số/nhãn mặt vợt đã được kiểm chứng. Công cụ dưới đây chuẩn bị dữ liệu và nối model sau train vào hệ thống; **chưa thể khẳng định train xong sẽ đếm chính xác mọi video**. Train detector vợt và đánh giá sự kiện chạm là hai việc khác nhau.

### Chuẩn bị và gán nhãn

Đặt video nhiều sân/góc quay/ánh sáng/trang phục khác nhau trong `data/videos`. Giữ riêng video kiểm tra chưa dùng train hoặc chỉnh thuật toán. Tập val được chia theo nguyên video, không trộn các frame cùng video sang train. Nếu có nhiều clip cùng trận/camera, gom chúng về cùng một phía train hoặc val; script chỉ tự phát hiện bản sao nội dung chính xác.

```bash
.venv/bin/python scripts/14_paddle.py prepare --max-per-video 60
.venv/bin/python scripts/14_paddle.py label
.venv/bin/python scripts/14_paddle.py check
```

Dataset là bộ ảnh đã trích, không tự cập nhật khi thêm file vào `data/videos`. Khi có video mới, chạy:

```bash
.venv/bin/python scripts/14_paddle.py prepare --append --max-per-video 60
.venv/bin/python scripts/14_paddle.py label
```

`--append` chỉ trích các video có nội dung chưa có trong manifest, giữ nguyên ảnh/nhãn/split cũ và mặc định thêm vào train. Chạy lại không tạo ảnh trùng. `label` chỉ mở ảnh chưa được duyệt; `label --review-all` mở cả ảnh cũ để chỉnh lại. Cần đóng rồi mở lại cửa sổ label để thấy ảnh vừa thêm. Chưa gán nhãn cho ảnh mới thì `check`/train/export Colab vẫn yêu cầu duyệt đủ. Nếu muốn thêm video mới vào val, dùng `--append-split val`; các split cũ không đổi. Bộ hiện tại có 160 ảnh từ 4 video; video Danang Open có 90 ảnh sau hai lần bổ sung.

Có thể chọn rõ video val bằng `--val-video "data/videos/top/ten_video.webm"`. Nếu muốn tạo bộ độc lập từ đầu, dùng `--dataset data/paddle_dataset_v2`; để bổ sung vào bộ đang gán nhãn, dùng `prepare --append`. Mặc định 60 ảnh/video chỉ là tập khởi đầu; bổ sung ảnh ở trước/trong/sau các cú đánh, vợt xa/nhỏ/mờ, bị che một phần và các ảnh âm như bóng, bóng đổ, vạch sân, biển quảng cáo. Gán tất cả mặt vợt nhìn thấy đủ rõ; ảnh vợt không thể xác định được biên nên loại khỏi tập thay vì gán bừa. Đừng chỉ lấy một clip rồi kỳ vọng tổng quát sang mọi sân.

Muốn thêm ảnh từ video **đã có** trong dataset, chỉ định video và số ảnh bổ sung:

```bash
.venv/bin/python scripts/14_paddle.py prepare --append --video "data/videos/side/ten_video.webm" --add-frames 30
```

Thay đường dẫn bằng video muốn lấy thêm. Công cụ chọn frame mới trong những khoảng chưa được lấy mẫu, không trùng frame cũ; giữ nguyên split, ảnh và nhãn đã có. Chạy lại lệnh này sẽ **thêm tiếp** 30 ảnh nữa, không phải đặt tổng thành 30. Ảnh mới cần được gán nhãn trước khi train/export Colab.

Cửa sổ gán nhãn mặc định dùng **khung kéo thả**: giữ chuột trái ở một góc mặt vợt → kéo sang góc đối diện → thả để chốt khung; không cần Enter. Giữ **Shift** lúc kéo/thả để tạo hình vuông. **Cuộn chuột** phóng to tại con trỏ, **giữ chuột phải kéo** để di chuyển ảnh, **R** về toàn cảnh. **U** hoàn tác khung cuối, **C** xoá mọi khung trên ảnh đang mở, **S** lưu và chuyển ảnh, **N** bỏ qua không lưu, **Q** thoát. S với 0 khung xác nhận đây là ảnh âm. Nhãn cũ vẫn được mở nguyên dạng; U/C chỉ sửa trong bộ nhớ đến khi bấm S. `label --review-all` mở lại ảnh đã lưu. Cách khoanh từng điểm cũ vẫn có bằng `label --label-mode polygon` (Enter chốt polygon). Khung kéo được lưu thành polygon 4 góc để giữ tương thích train/Colab hiện tại; đây là vùng bao hình chữ nhật, có thể chứa nền và không phải mask sát biên mặt vợt. Nếu cần đánh giá mask chính xác, dùng polygon sát biên. Chỉ đổi cách vẽ chưa bảo đảm tăng mAP. Manifest lưu hash ảnh/nhãn và chặn train khi dữ liệu chưa duyệt hoặc bị sửa sau duyệt.

### Train và dùng model

```bash
.venv/bin/python scripts/14_paddle.py train --device 0 --imgsz 1280 --batch 4 --epochs 100
```

Máy không có CUDA: đổi thành `--device cpu --batch 1 --workers 0` (chậm). Lần đầu Ultralytics cần tải `yolo11s-seg.pt` nếu máy chưa có. Hết VRAM thì giảm batch trước. Script kiểm tra nhãn, train, chạy val và chép best vào `models/paddle_best.pt`. Tham số `--model` có thể trỏ đến checkpoint segmentation sẵn có. Cách train/val segmentation: [tài liệu Ultralytics](https://docs.ultralytics.com/tasks/segment/).

Khởi động lại backend/frontend nếu đang dùng tiến trình cũ, rồi **phân tích lại** video; kết quả cũ không tự thay đổi. Tổng chạm bằng tổng `hit_count` của người đã gán được P; sự kiện chưa gán được P nằm trong `unassigned_hits` và không tăng tổng. Không cộng dồn theo số lần frontend polling. Lịch sử chỉ hiện các sự kiện chạm đã có chủ.

### Kiểm chứng sau train

Dùng video kiểm tra từ trận/sân chưa xuất hiện trong train/val. Ghi nhãn thủ công thời điểm chạm và P tương ứng; đối chiếu từng sự kiện trong JSON kết quả. Đo số chạm đúng, thừa, thiếu và sai chủ, ngoài mAP mask của detector. Không dùng mAP vợt làm bằng chứng rằng số lần chạm đúng. Có thể dùng `scripts/15_evaluate_contacts.py` bên dưới để ghép sự kiện theo thời gian/chủ vợt.

Trên web, sau phân tích bấm **Tải kết quả JSON**. Tạo `contacts.csv` với thời gian video và nhãn P đúng đã kiểm tra:

```csv
t,player_label
1.233,P1
1.600,P2
```

```bash
.venv/bin/python scripts/15_evaluate_contacts.py --truth contacts.csv --result result.json --tolerance 0.1 --output outputs/contact_metrics.json
```

Mỗi nhãn chỉ ghép được với tối đa một dự đoán có cùng P và lệch không quá ngưỡng giây. Báo cáo gồm precision/recall/F1, chạm thừa/thiếu, sai số thời gian và sai số số lượng theo người. Sai chủ bị tính là một lần thiếu cho chủ đúng và một lần thừa cho chủ sai. Chuẩn hóa P theo từng video trước khi đối chiếu.

Một cú chạm hiện cần bóng đo được trước và sau (cách nhau tối đa 2 frame mỗi phía), mặt vợt đo được trong các frame lân cận thời điểm chạm và đủ bằng chứng đổi quỹ đạo. Bóng mất nét/che khuất, chạm giữa hai frame, đánh tiếp gần như cùng hướng, hoặc bóng và vợt chồng hình nhưng khác độ sâu vẫn có thể gây bỏ sót/báo nhầm. Quay 60–120 fps và phơi sáng ngắn giúp thu đủ bằng chứng; video đã quay 30 fps không thể khôi phục chắc chắn khoảnh khắc không được ghi lại.

Viền bóng trên web lưu **mỗi frame**, dùng `mediaTime` của frame đã giải mã thay cho nhịp 10 Hz. Detection hiển thị tọa độ đo trực tiếp; dự đoán Kalman không được vẽ như bóng thật trong lúc xử lý. Kết quả cuối dùng track đã làm sạch, gồm nội suy ngắn được đánh dấu `ball_state=interp`. Mất detection dài vẫn cần cải thiện dữ liệu/model bóng; đổi thời gian viền không giải quyết được thiếu quan sát.


## 8. Train mặt vợt trên Google Colab

Sau khi sửa và lưu xong nhãn, tự chạy trên máy:

```bash
.venv/bin/python scripts/17_export_paddle_colab.py
```

Lệnh chỉ kiểm tra nhãn và đóng gói, không train. Upload `outputs/paddle_colab.zip` vào **My Drive/pickleball_var/paddle/**. Mở `notebooks/train_paddle_colab.ipynb` tại https://colab.research.google.com bằng **File → Upload notebook**, chọn **Runtime → Change runtime type → GPU**, rồi tự chạy các cell theo thứ tự. Notebook không yêu cầu upload video gốc, model cũ hay toàn bộ dự án.

Notebook dùng `yolo11s-seg.pt`, kiểm tra dữ liệu trước train, lưu `last.pt`, `best.pt` và `results.csv` lên Drive sau mỗi epoch hoàn thành. Dữ liệu được giải nén trên ổ Colab để tránh đọc từng ảnh qua Drive. Kết quả cuối và báo cáo val nằm trên Drive; tải `pickleball_var/paddle/paddle_best.pt` về `models/paddle_best.pt` rồi phân tích lại video.

Nếu phiên bị ngắt: mở lại notebook, chọn GPU, đặt **RESUME=True**, giữ nguyên **RUN_NAME** và file zip, chạy lại các cell. Notebook kiểm tra hash zip để tránh chạy tiếp bằng dataset khác và dùng checkpoint epoch gần nhất. Trước khi epoch đầu hoàn thành chưa có checkpoint để khôi phục. Lần train dữ liệu mới thì đổi RUN_NAME và giữ RESUME=False.

Train chạy trên máy Google nên không dùng CPU/GPU máy cá nhân. Tuy nhiên, **Colab miễn phí không bảo đảm tiếp tục khi tắt máy/đóng trình duyệt**; phiên có thể bị ngắt hoặc hết thời hạn. Colab Pro+ có hỗ trợ chạy nền theo điều kiện gói và số compute units. Xem [FAQ chính thức của Google](https://research.google.com/colaboratory/faq.html). Việc lưu checkpoint giúp chạy tiếp; không bảo đảm phiên sẽ không bị ngắt.


## 9. Tốc độ phân tích video dài

Backend web giữ cửa sổ ngắn cho thống kê trực tiếp, chốt sự kiện cũ một lần thay vì tính lại toàn bộ đoạn đã xử lý mỗi 1,5 giây. Số liệu cuối vẫn được tính trên toàn bộ track. Vị trí bóng và vợt vẫn được nhận diện từng frame; thay đổi này không giảm FPS đầu vào. Web cũng tắt ảnh JPEG preview trên đĩa vì giao diện dùng video gốc và annotations.

`analyze.device` để trống sẽ để detector tự chọn thiết bị. Máy cần CUDA hoạt động mới dùng được GPU NVIDIA; việc đã train trên GPU Colab không khiến phân tích trên máy cá nhân chạy GPU. Có thể kiểm tra tại terminal dự án:

```bash
.venv/bin/python -c "import torch; print(torch.cuda.is_available())"
nvidia-smi
```

Nếu CUDA không dùng được, pipeline giới hạn `analyze.cpu_threads: 4` để tránh quá nhiều luồng tranh CPU. Có thể chỉnh tham số này phù hợp máy, rồi khởi động lại backend. Với CUDA, bóng/người/vợt/pose dùng FP16 ở các model hỗ trợ. CPU không dùng FP16.

JSON kết quả có `meta.processing_seconds`, `meta.processing_fps` và `meta.timing_seconds` (ball, players, paddles, live_updates) để xác định bước chậm. Thời gian tổng còn gồm nạp model, đọc video, hiệu chuẩn ban đầu và tổng hợp cuối; các số theo bước không nhất thiết cộng bằng tổng. Các số này chưa gồm upload/serialization kết quả HTTP.

Muốn nhanh hơn nữa có thể thử giảm kích thước ảnh/model hoặc tăng pose_stride, nhưng cần đối chiếu bỏ sót người, bóng và vợt nhỏ. Không nên tăng stride bóng/vợt cho mục tiêu đếm chạm nhanh nếu chưa đánh giá mất sự kiện. Không có cam kết thời gian thực khi CPU chưa đủ sức cho nhiều detector trên từng frame; với máy chỉ có CPU, chạy phân tích trên máy có GPU là phương án tăng tốc cần cân nhắc.


### Đồng bộ vòng tròn bóng và xác nhận chạm nhanh

Overlay chọn annotation của khoảng hiển thị frame theo PTS (không chọn frame tương lai vì có timestamp gần hơn). Vòng render giữ `mediaTime` của frame đã trình bày và không bị khởi động lại mỗi lần polling annotations. Kết quả web chỉ vẽ vòng tròn ở điểm bóng được detector đo; không vẽ dự đoán/nội suy như bóng đã quan sát. Vì vậy khi model thật sự mất bóng, vòng tròn có thể tạm ẩn thay vì nằm lệch ở vị trí suy đoán.

Cả Top và Side có tìm lại bóng trong ROI khi lượt quét toàn ảnh hụt gần track, và quét cận mặt vợt khi bóng đo được tới gần người nhưng chưa thấy vợt. Hai tùy chọn `ball_local_recovery`/`paddle_local_recovery` có thể tắt trong cấu hình nếu cần so tốc độ; quét bổ sung có chi phí suy luận.

Đếm chạm dùng cả điểm đổi chuyển động đo trực tiếp và giao gần nhất của hai đoạn chuyển động bóng đo được trước/sau một khoảng che ngắn. Vợt không còn phải trùng chính xác frame bóng đo được; hệ thống đối chiếu trong cửa sổ lân cận ngắn, giới hạn khoảng mất bóng, sai số giao và độ mơ hồ chủ vợt, rồi gộp ứng viên cùng cú đánh. Không dùng quỹ đạo hoàn toàn dự đoán để xác nhận chạm và không cộng từ bóng gần cơ thể khi chưa có vợt.

Các sự kiện này vẫn là ước tính từ ảnh 2D. Model có thể hụt vợt/bóng hoặc hai vật chồng hình nhưng khác độ sâu; không có bảo đảm nhận đủ mọi cú chạm. Đánh giá riêng theo `scripts/15_evaluate_contacts.py` với nhãn thời điểm/chủ vợt trên cả hai góc quay trước khi dùng số đếm làm kết luận.


Khi model mặt vợt bỏ sót, vùng cận bóng có thể dùng detector vợt tennis tổng quát sẵn có để đề xuất bbox vợt; chỉ xét đề xuất này với đổi hướng đủ mạnh và chủ vợt không mơ hồ. Khi mặt vợt bị mờ, một nhánh yếu hơn yêu cầu ít nhất hai quan sát vợt thuộc người đó trong cửa sổ ngắn, cổ tay thật độ tin cậy cao đang vung, bóng đo được sát cổ tay và quỹ đạo đổi mạnh. Hai nhánh này được ghi `confidence=low` và hiện **cần kiểm tra** trong lịch sử; không coi bbox đề xuất là mask chính xác hoặc khớp cơ thể giả là quan sát thật. Tổng và từng người cùng bao gồm các sự kiện ước tính này; cần xem lại sự kiện low trước khi dùng số đếm làm thống kê chuẩn.

Bộ lọc nền so mẫu ảnh từ đầu chính video và xử lý cả thay đổi độ sáng của intro/fade để tránh coi logo đứng yên là bóng. Frame trùng hình không được diễn giải riêng thành cú chạm chỉ vì vận tốc đo tức thời gần 0. Các bước quét lại và gợi ý yếu hơn vẫn có thể nhận nhầm/bỏ sót; số đếm cần được đánh giá theo nhãn chạm thật trên video mới.


### Bản đồ di chuyển khi chưa hiệu chuẩn

Kết quả web có `heatmap_space`: `court_meters` khi đã hiệu chuẩn, `normalized_court` khi dùng tọa độ tương đối `scene_xy` của sân được nhận diện, hoặc `unavailable` khi chưa đủ dữ liệu. Bản đồ tương đối hiển thị nhãn **ƯỚC LƯỢNG**, không thay đổi `meta.calibrated`, không bật IN/OUT và không dùng tọa độ bbox toàn ảnh để giả làm vị trí trên sân. Các khung người chỉ dự đoán hoặc tọa độ lỗi không được tính thành điểm nóng. Kết quả cũ chưa lưu heatmap tương đối cần phân tích lại video.


### Dùng lại các điểm hiệu chuẩn đã chấm trên web

Chấm điểm trong script 06 là hiệu chuẩn cho một góc quay, không train model. Hai file `data/calibration/top.json` và `side.json` cũ vẫn được giữ nguyên. Để dùng lại mà không chấm từ đầu, chạy trên máy:

```bash
.venv/bin/python scripts/19_link_court_calibration.py --cam top
.venv/bin/python scripts/19_link_court_calibration.py --cam side --frame 300
```

Mặc định chọn video đầu tiên trong thư mục camera và in rõ tên; dùng `--video "đường_dẫn_video"` để chọn video khác. Xem đường chiếu trong cửa sổ: **Y** xác nhận khi vạch trùng sân thật, **Q** huỷ nếu sai. Đây là bước xác nhận hình học của dữ liệu cũ, không train. `--preview-only` chỉ tạo ảnh xem trước trong `outputs/court_calibration_review/`.

Sau xác nhận, một profile riêng được lưu theo dấu vân tay nội dung video; không ghi đè `top.json`/`side.json` cũ. API tự tìm đúng profile khi upload lại video đó, kể cả tên file upload đổi. Không dùng profile cho video khác, góc khác hoặc kích thước khác. Script 06 cũng tự lưu profile cho video sau khi bạn chấm và xác nhận điểm mới. Hiệu chuẩn từ ảnh rời chưa có liên kết video cần qua script 19 để kiểm tra.

Sai số fit mốc cũ Top khoảng 2,2 cm và Side khoảng 13,1 cm; đây không phải phép đo độ chính xác IN/OUT độc lập. Ngưỡng kiểm tra nội bộ `analyze.court.max_calibration_rms_cm` mặc định 4 cm: nếu RMS được lưu lớn hơn ngưỡng, vẫn dùng phép chiếu cho bản đồ di chuyển nhưng sự kiện nảy chưa xuất phán quyết IN/OUT, có cờ `needs_review`. Cần chỉnh điểm Side trước khi dùng cho tình huống sát biên. Camera dịch chuyển/zoom/cắt cảnh trong cùng video vẫn có thể làm phép chiếu sai; profile theo video không thay thế kiểm tra góc quay theo thời gian.


## 10. Tự nhận góc quay, xác minh chạm sàn và IN/OUT

Mặc định **Tự nhận góc quay**. Pipeline kiểm tra nhiều mốc đầu video (bỏ qua intro/fade), dựa trên đường biên song song hay phối cảnh; không dùng tên file/video để chọn thuật toán. Khi đủ bằng chứng, `analyze.auto_camera_view: true` cũng sửa lựa chọn nhầm Side cho video trên cao; giao diện hiển thị góc thực dùng và thông báo điều chỉnh. Nếu chưa chắc, giữ lựa chọn thủ công hoặc tạm dùng Side khi ở chế độ auto; có thể đổi lựa chọn rồi **Phân tích lại**. Bộ đọc đường sơn hỗ trợ sân xám và sân Top bị bóng râm; không coi biên của mảng màu xanh là đủ bằng chứng sân hợp lệ.

`analyze.automatic_near_court: true` đọc đường vạch **toàn sân cho Top, nửa sân gần cho Side** khi đủ hình ảnh. Luồng web tự phân tích điểm nảy và gọi IN/OUT, không yêu cầu đánh dấu điểm chạm hoặc chọn giao bóng/ô đích. Điểm có bóng đổ hội tụ được giữ là `ground_contact=confirmed`; điểm có xung đổi vận tốc rõ từ hai nhánh quỹ đạo đo được là `estimated`. Điểm sát cú đánh, điểm được chứng minh còn trên không, quỹ đạo trơn hoặc thiếu quan sát không tự trở thành lần chạm sân.

Giao bóng được suy luận từ người ở cuối sân, khoảng nghỉ và lịch sử bóng đi vào/đi ra; đích là ô chéo đối diện. Video bắt đầu giữa pha không mặc định cú đầu tiên là giao bóng. Bảng tự gọi IN/OUT tại điểm nảy và ghi lý do: ngoài biên, sai ô giao bóng, giao vào vùng/vạch kitchen, bóng rơi lại sân người đánh. Luật hai lần nảy và không đánh trả trước lần nảy thứ hai có kết quả lỗi OUT riêng; `spatial_verdict` giữ kết quả biên sân trước khi áp dụng lỗi. Không suy ra lỗi tay giao bóng, bóng chạm người hay lỗi đà vào kitchen khi hình ảnh chưa chứng minh được.

Kết quả không chắc vẫn có IN/OUT ước tính, kèm `needs_review`; không phải quyết định trọng tài đã xác nhận. Bấm kết quả để mở VAR hiện có ở **0.25×**, tiến/lùi từng khung, vẽ và ghi quyết định trọng tài. Không cần chọn gì trước để có kết quả tự động. Chưa đọc được vạch hoặc chưa đủ quỹ đạo thì không bịa một lần nảy hoặc đường biên.

Điểm trận đấu là ước tính theo side-out, bắt đầu 0–0 và chỉ tính từ pha giao bóng đầu tiên nhận diện được; một lần IN chưa đồng nghĩa thắng pha. Video cắt giữa pha có thể không xác định được đội giao bóng/điểm ban đầu. Nút **Bắt đầu trận mới · 0–0** đặt lại điểm. Bộ đếm chạm vợt theo người không thay đổi khi áp dụng luật chạm sàn.

Áp dụng [USA Pickleball Official Rulebook 2026](https://usapickleball.org/docs/rules/USAP-Official-Rulebook.pdf), các phần 7.E, 8.B/C/E, 10.A/B/C, 4.A và 5.B. Kiểm tra hồi quy gồm đường vạch/kitchen/ô giao bóng, tách cú vợt Side thực tế khỏi điểm nảy sau đó, quỹ đạo trơn không bị gọi chạm sàn, suy luận giao bóng không nhập ô đích, hai lần nảy, điểm side-out và 0–0. Đây chưa phải đánh giá độ chính xác trên mọi video.

### Góc Side chính và dữ liệu train bổ sung

`analyze.side_primary_view_only: true` bỏ góc ngang sát lưới/cận cảnh khi phân tích Side. Bộ lọc dùng hình học đường sân và phát hiện chuyển cảnh, không dùng mốc thời gian hay tên video. Bóng/người/vợt không chạy suy luận trên các khung bị bỏ; quỹ đạo và diễn biến pha bị ngắt tại chuyển cảnh. Top vẫn toàn sân. `side_court_scope: near` chỉ xuất IN/OUT nửa sân gần cho Side (`full` nếu cần cả hai nửa từ góc chính). Các phát hiện trùng một điểm nảy được hợp nhất trước khi xét lỗi nảy hai lần; cú chạm vợt không tạo thêm hàng trong bảng chạm sàn.

Đã đối chiếu hình nguồn ở 00:52 của `output.webm`: đó là góc ngang lưới, bị loại. Đây là kiểm tra bộ lọc góc, chưa phải benchmark độ chính xác mọi điểm nảy.

Chuẩn bị ảnh đúng góc để gán nhãn bóng (không tự tạo nhãn hay train):

```bash
.venv/bin/python scripts/20_prepare_primary_side.py --video data/videos/side/output.webm --count 30 --end 180
.venv/bin/python scripts/03_label_ball.py --cam side_main
```

Sau khi duyệt nhãn bóng thật, tạo dataset và tự chạy train:

```bash
.venv/bin/python scripts/04_prepare_dataset.py --cams side_main --name ball_side_main
.venv/bin/python scripts/05_train.py --data data/dataset/ball_side_main/dataset.yaml --model models/ball_best.pt --name ball_side_main --output-model models/ball_side_primary.pt
```

Model Side riêng chỉ được dùng cho Side khi file tồn tại; không ghi đè model Top. Ba mươi ảnh là bộ bổ sung ban đầu, chưa đủ chứng minh khả năng tổng quát. Nhãn hộp bóng giúp định vị bóng, không tự dạy được thời điểm chạm sàn hay toàn bộ luật; đánh giá điểm nảy cần chuỗi khung và nhãn sự kiện thực tế.

### Luồng camera và video đang phát

Luồng mặc định React dùng `FrameStreamClient` → `/api/live` → `FrameStreamAnalyzer`, không gọi `POST /api/analyze`. Chọn file chỉ tạo URL cục bộ; kết nối AI và tải model được khởi động khi phát. Không còn `ready_through` chặn/tua video hoặc thông báo đệm AI. Endpoint phân tích file cũ vẫn dành cho workflow batch/CLI riêng.

Luồng phát dùng tối đa hai khung đang gửi/xử lý trên mỗi kết nối: một khung xử lý và một khung kế tiếp. Giới hạn này không tăng theo thời lượng video. Khi AI bận, trình duyệt bỏ lượt gửi và lấy **khung mới nhất** khi sẵn sàng, không tích hàng đợi theo thời lượng video. Dừng/đổi nguồn đóng luồng; khi dừng phát không gửi thêm khung mới, khung đã gửi có thể hoàn tất. Epoch của lần tua ngăn overlay từ vị trí cũ ghi lên vị trí mới. Timestamp gốc được giữ; chỉ số frame file từ browser là ước tính FPS. Vị trí bóng cũ quá 200 ms không được vẽ như vị trí hiện tại. Chấm nhận diện người giữ tối đa 600 ms khi thiếu cập nhật; không giữ qua cảnh bị loại.

Backend chỉ nhận JPEG và timestamp từ nguồn, không có `VideoCapture`, không chuẩn bị median/cảnh từ toàn video và không đọc tương lai. Cửa sổ theo dõi được giới hạn theo thời gian, các khoảng nhận khung quá thưa hoặc chuyển cảnh ngắt quỹ đạo. Kết quả ổn định gửi tăng dần; các sự kiện đang đủ nhánh quỹ đạo nhưng chưa ổn định gửi riêng với cờ provisional/needs_review để hiện sớm rồi cập nhật theo bằng chứng sau đó. Đếm không nhân đôi sự kiện sơ bộ và ổn định. Bản đồ di chuyển và điểm side-out tiếp tục cập nhật trong phiên; dùng ảnh đã nhận, không tự gán điểm từ một lần IN.

Theo luật 10.D, hai đồng đội cùng đánh trong một lần trả là lỗi; một người chạm nhiều lần trong một động tác liên tục, cùng hướng có thể hợp lệ. `stroke_rules.py` kiểm tra mặt vợt quan sát được và chuyển động giữa hai lần chạm. Thiếu bằng chứng thì gắn ứng viên cần xem lại, không coi suy luận là quyết định trọng tài đã xác nhận.

Tốc độ phát và tốc độ AI là hai đại lượng độc lập: kiến trúc này không dừng video để che việc xử lý chậm. Giao diện báo thiếu khung khi nguồn nhanh hơn AI, vì bỏ quá nhiều khung sẽ mất khả năng đếm đầy đủ/đánh giá lỗi. `scripts/21_benchmark_live.py` đo từng model trên máy chạy backend; chưa phải chứng nhận tốc độ/độ chính xác đầu-cuối:

```bash
.venv/bin/python scripts/21_benchmark_live.py --video data/videos/side/output.webm --device 0
```

Máy thực có RTX 4050 Laptop 6 GB; sandbox không truy cập driver GPU. Các số đo CPU trong sandbox không phản ánh hiệu năng GPU trên máy thật. Bộ kiểm tra gồm giao thức WebSocket/JPEG, không đọc file/quét trước, không điều khiển play/pause/tua từ AI, một khung đang xử lý, dừng nguồn/tua, hợp nhất sự kiện và giữ timestamp. Kiểm tra nguồn camera vật lý và benchmark lỗi trên nhiều trận vẫn cần thực hiện trên cảnh quay thật.

Đo GPU trên một khung Side mẫu sau warm-up: bóng khoảng 30,8 ms, người/pose 22,0 ms và vợt 14,7 ms. Tổng model tương đương tối đa khoảng 14,8 FPS trước các bước phụ; giữ 4 người trong cả ba lượt. Đây chưa đạt đủ mọi khung của nguồn 30/60 FPS, cũng chưa là kiểm thử camera vật lý hay benchmark lỗi. Báo cáo ở `outputs/performance/live_online_gpu.json` và `outputs/streaming_validation/validation.json`.


#### Sửa luồng nhận diện khi đang phát (2026-12-05)

Tham khảo cách giữ trạng thái và trả kết quả liên tục của [TT](https://github.com/GiaKiet201205/TT/tree/44c978abec837e2ba76d07c76a84aedbbbf4aec2). TT dùng cầu lông; chỉ tham khảo kiến trúc truyền kết quả, không dùng luật/model cầu lông cho pickleball.

Backend nạp/warm-up các checkpoint GPU một lần khi khởi động, chia sẻ trọng số giữa các phiên nhưng giữ tracker riêng từng phiên. Đợi terminal báo `Application startup complete` trước lượt kiểm tra đầu tiên. Không quét video để warm-up. Việc chuẩn hóa `device` tránh thư viện tái tạo predictor khi chuyển giữa nhận diện toàn ảnh và vùng vợt.

Kalman dùng thời gian thực giữa hai ảnh gửi đến, tránh loại bóng nhanh vì nhầm rằng hai ảnh luôn cách nhau đúng một khung video. Dò sân dùng chung cho người và IN/OUT; Top ưu tiên đường biên đã kiểm chứng rồi mới tìm tổ hợp đường thẳng. Dò người bổ sung được chia qua các khung hiện tại; một slot mất quan sát không được chặn người thật mới tìm lại. Bóng vẫn chỉ vẽ lịch sử đo được, không biến dự đoán thành vị trí bóng thật.

Đo khi phát video bằng Firefox/GPU khác với cộng thời gian các model trên một ảnh. Báo cáo thực nghiệm trước/sau nằm ở `outputs/realtime_debug/`. Bộ đếm là kết quả ước tính từ quan sát video, chưa phải chứng nhận đếm đúng mọi cú hay phán quyết đúng mọi pha IN/OUT.

#### Nhãn người và lớp phủ trực tiếp

- Nhãn P1–P4 gắn với ngoại hình và chuyển động theo thời gian, không xếp lại theo trái/phải khi tạo lại ID. Giữ danh tính qua mất dấu ngắn và tua; phiên/video mới tạo lại bộ danh tính. Khi hai áo giống nhau đi cắt nhau, ưu tiên hướng di chuyển thay vì ID tạm của detector.
- Vợt vẫn phục vụ suy luận chạm bóng ở backend; không vẽ khung/mặt vợt trên video chính và VAR.
- Đường bóng là lịch sử đo được, mảnh và mờ dần; không vẽ vòng tròn, không kéo đường qua cảnh bị loại hoặc mất bóng dài.
- Nhãn IN/OUT nhận kết quả theo thời gian video, có thời gian giữ để đọc được sau khi kết quả về. Chỉ vẽ cho điểm chạm sân có bằng chứng; phép đổi vận tốc dùng timestamp thật và các quan sát trước/sau điểm nghi chạm sân. Bóng–bóng đổ được kiểm tra trên ảnh đang nhận, không mở lại file. Không suy lỗi bóng về cùng phía khi quỹ đạo cho thấy lịch sử chạm đang bị thiếu.
- Warm-up và xử lý trực tiếp dùng cùng một worker GPU, độc lập với request HTTP kiểm tra kết nối. Đơn vị thời gian của tracker giữ cố định dù FPS ước tính từ trình duyệt thay đổi.

Kiểm tra phát thật (không train) bằng Firefox được lưu trong `scripts/22_check_playback.py`. Công cụ ghi nhận cả lệnh vẽ đường bóng, khung vợt và chữ IN/OUT, cùng vị trí nhãn người theo timestamp. Ví dụ:

```bash
.venv/bin/python scripts/22_check_playback.py --video 'duong_dan/video.webm' --label kiem_tra
```

Đây là kiểm tra hành vi khi phát; số lần chạm và phán quyết vẫn cần bộ dữ liệu gán nhãn để đo độ chính xác. Một đoạn không xác nhận được điểm nảy sẽ không tự có nhãn IN/OUT chỉ vì bóng đang bay qua sân.

Luồng phát trực tiếp hiện chỉ cộng cú đánh, không phán lỗi hai vợt/chạm vợt. Cú đánh bị che chỉ được suy luận khi có nhánh bóng vào và ra đổi hướng gần người chơi; đứng cạnh bóng không tự cộng lượt. Đường bóng trên màn hình được nối bằng quan sát ảnh từng khung đang phát, dùng model để xác nhận lại; dự đoán chỉ dùng tìm vùng ảnh, không được vẽ như vị trí bóng thật.

Các vị trí bóng đo từ ảnh giữa hai khung model chỉ bổ sung cho bộ đếm/điểm nảy nếu khớp cả hai đầu với quan sát model, liên tục theo timestamp và không qua chuyển cảnh/mất track. Side fit thêm điểm nảy giữa khung kể cả bóng tiếp tục đi xuống ảnh sau nảy. Các điểm nảy sau khi pha đã kết thúc vẫn hiện IN/OUT theo vị trí nhưng không cộng thêm pha thắng/điểm trận đấu.

Sửa bám bóng trực tiếp: màu và diện tích của đối tượng được so với bóng vừa được model xác nhận; mất dấu thì ngắt nét, không tìm lại tự do trong vùng rộng. Khung lặp của video phát sóng có thể giữ bóng đứng yên nếu đúng đối tượng vẫn nhìn thấy. Đường cũ được rút ngắn và không giữ quá 0,2 giây khi thiếu quan sát mới. Màu trắng nằm trong thân người không được dùng để khởi tạo đường bóng.

IN/OUT được gửi qua `provisional_events` ngay trong lúc phát, trước khi sự kiện được chốt vào lịch sử. Fit Side bổ sung nhánh bay có gia tốc và hai quan sát sau nảy; fit cong được kiểm tra lại trên khung nhận kế tiếp để giảm điểm nảy sớm giả. Những fit gần nhau của một điểm nảy nhanh dùng độ dịch chuyển quan sát để hợp nhất; hai điểm chạm sàn đã xác minh riêng vẫn được giữ riêng. Đây là suy luận có độ trễ vài khung, không phải kết luận cùng lúc tuyệt đối với tiếp xúc vật lý.

Bộ theo dõi giữ vận tốc qua các khung bóng trùng và dùng thời gian của hai vị trí khác nhau để tính tốc độ; bóng đứng yên thật đủ lâu sẽ xóa vận tốc. Luồng live Side đo thêm hướng vệt mờ của bóng: không coi nhánh đang lao xuống chưa đổi hướng vệt mờ là bằng chứng của một điểm nảy tới trước. Khung hình mờ tròn/không thấy rõ không tự tạo bằng chứng hướng.
