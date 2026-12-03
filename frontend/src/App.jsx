import { useEffect, useRef, useState } from "react";
import { getAnalysis, getHealth, getLiveFrameUrl, startAnalysis } from "./api.js";

const EMPTY_PLAYERS = {
  singles: [
    { id: "P1", team: "A", hit_count: 0 },
    { id: "P2", team: "B", hit_count: 0 },
  ],
  doubles: [
    { id: "P1", team: "A", hit_count: 0 },
    { id: "P2", team: "A", hit_count: 0 },
    { id: "P3", team: "B", hit_count: 0 },
    { id: "P4", team: "B", hit_count: 0 },
  ],
};

const COURT_WIDTH = 6.096;
const COURT_LENGTH = 13.411;
const NVZ_START = 4.572;
const NVZ_END = COURT_LENGTH - NVZ_START;
const court = { x: 23, y: 20, width: 214, height: 414 };

function formatTime(seconds) {
  const value = Math.max(0, Math.floor(seconds || 0));
  return `${String(Math.floor(value / 60)).padStart(2, "0")}:${String(value % 60).padStart(2, "0")}`;
}

function pointOnCourt(x, y) {
  return {
    x: court.x + (x / COURT_WIDTH) * court.width,
    y: court.y + ((COURT_LENGTH - y) / COURT_LENGTH) * court.height,
  };
}

function CourtHeatmap({ data, mode }) {
  const maximum = Math.max(1, ...data.map((cell) => cell.count));
  const nvzTop = pointOnCourt(0, NVZ_END).y;
  const nvzBottom = pointOnCourt(0, NVZ_START).y;
  const netY = pointOnCourt(0, COURT_LENGTH / 2).y;
  const kitchenHeight = nvzBottom - nvzTop;

  return (
    <div className="court-wrap">
      <div className="court-player-label opponent">TEAM B <span>{mode === "singles" ? "P2" : "P3 · P4"}</span></div>
      <svg className="court-svg" viewBox="0 0 260 454" role="img" aria-label="Heatmap di chuyển trên sân pickleball">
        <defs>
          <filter id="heat-blur" x="-80%" y="-80%" width="260%" height="260%">
            <feGaussianBlur stdDeviation="7" />
          </filter>
          <linearGradient id="court-gradient" x1="0" x2="1" y1="0" y2="1">
            <stop offset="0%" stopColor="#388b5a" />
            <stop offset="100%" stopColor="#277447" />
          </linearGradient>
        </defs>
        <rect x={court.x} y={court.y} width={court.width} height={court.height} rx="2" fill="url(#court-gradient)" />
        <rect x={court.x} y={nvzTop} width={court.width} height={kitchenHeight} fill="#b88750" />
        {data.map((cell, index) => {
          const point = pointOnCourt(cell.x, cell.y);
          const intensity = Math.min(1, cell.count / maximum);
          return (
            <circle
              key={`${cell.x}-${cell.y}-${index}`}
              cx={point.x}
              cy={point.y}
              r={7 + intensity * 8}
              fill={intensity > 0.65 ? "#f4543c" : intensity > 0.3 ? "#ffd34e" : "#62e7bd"}
              opacity={0.24 + intensity * 0.38}
              filter="url(#heat-blur)"
            />
          );
        })}
        <g fill="none" stroke="#fff" strokeWidth="2">
          <rect x={court.x} y={court.y} width={court.width} height={court.height} />
          <line x1={court.x} x2={court.x + court.width} y1={nvzTop} y2={nvzTop} />
          <line x1={court.x} x2={court.x + court.width} y1={nvzBottom} y2={nvzBottom} />
          <line x1={court.x} x2={court.x + court.width} y1={netY} y2={netY} strokeWidth="3" />
          <line x1={court.x + court.width / 2} x2={court.x + court.width / 2} y1={nvzBottom} y2={court.y + court.height} />
          <line x1={court.x + court.width / 2} x2={court.x + court.width / 2} y1={court.y} y2={nvzTop} />
        </g>
        <text x="130" y="13" textAnchor="middle" className="court-end-label">BASELINE B</text>
        <text x="130" y="450" textAnchor="middle" className="court-end-label">BASELINE A</text>
      </svg>
      <div className="court-player-label home">TEAM A <span>{mode === "singles" ? "P1" : "P1 · P2"}</span></div>
      <div className="heat-legend"><span>Ít di chuyển</span><i /><span>Nhiều</span></div>
    </div>
  );
}

function EmptyCourt() {
  return (
    <div className="empty-court">
      <div className="empty-court-icon">↗</div>
      <strong>Heatmap sẽ hiển thị tại đây</strong>
      <span>Tải video lên để xem vùng di chuyển của hai đội.</span>
    </div>
  );
}

function closestAnnotation(annotations, time) {
  let low = 0;
  let high = annotations.length - 1;
  while (low < high) {
    const middle = Math.floor((low + high) / 2);
    if (annotations[middle].time < time) low = middle + 1;
    else high = middle;
  }
  const after = annotations[low];
  const before = annotations[Math.max(0, low - 1)];
  return Math.abs(before.time - time) <= Math.abs(after.time - time) ? before : after;
}

function drawVideoOverlay(canvas, video, annotations) {
  if (!canvas || !video || !video.videoWidth || !video.videoHeight) return;
  const rect = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  const width = Math.round(rect.width * ratio);
  const height = Math.round(rect.height * ratio);
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const context = canvas.getContext("2d");
  context.clearRect(0, 0, width, height);
  if (!annotations.length) return;
  const annotation = closestAnnotation(annotations, video.currentTime);
  if (Math.abs(annotation.time - video.currentTime) > 0.2) return;

  const fit = Math.min(width / video.videoWidth, height / video.videoHeight);
  const offsetX = (width - video.videoWidth * fit) / 2;
  const offsetY = (height - video.videoHeight * fit) / 2;
  for (const player of annotation.players) {
    const [x1, y1, x2, y2] = player.bbox;
    const x = offsetX + x1 * fit;
    const y = offsetY + y1 * fit;
    const color = player.team === "B" ? "#62a7ff" : "#ffc84d";
    context.strokeStyle = color;
    context.lineWidth = Math.max(2, 2 * ratio);
    context.strokeRect(x, offsetY + y1 * fit, (x2 - x1) * fit, (y2 - y1) * fit);
    context.font = `600 ${Math.max(11, 12 * ratio)}px system-ui, sans-serif`;
    const labelWidth = context.measureText(player.id).width + 12 * ratio;
    const labelY = Math.max(offsetY, y - 22 * ratio);
    context.fillStyle = color;
    context.fillRect(x, labelY, labelWidth, 20 * ratio);
    context.fillStyle = "#17221b";
    context.fillText(player.id, x + 6 * ratio, labelY + 14 * ratio);
  }

  if (annotation.ball) {
    const [ballX, ballY] = annotation.ball;
    context.beginPath();
    context.arc(offsetX + ballX * fit, offsetY + ballY * fit, 7 * ratio, 0, Math.PI * 2);
    context.fillStyle = "#42e3c2";
    context.fill();
    context.strokeStyle = "#fff";
    context.lineWidth = 2 * ratio;
    context.stroke();
  }
}

function VideoWithOverlay({ source, liveFrame, annotations = [], jobId, isProcessing }) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);

  useEffect(() => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas) return undefined;
    const draw = () => drawVideoOverlay(canvas, video, annotations);
    video.addEventListener("loadedmetadata", draw);
    video.addEventListener("timeupdate", draw);
    window.addEventListener("resize", draw);
    draw();

    let frameId;
    if (video.requestVideoFrameCallback) {
      const paint = () => {
        draw();
        frameId = video.requestVideoFrameCallback(paint);
      };
      frameId = video.requestVideoFrameCallback(paint);
    }

    return () => {
      video.removeEventListener("loadedmetadata", draw);
      video.removeEventListener("timeupdate", draw);
      window.removeEventListener("resize", draw);
      if (frameId && video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(frameId);
    };
  }, [annotations, liveFrame]);

  if (isProcessing && jobId && liveFrame) {
    return (
      <img
        key={liveFrame.frame}
        className="live-analysis-frame"
        src={getLiveFrameUrl(jobId, liveFrame.frame)}
        alt={`Khung hình đang được phân tích tại ${formatTime(liveFrame.time)}`}
      />
    );
  }

  return (
    <>
      <video ref={videoRef} src={source} controls autoPlay muted playsInline />
      <canvas className="video-overlay" ref={canvasRef} aria-label="Khung nhận diện người chơi và bóng" />
    </>
  );
}

function App() {
  const [file, setFile] = useState(null);
  const [camera, setCamera] = useState("side");
  const [mode, setMode] = useState("doubles");
  const [jobId, setJobId] = useState(null);
  const [job, setJob] = useState(null);
  const [error, setError] = useState("");
  const [uploading, setUploading] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [apiOnline, setApiOnline] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const result = job?.state === "completed" ? job.result : null;

  useEffect(() => {
    if (!file) {
      setPreviewUrl("");
      return undefined;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => {
      URL.revokeObjectURL(url);
    };
  }, [file]);

  useEffect(() => {
    let active = true;
    getHealth()
      .then(() => active && setApiOnline(true))
      .catch(() => active && setApiOnline(false));
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!jobId) return undefined;
    let active = true;
    let timeout;
    const poll = async () => {
      try {
        const nextJob = await getAnalysis(jobId);
        if (!active) return;
        setJob(nextJob);
        if (nextJob.state === "queued" || nextJob.state === "processing") {
          timeout = window.setTimeout(poll, 180);
        }
      } catch (requestError) {
        if (active) setError(requestError.message);
      }
    };
    poll();
    return () => {
      active = false;
      window.clearTimeout(timeout);
    };
  }, [jobId]);

  function chooseFile(nextFile) {
    if (!nextFile) {
      setFile(null);
      setJob(null);
      setJobId(null);
      setError("");
      return;
    }
    setFile(nextFile);
    setJob(null);
    setJobId(null);
    setError("");
  }

  async function handleAnalyze(videoFile) {
    if (!videoFile || uploading) return;
    setUploading(true);
    setError("");
    setJob(null);
    setJobId(null);
    try {
      const created = await startAnalysis(videoFile, camera, mode);
      setJobId(created.id);
      setJob({ ...created, stage: "Đang phân tích video", progress: 0, mode });
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setUploading(false);
    }
  }

  function chooseAndAnalyze(nextFile) {
    if (!nextFile) return;
    chooseFile(nextFile);
    handleAnalyze(nextFile);
  }

  function handleFileInputChange(event) {
    const nextFile = event.currentTarget.files?.[0];
    event.currentTarget.value = "";
    chooseAndAnalyze(nextFile);
  }

  const players = result?.summary?.players ?? job?.live_summary?.players ?? EMPTY_PLAYERS[mode];
  const eventList = result?.events?.filter((item) => item.type === "hit") ?? job?.live_events ?? [];
  const hitEvents = [...eventList].slice(-8).reverse();
  const liveSummary = job?.live_summary;
  const displayHits = result?.summary?.total_hits ?? liveSummary?.total_hits ?? 0;
  const displayBounces = result?.summary?.total_bounces ?? liveSummary?.total_bounces ?? 0;
  const isProcessing = uploading || job?.state === "queued" || job?.state === "processing";

  return (
    <main className="page-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="Pickleball Analyzer">
          <span className="brand-mark">P</span>
          <span>pickleball<span className="brand-muted">.lab</span></span>
        </a>
        <div className="topbar-right">
          <span className={`service-state ${apiOnline ? "online" : apiOnline === false ? "offline" : ""}`}>
            <i /> {apiOnline ? "Máy chủ sẵn sàng" : apiOnline === false ? "Chưa kết nối máy chủ" : "Đang kết nối"}
          </span>
          <span className="topbar-separator" />
          <span className="local-badge">PHÂN TÍCH NỘI BỘ</span>
        </div>
      </header>

      <section className="intro">
        <div>
          <div className="eyebrow"><span>●</span> COURTSIDE ANALYTICS</div>
          <h1>Phân tích trận đấu</h1>
          <p>Tải video thi đấu lên để theo dõi các lần chạm bóng và bản đồ di chuyển.</p>
        </div>
        <div className="privacy-note"><span className="privacy-icon">⌂</span><span>Video được xử lý<br /><b>trên máy chủ của bạn</b></span></div>
      </section>

      <section className="upload-toolbar">
        <label className="camera-select">
          <span>Camera phân tích</span>
          <select value={camera} onChange={(event) => setCamera(event.target.value)} disabled={Boolean(file) || isProcessing}>
            <option value="side">Góc thường · Side</option>
            <option value="top">Góc trên cao · Top</option>
          </select>
        </label>
        <div className="mode-selector" role="group" aria-label="Chế độ thi đấu">
          <span>Chế độ</span>
          <button type="button" className={mode === "singles" ? "selected" : ""} onClick={() => setMode("singles")} disabled={Boolean(file) || isProcessing}>Đơn</button>
          <button type="button" className={mode === "doubles" ? "selected" : ""} onClick={() => setMode("doubles")} disabled={Boolean(file) || isProcessing}>Đôi</button>
        </div>
        <div className="toolbar-note">Chọn video là tự động bắt đầu phân tích.</div>
      </section>

      {error && <div className="error-banner" role="alert">{error}</div>}
      {apiOnline === false && (
        <div className="warning-banner">
          Chưa kết nối backend. Khởi động API tại <code>http://127.0.0.1:8000</code> rồi tải lại trang.
        </div>
      )}

      <section className="analysis-grid">
        <div className="left-column">
          <article className="panel video-panel">
            <div className="panel-heading">
              <div><h2>Video trận đấu</h2><p>{file ? file.name : "Tải video lên để bắt đầu phân tích"}</p></div>
              {result && <span className="complete-tag"><i /> ĐÃ PHÂN TÍCH</span>}
            </div>
            {file ? (
              <div className="video-frame">
                <VideoWithOverlay
                  source={previewUrl}
                  liveFrame={job?.live_frame}
                  annotations={result?.annotations}
                  jobId={jobId}
                  isProcessing={isProcessing}
                />
                {isProcessing && (
                  <div className="processing-chip">
                    <span className="spinner" />
                    {uploading ? "Đang tải video lên..." : `${job?.stage || "Đang phân tích"} · ${formatTime(job?.processed_seconds)}`}
                  </div>
                )}
              </div>
            ) : (
              <label
                className={`dropzone ${dragging ? "dragging" : ""}`}
                onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
                onDragLeave={() => setDragging(false)}
                onDrop={(event) => {
                  event.preventDefault();
                  setDragging(false);
                  chooseAndAnalyze(event.dataTransfer.files?.[0]);
                }}
              >
                <input type="file" accept="video/*,.mkv,.mts" onChange={handleFileInputChange} />
                <span className="upload-icon">↑</span>
                <strong>Kéo thả video vào đây</strong>
                <span>hoặc <em>chọn video từ thiết bị</em></span>
                <small>MP4, MOV, AVI, MKV, WEBM</small>
              </label>
            )}
            {file && !isProcessing && (
              <div className="video-actions">
                <label className="text-button file-replace">
                  Chọn video khác
                  <input type="file" accept="video/*,.mkv,.mts" onChange={handleFileInputChange} />
                </label>
                {(job?.state === "failed" || error) && (
                  <button type="button" className="text-button" onClick={() => handleAnalyze(file)}>Thử phân tích lại</button>
                )}
                <span>{file.name} · {(file.size / (1024 * 1024)).toFixed(1)} MB</span>
              </div>
            )}
            {isProcessing && (
              <div className="progress-area">
                <div className="progress-label">
                  <span>{job?.processed_frames
                    ? `Đã phân tích tới ${formatTime(job.processed_seconds)} · ${job.processed_frames.toLocaleString("vi-VN")} khung hình`
                    : job?.stage || "Đang tải video lên..."}</span>
                  {job && <b>{job.progress || 0}%</b>}
                </div>
                <div className="progress-track"><span style={{ width: `${job?.progress || 0}%` }} /></div>
              </div>
            )}
            {job?.state === "failed" && <div className="analysis-error">Phân tích thất bại: {job.error}</div>}
          </article>

          <article className="panel touches-panel">
            <div className="panel-heading touches-heading">
              <div><h2>Lịch sử lần chạm</h2><p>{result ? `${hitEvents.length} sự kiện gần nhất` : "Sự kiện sẽ xuất hiện sau khi phân tích"}</p></div>
              {(result || liveSummary) && <span className="event-total">{displayHits} <small>{isProcessing ? "ĐANG PHÂN TÍCH" : "TỔNG"}</small></span>}
            </div>
            {hitEvents.length ? (
              <div className="event-list">
                {hitEvents.map((event, index) => (
                  <div className="event-row" key={`${event.frame}-${index}`}>
                    <span className={`player-dot ${event.player_label === "P2" && mode === "singles" || event.player_label?.startsWith("P3") || event.player_label?.startsWith("P4") ? "blue" : ""}`} />
                    <span className="event-player">{event.player_label || "Chưa gán người chơi"}</span>
                    <span className="event-caption">Chạm bóng ước tính</span>
                    <time>{formatTime(event.t)}</time>
                  </div>
                ))}
              </div>
            ) : (
              <div className="empty-events">{result ? "Chưa phát hiện lần chạm nào trong video này." : "Chưa có sự kiện để hiển thị."}</div>
            )}
          </article>
        </div>

        <aside className="right-column">
          <article className="panel stats-panel">
            <div className="panel-heading compact-heading">
              <div><h2>Tổng quan trận đấu</h2><p>{result?.video_name || "Thống kê video"}</p></div>
              {result && <span className="camera-tag">{result.camera.toUpperCase()}</span>}
            </div>
            <div className="metric-grid">
              <div className="metric-card"><span className="metric-icon teal">↗</span><b>{result || liveSummary ? displayHits : "—"}</b><span>Lần chạm ước tính</span></div>
              <div className="metric-card"><span className="metric-icon violet">⌁</span><b>{result || liveSummary ? displayBounces : "—"}</b><span>Lần bóng nảy</span></div>
              <div className="metric-card wide-metric"><span className="metric-icon amber">◷</span><b>{result ? formatTime(result.summary.duration_seconds) : job?.processed_seconds ? formatTime(job.processed_seconds) : "—"}</b><span>{result ? "Thời lượng video" : "Đã phân tích tới"}</span></div>
            </div>
          </article>

          <article className="panel court-panel">
            <div className="panel-heading compact-heading">
              <div><h2>Bản đồ di chuyển</h2><p>Vị trí người chơi trên toàn sân</p></div>
              <span className="map-badge">HEATMAP</span>
            </div>
            {result?.meta.calibrated ? <CourtHeatmap data={result.heatmap} mode={mode} /> : result ? (
              <div className="calibration-message">
                <span className="calibration-icon">⌖</span>
                <strong>Chưa có hiệu chuẩn sân</strong>
                <span>Vào giao diện VAR, tab <b>5. Sân</b> để hiệu chuẩn camera {result.camera} trước khi xem heatmap.</span>
              </div>
            ) : <EmptyCourt />}
          </article>
        </aside>
      </section>

      <section className="bottom-grid">
        <article className="panel players-panel">
          <div className="panel-heading compact-heading">
            <div><h2>Người chơi</h2><p>{mode === "singles" ? "Đơn: P1 và P2 ở hai nửa sân" : "Đôi: P1–P2 và P3–P4 theo hai nửa sân"}</p></div>
            {(result || isProcessing) && <span className="team-key"><i className="team-a-dot" /> TEAM A <i className="team-b-dot" /> TEAM B</span>}
          </div>
          <div className={`player-grid ${mode === "singles" ? "singles-grid" : ""}`}>
            {players.map((player) => (
              <div className="player-card" key={player.id}>
                <span className={`player-avatar ${player.team === "B" ? "avatar-blue" : ""}`}>{player.id.slice(1)}</span>
                <div className="player-info"><strong>{player.id}</strong><span>Team {player.team}{player.tracked_frames ? ` · ${player.tracked_frames.toLocaleString("vi-VN")} khung hình` : ""}</span></div>
                <div className="player-hits"><b>{player.hit_count}</b><span>lần chạm</span></div>
              </div>
            ))}
          </div>
          {result?.summary.unassigned_hits > 0 && (
            <div className="unassigned-note">{result.summary.unassigned_hits} lần chạm chưa ghép được với người chơi cụ thể.</div>
          )}
        </article>
        <div className="analysis-note">
          <span>ⓘ</span>
          <p><b>Lưu ý về kết quả</b><br />Số lần chạm được ước tính từ chuyển hướng của bóng và vị trí cổ tay. Độ chính xác phụ thuộc vào góc quay, ánh sáng và hiệu chuẩn sân; vui lòng kiểm tra lại các tình huống quan trọng.</p>
        </div>
      </section>
      <footer className="footer"><span>pickleball.lab</span><span>Phân tích video hỗ trợ · Kết quả AI cần được kiểm tra lại</span></footer>
    </main>
  );
}

export default App;
