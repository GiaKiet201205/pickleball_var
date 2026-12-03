const API_BASE = import.meta.env.VITE_API_BASE || "http://127.0.0.1:8000";

export function getLiveFrameUrl(jobId, sequence) {
  return `${API_BASE}/api/analyze/${jobId}/frame?seq=${sequence}`;
}

async function readResponse(response) {
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.detail || "Không thể kết nối với máy chủ phân tích.");
  }
  return data;
}

export async function startAnalysis(video, camera, mode) {
  const body = new FormData();
  body.append("video", video);
  const response = await fetch(`${API_BASE}/api/analyze?camera=${camera}&mode=${mode}`, {
    method: "POST",
    body,
  });
  return readResponse(response);
}

export async function getAnalysis(jobId) {
  const response = await fetch(`${API_BASE}/api/analyze/${jobId}`);
  return readResponse(response);
}

export async function getHealth() {
  const response = await fetch(`${API_BASE}/api/health`);
  return readResponse(response);
}
