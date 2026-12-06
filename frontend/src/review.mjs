export const MAX_MARKERS = 100;
export const MAX_DRAWINGS = 128;

export function markerRange(time, duration) {
  if (!Number.isFinite(time) || !Number.isFinite(duration) || duration <= 0) return null;
  const at = Math.max(0, Math.min(time, duration));
  const start = Math.floor(Math.min(at, Math.max(0, duration - 0.001)) / 300) * 300;
  return { start, end: Math.min(start + 300, duration) };
}

// Convert pointer coordinates to source pixels, accounting for letterboxing
// and the CSS transform applied equally to video, AI overlay and drawings.
export function imagePoint(clientX, clientY, rect, width, height) {
  if (!width || !height || !rect.width || !rect.height) return null;
  const fit = Math.min(rect.width / width, rect.height / height);
  const x = (clientX - rect.left - (rect.width - width * fit) / 2) / fit;
  const y = (clientY - rect.top - (rect.height - height * fit) / 2) / fit;
  if (x < 0 || x > width || y < 0 || y > height) return null;
  return [x, y];
}

export function onReviewFrame(drawing, time, fps = 30) {
  return Math.abs(drawing.time - time) < 0.5 / Math.max(1, fps) + 0.002;
}
