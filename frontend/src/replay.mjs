export const REPLAY_INTERVAL = 300;
export const MAX_REPLAYS = 24;

export function replayRange(end) {
  if (!Number.isFinite(end) || end <= 0) return null;
  return { start: Math.max(0, end - REPLAY_INTERVAL), end };
}

// Only actual forward playback crosses a milestone. Seeking resets the caller's
// previous time, so jumping through a match never manufactures unseen clips.
export function crossedMilestone(previous, current) {
  if (!Number.isFinite(previous) || !Number.isFinite(current) || current <= previous) return null;
  const milestone = (Math.floor(previous / REPLAY_INTERVAL) + 1) * REPLAY_INTERVAL;
  return current >= milestone ? milestone : null;
}

export function appendReplay(clips, clip) {
  if (clips.some((item) => item.id === clip.id)) return clips;
  return [...clips, clip].slice(-MAX_REPLAYS);
}
