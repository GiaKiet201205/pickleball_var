import test from "node:test";
import assert from "node:assert/strict";
import { appendReplay, crossedMilestone, MAX_REPLAYS, replayRange } from "./replay.mjs";

test("playback saves the entire preceding five minutes at each boundary", () => {
  assert.equal(crossedMilestone(299.9, 300.1), 300);
  assert.equal(crossedMilestone(599.9, 600), 600);
  assert.equal(crossedMilestone(300, 300.25), null);
  assert.deepEqual(replayRange(300), { start: 0, end: 300 });
  assert.deepEqual(replayRange(600), { start: 300, end: 600 });
  assert.deepEqual(replayRange(900), { start: 600, end: 900 });
  assert.deepEqual(replayRange(3600), { start: 3300, end: 3600 });
});

test("pauses, backward seeks and resetting position after a forward seek do not create clips", () => {
  assert.equal(crossedMilestone(299, 299), null);
  assert.equal(crossedMilestone(601, 299), null);
  assert.equal(crossedMilestone(601, 601.25), null);
  assert.equal(crossedMilestone(0, NaN), null);
});

test("manual clips near the start stay within the source", () => {
  assert.deepEqual(replayRange(4), { start: 0, end: 4 });
  assert.deepEqual(replayRange(420), { start: 120, end: 420 });
  assert.equal(replayRange(0), null);
  assert.equal(replayRange(undefined), null);
});

test("replaying a milestone does not duplicate it and the recent list stays bounded", () => {
  let clips = [];
  for (let i = 1; i <= 40; i++) clips = appendReplay(clips, { id: `auto-${i * 300}`, ...replayRange(i * 300) });
  assert.equal(clips.length, MAX_REPLAYS);
  assert.equal(clips[0].end, 17 * 300);
  assert.equal(appendReplay(clips, clips.at(-1)), clips);
});
