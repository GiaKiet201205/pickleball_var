import test from "node:test";
import assert from "node:assert/strict";
import { imagePoint, markerRange, onReviewFrame } from "./review.mjs";

test("bookmarks open their five-minute block, including start and end of a match", () => {
  assert.deepEqual(markerRange(0, 720), { start: 0, end: 300 });
  assert.deepEqual(markerRange(300, 720), { start: 300, end: 600 });
  assert.deepEqual(markerRange(650, 720), { start: 600, end: 720 });
  assert.deepEqual(markerRange(600, 600), { start: 300, end: 600 });
  assert.equal(markerRange(5, NaN), null);
  assert.equal(markerRange(5, 0), null);
});

test("drawing coordinates align with letterboxed source pixels and reject black bars", () => {
  const rect = { left: 100, top: 50, width: 400, height: 400 };
  assert.deepEqual(imagePoint(300, 250, rect, 1920, 1080), [960, 540]);
  assert.equal(imagePoint(300, 60, rect, 1920, 1080), null);
  assert.equal(imagePoint(50, 250, rect, 1920, 1080), null);
  assert.equal(imagePoint(300, 250, rect, 0, 0), null);
});

test("source coordinates remain aligned after zoom and pan", () => {
  assert.deepEqual(imagePoint(580, 440, { left: 180, top: 40, width: 800, height: 800 }, 1920, 1080), [960, 540]);
});

test("a drawing is only visible on its own frame rather than following a moving ball", () => {
  const drawing = { time: 10 };
  assert.equal(onReviewFrame(drawing, 10, 60), true);
  assert.equal(onReviewFrame(drawing, 10.001, 60), true);
  assert.equal(onReviewFrame(drawing, 10 + 1 / 60, 60), false);
  assert.equal(onReviewFrame(drawing, 10 - 1 / 60, 60), false);
  assert.equal(onReviewFrame(drawing, 11, 30), false);
});
