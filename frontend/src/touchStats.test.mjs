import test from 'node:test';
import assert from 'node:assert/strict';
import { touchStats } from './touchStats.mjs';
test('singles always has P1 and P2; doubles always has four slots', () => {
  assert.deepEqual(touchStats('singles').players.map(p => [p.id,p.hit_count]), [['P1',0],['P2',0]]);
  assert.deepEqual(touchStats('doubles', [{id:'P3',hit_count:2}]).players.map(p => p.id), ['P1','P2','P3','P4']);
});
test('one contact increments its owner and the total by one', () => {
  let input = [];
  for (const owner of ['P1','P3','P3','P2','P4']) {
    const before = touchStats('doubles', input);
    input = before.players.map(p => ({...p,hit_count:p.hit_count + (p.id === owner ? 1 : 0)}));
    const after = touchStats('doubles', input);
    assert.equal(after.total,before.total+1);
    assert.equal(after.players.find(p => p.id === owner).hit_count,before.players.find(p => p.id === owner).hit_count+1);
    assert.equal(after.total,after.players.reduce((sum,p) => sum+p.hit_count,0));
  }
});
test('polling the same snapshot cannot double count', () => {
  const input = [{id:'P1',hit_count:2},{id:'P2',hit_count:3}];
  assert.deepEqual(touchStats('singles',input),touchStats('singles',input));
  assert.equal(touchStats('singles',input).total,5);
});
test('a new match has zero counts and singles excludes doubles-only slots', () => {
  assert.equal(touchStats('doubles', [{id:'P4',hit_count:10}]).total,10);
  assert.equal(touchStats('singles', []).total,0);
  assert.equal(touchStats('singles', [{id:'P3',hit_count:10}]).total,0);
});
