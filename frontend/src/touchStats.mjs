// A fixed slot per player; all displays use this same server snapshot.
export function touchStats(mode, source = []) {
  const ids = mode === 'singles' ? ['P1', 'P2'] : ['P1', 'P2', 'P3', 'P4'];
  const byId = new Map(source.map(player => [player.id, player]));
  const players = ids.map(id => {
    const input = byId.get(id);
    const value = Number(input?.hit_count ?? 0);
    return {
      ...input, id,
      team: mode === 'singles' ? (id === 'P1' ? 'A' : 'B') : (ids.indexOf(id) < 2 ? 'A' : 'B'),
      hit_count: Number.isFinite(value) ? Math.max(0, Math.floor(value)) : 0,
    };
  });
  return { players, total: players.reduce((sum, player) => sum + player.hit_count, 0) };
}
