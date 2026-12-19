// Stable within a playback group, including after deleting its last entry.
export function numberPeople(groups, people) {
  const byId = new Map(groups.map(g => [g.id, g]));
  for (const p of people) {
    const g = byId.get(p.g);
    if (!g) continue;
    if (!Number.isSafeInteger(p.num) || p.num < 1) p.num = g.nextNumber || 1;
    g.nextNumber = Math.max(g.nextNumber || 1, p.num + 1);
  }
}

export const label = p => p.name || `Face ${p.num}`;
export const humanOK = (m, strict) => !!m?.id && m.sim >= strict && m.sim - (m.second || 0) >= .06;
export const sfLimit = strict => .40 + (strict - .65) * .4;
export const sfOK = (m, strict) => !!m?.p && m.sim >= sfLimit(strict) && m.sim - m.second >= .07;

// One vote per source frame. A contradicted candidate must start over.
export function vote(track, id, frame) {
  if (!id) { track.upid = null; track.voteFrame = null; return false; }
  if (track.upid === id && track.voteFrame !== frame) return true;
  track.upid = id;
  track.voteFrame = frame;
  return false;
}

export function available(track, id, boxes, people, group) {
  return !!group && !!id && !track.blocked?.has(id)
    && people.some(p => p.id === id && p.g === group)
    && !boxes.some(b => b.tid !== track.tid && b.pid === id);
}

// A weak runner-up or lack of evidence from the other model cannot override a conflict.
export function candidate(h, s, strict) {
  const a = humanOK(h, strict) ? h.id : null;
  const b = sfOK(s, strict) ? s.p.id : null;
  if (a && s && s.sim >= sfLimit(strict) - .05 && s.p.id !== a) return null;
  if (b && h?.id && h.sim >= strict - .05 && h.id !== b) return null;
  return a || b;
}
