// Use the same queued displacements for both possible second states.
// Include after FastJump, kFastQueue, FAST_INLINE and fast_finite.
#pragma once

FAST_INLINE bool fast_apply_jump(const FastJump& jump, const float* from, float* trial) {
  bool inside = true;
#pragma unroll
  for (int j = 0; j < 10; ++j) {
    const float v = from[j] + jump.delta[j];
    trial[j] = v;
    inside = inside && (v > 0.0f) && (v < 1.0f);
  }
  return inside;
}

// A missing slot points to the first unread draw. The two branches
// may skip different numbers of out-of-box proposals.
template <class Group>
FAST_INLINE void fast_pair_propose(Group& g, int steps, bool live, int w) {
  const int base = 3 * w;
  const int end = g.ready[w] < steps ? g.ready[w] : steps;
  g.has[base] = g.has[base + 1] = g.has[base + 2] = 0;
  if (!live) {
    g.finished[w] = 1;
    return;
  }
  int start = g.done[w];
#pragma unroll
  for (int branch = 0; branch < 3; ++branch) {
    const int slot = base + branch;
    const auto* from = branch == 2 ? g.cand[base] : g.x[w];
    int s = start;
    while (s < end && !fast_apply_jump(g.queue[w][s % kFastQueue], from, g.cand[slot]))
      ++s;
    g.has[slot] = s < end;
    g.move_of[slot] = s;
    if (branch == 0) {
      if (s == end) {
        g.done[w] = s;
        g.finished[w] = s == steps;
        return;
      }
      start = s + 1;
    }
  }
}

template <class Group>
FAST_INLINE bool fast_pair_commit(Group& g, float cutoff, int w, int slot) {
  g.done[w] = g.move_of[slot] + g.has[slot];
  if (!g.has[slot]) return false;
  const float value = g.sums[slot].x;
  if (!fast_finite(value)) {
    if (!(value < 0.0f)) g.bad[w] = true;
    return false;
  }
  if (!(value > cutoff)) return false;
#pragma unroll
  for (int j = 0; j < 10; ++j) g.x[w][j] = g.cand[slot][j];
  g.lx[w] = value;
  ++g.accepted[w];
  return true;
}

// Return the slot that the walker now stands on, or -1 if it did not move.
template <class Group>
FAST_INLINE int fast_pair_accept(Group& g, float cutoff, int w) {
  const int first = 3 * w;
  if (!g.has[first]) return -1;
  const bool accepted = fast_pair_commit(g, cutoff, w, first);
  const int second = first + (accepted ? 2 : 1);
  if (fast_pair_commit(g, cutoff, w, second)) return second;
  return accepted ? first : -1;
}
