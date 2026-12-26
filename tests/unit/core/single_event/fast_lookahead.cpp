// Compare the actual queued decision helpers with an independent, serial oracle.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>

constexpr int kFastQueue = 16;
struct FastJump { float delta[10]; };
struct Score { float x; };
inline bool fast_finite(float x) { return std::isfinite(x); }
#define FAST_INLINE inline
#include "aligned_lookahead.h"

struct Group {
  float x[5][10], lx[5], cand[15][10];
  Score sums[15];
  int has[15], move_of[15], done[5], ready[5], finished[5], accepted[5];
  bool bad[5];
  FastJump queue[5][kFastQueue];
};

constexpr float cutoff = 0.5f;

// A score equal to the threshold must be rejected. Nonfinite unused
// alternatives must never set the selected chain's failure flag.
float score(const float* x) {
  if (x[0] == 0.75f) return std::numeric_limits<float>::quiet_NaN();
  if (x[0] == 0.25f) return -INFINITY;
  return x[0];
}

void run(int count, int rows, int refill, uint32_t seed) {
  std::mt19937 rng(seed);
  Group g{};
  FastJump moves[5][145]{};
  float x[5][10]{}, y[5]{};
  bool bad[5]{};
  int accepted[5]{};
  for (int w=0; w<5; ++w) {
    for (int j=0; j<10; ++j) x[w][j] = g.x[w][j] = 0.5f;
    g.lx[w] = y[w] = -1.0f;
    for (int s=0; s<count; ++s) {
      auto& jump = moves[w][s];
      jump.delta[0] = (int(rng()%13)-6) * 0.125f;
      if (s%3==1) jump.delta[9] = (int(rng()%11)-5) * 0.125f;
      if (seed==0) jump.delta[0] = 1.0f;
      if (seed==1) jump.delta[0] = 0.125f;
      if (seed==2) jump.delta[0] = s ? 0.25f : -0.125f;
      if (w>=rows) continue;
      float z[10];
      bool in=true;
      for (int j=0;j<10;++j) {
        z[j]=x[w][j]+jump.delta[j];
        if (z[j]<=0 || z[j]>=1) in=false;
      }
      if (!in) continue;
      const float value=score(z);
      bad[w] |= std::isnan(value) || value==INFINITY;
      if (std::isfinite(value) && value>cutoff) {
        ++accepted[w];
        y[w]=value;
        std::copy(z,z+10,x[w]);
      }
    }
  }
  for (int round=0;round<count+2;++round) {
    for (int w=0;w<5;++w) {
      const int last = std::min({count, g.done[w]+kFastQueue, g.ready[w]+refill});
      while (w<rows && g.ready[w]<last) {
        const int s=g.ready[w]++;
        g.queue[w][s%kFastQueue]=moves[w][s];
      }
      fast_pair_propose(g,count,w<rows,w);
      for (int k=3*w;k<3*w+3;++k)
        g.sums[k].x = g.has[k] ? score(g.cand[k]) : INFINITY;
      fast_pair_accept(g,cutoff,w);
    }
  }
  for (int w=0;w<5;++w) {
    assert(g.finished[w] && g.done[w]==(w<rows ? count : 0));
    assert(g.bad[w]==bad[w] && g.accepted[w]==accepted[w] && g.lx[w]==y[w]);
    for (int j=0;j<10;++j) assert(g.x[w][j]==x[w][j]);
  }
}

int main() {
  for (int count: {1,2,3,7,15,16,17,31,32,33,111,112,113,145})
    for (int rows=1;rows<=5;++rows)
      for (int refill: {1,6,12,16})
        for (int seed=0;seed<32;++seed) run(count,rows,refill,seed);
}
