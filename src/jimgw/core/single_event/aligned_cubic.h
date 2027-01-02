// Helpers shared by the device implementation and host contraction tests.
#pragma once

#ifdef __CUDACC__
#define CUBIC_HD __device__ __forceinline__
#else
#define CUBIC_HD inline
#endif

namespace cubic {

constexpr int tile = 128;
constexpr int terms = 25;
constexpr int moments = 88;

// The packed upper triangle follows the original ten-node solver.
CUBIC_HD int slot(int row, int col) {
  return 33 + row * (21 - row) / 2 + col - row;
}

struct Term {
  int product;
  int left;
  int right;
  int destination;
};

// Column zero of each shared basis row is one. One warp handles each
// detector, with 3 scalar, 12 linear and 10 Gram sums per tile.
CUBIC_HD Term term(int lane, int first) {
  if (lane < 3) return {lane, 0, 0, lane};
  if (lane < 15) {
    const int group = (lane - 3) / 4;
    const int i = (lane - 3) % 4;
    return {group, i + 1, 0, 3 + group * 10 + first + i};
  }
  int row = 0;
  int offset = lane - 15;
  while (offset >= 4 - row) {
    offset -= 4 - row;
    ++row;
  }
  return {2, row + 1, row + offset + 1, slot(first + row, first + row + offset)};
}

CUBIC_HD bool parse(const double* header, int cursor, int remaining,
                    int& count, int& first) {
  // Check finite ranges before any conversion to an array index.
  if (!(header[0] == cursor && header[1] >= 1 && header[1] <= tile &&
        header[1] <= remaining && header[2] >= 0 && header[2] <= 6 &&
        header[3] == 0)) return false;
  count = int(header[1]);
  first = int(header[2]);
  return count == header[1] && first == header[2];
}

CUBIC_HD void accumulate(double* sums, const double* products, const double* basis,
                         int count, int first, int lane) {
  const Term t = term(lane, first);
  double sum = 0.;
  for (int k = 0; k < count; ++k)
    sum += products[3*k + t.product] * basis[5*k + t.left] * basis[5*k + t.right];
  sums[t.destination] += sum;
}

// Apply the inverse collocation matrix B to all three linear forms and
// form G B in scratch space. One index owns each entry, free of atomics.
CUBIC_HD void right(const double* m, const double* inverse, double* scratch, int index) {
  const int i = index / 10;
  const int j = index % 10;
  double value = 0.;
  for (int k = 0; k < 10; ++k) {
    const int p = i <= k ? slot(i, k) : slot(k, i);
    value += m[p] * inverse[10*k + j];
  }
  scratch[index] = value;
  if (index < 30) {
    double linear = 0.;
    for (int k = 0; k < 10; ++k)
      linear += m[3 + i*10 + k] * inverse[10*k + j];
    scratch[100 + index] = linear;
  }
}

// Write the original nodal coordinates and upper triangle of B^T G B.
CUBIC_HD void restore(double* m, const double* inverse, const double* scratch, int index) {
  if (index < 30) m[3 + index] = scratch[100 + index];
  const int i = index / 10;
  const int j = index % 10;
  if (j < i) return;
  double value = 0.;
  for (int k = 0; k < 10; ++k)
    value += inverse[10*k + i] * scratch[10*k + j];
  m[slot(i, j)] = value;
}

}  // namespace cubic
#undef CUBIC_HD
