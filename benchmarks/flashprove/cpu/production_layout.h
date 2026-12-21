#pragma once
#include "production_table.h"
namespace flashcpu {
namespace weight_layout {
using std::vector;
using E = blk::E;
static const E E0 = E::zero(), E1 = E::one();
static E ebase(u64 value) { return E::from(from_u64(value)); }
static E esub(const E &left, const E &right) { return left - right; }
static E emul(const E &left, const E &right) { return left * right; }
constexpr int SW = 8;
// Reuse the production tensor-group layout verbatim.
#include "common/weight_layout.h"
} // namespace weight_layout

// CPU counterpart of cellWm's address decoding (weights_commitment/kernels.cuh).
// Input callback reads committed INTEGER weights, after model quantization.
// It must return zero for absent q/k heads. GGUF decoding is not performed here.
class ProductionLayout {
public:
  using TensorRead = std::function<int64_t(const weight_layout::UnitW &, const std::vector<u64> &)>;
  ProductionLayout(weight_layout::LayW layout, TensorRead read)
      : layout_(std::move(layout)), read_(std::move(read)) {
    BLK_REQUIRE(!layout_.U.empty(), "empty production layout");
  }
  int8_t cell(u64 row, u64 column) const {
    BLK_REQUIRE(row < layout_.m0 && column < layout_.k, "weight matrix bounds");
    auto where = std::upper_bound(
        layout_.U.begin(), layout_.U.end(), row,
        [](u64 index, const weight_layout::UnitW &unit) { return index < unit.off; });
    if (where == layout_.U.begin())
      return 0;
    const auto &unit = *--where;
    u64 remaining = row - unit.off;
    if (remaining >= unit.rows || column >> unit.ncb)
      return 0;
    std::vector<u64> indices;
    indices.reserve(unit.g.size());
    for (const auto &group : unit.g) {
      const u64 left = remaining % group.left;
      remaining /= group.left;
      const u64 col = (column >> group.cb0) & ((u64(1) << group.take) - 1);
      u64 index;
      if (group.cls == 'A')
        index = group.take ? col : left;
      else if (group.cls == 'S')
        index = (left << group.take) | col;
      else {
        const unsigned rest = group.z - group.take;
        index = ((left >> rest) << group.z) | (col << rest) | (left & ((u64(1) << rest) - 1));
      }
      if (index >= group.R)
        return 0;
      indices.push_back(index);
    }
    BLK_REQUIRE(remaining < unsigned(unit.nlw), "weight digit bound");
    int64_t value = read_(unit, indices);
    // Exact signed base-256 digits; reject overflow instead of silently dropping
    // a final carry (not every int16 is representable by two balanced digits).
    int selected = 0;
    for (int digit = 0; digit < unit.nlw; ++digit) {
      const int byte = int((u64(value) + 128) & 255) - 128;
      if (u64(digit) == remaining)
        selected = byte;
      value = value / 256 + (value % 256 - byte) / 256;
    }
    BLK_REQUIRE(value == 0, "integer outside production digit range");
    return int8_t(selected);
  }
  void read(u64 row, u64 first, int8_t *out, size_t count) const {
    BLK_REQUIRE(first <= layout_.k && count <= layout_.k - first, "weight interval bound");
    for (size_t index = 0; index < count; ++index)
      out[index] = cell(row, first + index);
  }
  const weight_layout::LayW &layout() const { return layout_; }

private:
  weight_layout::LayW layout_;
  TensorRead read_;
};
} // namespace flashcpu
