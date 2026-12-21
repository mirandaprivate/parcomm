#pragma once
#include "production_table.h"
namespace flashcpu {
// Use the actual production HfKeeper unchanged. Only its GPU-memory and
// arithmetic callbacks are replaced with CPU work; it owns protocol ordering,
// coordinate conventions and opening serialization.
class ProductionKeeper {
public:
  ProductionKeeper(const ProductionRows &rows, unsigned columns, unsigned part, unsigned keep,
                   unsigned threads, const std::string &counter)
      : params_(rows.params()), shown_(hf::hf_shown(params_, columns)),
        store_(rows.commit(part, keep, threads, counter)) {
    BLK_REQUIRE(keep <= unsigned(params_.ln - shown_.c), "keep level exceeds production cap");
    seams_.make_u = [this](const Ext *fold, const Ext *rw, Ext *omega) {
      BLK_REQUIRE(coefficients_.empty(), "production fold already live");
      const auto *point = reinterpret_cast<const E *>(rw);
      std::vector<E> gamma(params_.b);
      BlockSums blocks;
      blocks.k_lo = params_.lcl;
      blocks.count = params_.m0;
      std::vector<E> low(params_.lcl);
      blocks.low = low.data();
      for (int index = 0; index < params_.b; ++index)
        gamma[index] = point[params_.b - 1 - index];
      for (int index = 0; index < params_.lcl; ++index)
        low[index] = point[params_.lk - 1 - index];
      std::vector<E> expected(params_.R);
      eq_table(gamma.data(), params_.b, expected.data());
      check_equal(expected.data(), reinterpret_cast<const E *>(fold), expected.size());
      std::vector<E> message, tail;
      store_->fold(gamma.data(), message, tail, &blocks);
      coefficients_.assign(size_t(1) << params_.lc, E::zero());
      std::copy(tail.begin(), tail.end(), coefficients_.begin());
      std::copy(message.begin(), message.end(), coefficients_.begin() + params_.nm);
      std::copy(blocks.sums.begin(), blocks.sums.end(), reinterpret_cast<E *>(omega));
      explicit_bzero(message.data(), message.size() * sizeof(E));
      explicit_bzero(tail.data(), tail.size() * sizeof(E));
    };
    seams_.u_cells = [this](u64 first, u64 count, Ext *out) {
      BLK_REQUIRE(first <= coefficients_.size() && count <= coefficients_.size() - first,
                  "production folded interval");
      std::copy_n(coefficients_.data() + first, count, reinterpret_cast<E *>(out));
    };
    seams_.make_columns = [this](const uint64_t *positions, int count) {
      auto at =
          PositionList::from_draws(std::vector<u64>(positions, positions + count), params_.ln);
      words_ = store_->production_words(at, shown_.c);
      BLK_REQUIRE(words_.size() == shown_.shown_words, "production show size");
    };
    seams_.show = [this](uint32_t *out) {
      BLK_REQUIRE(words_.size() == shown_.shown_words, "production show before columns");
      std::copy(words_.begin(), words_.end(), out);
    };
    seams_.forget = [this]() { clear(); };
    reset_columns(columns);
  }
  // Move between the anchor's one-time test, LINK, and a later opening without
  // rebuilding the tree or resetting the durable spent-column counter.
  void reset_columns(unsigned columns) {
    BLK_REQUIRE(coefficients_.empty() && words_.empty(),
                "finish the previous opening before changing its plan");
    shown_ = hf::hf_shown(params_, columns);
    hf::HfCard memory;
    memory.take = [this](size_t bytes) -> void * {
      auto *out = std::malloc(bytes);
      BLK_REQUIRE(out || !bytes, "CPU allocation");
      allocations_[out] = bytes;
      return out;
    };
    memory.give = [this](void *address) {
      auto found = allocations_.find(address);
      BLK_REQUIRE(found != allocations_.end(), "CPU allocation ownership");
      explicit_bzero(address, found->second);
      allocations_.erase(found);
      std::free(address);
    };
    memory.fetch = [](void *to, const void *from, size_t bytes) { std::memcpy(to, from, bytes); };
    keeper_ = std::make_unique<hf::HfKeeper>(
        params_, shown_, seams_, memory, store_->commitment(), store_->record(),
        [this](u64 count) { return store_->begin(count); }, 4096);
  }
  ~ProductionKeeper() { clear(); }
  hf::HfKeeper &holder() { return *keeper_; }
  IndexKey key() const { return store_->key(); }

private:
  static void check_equal(const E *left, const E *right, size_t count) {
    for (size_t index = 0; index < count; ++index)
      BLK_REQUIRE(left[index] == right[index], "production fold coordinates");
  }
  void clear() {
    explicit_bzero(coefficients_.data(), coefficients_.size() * sizeof(E));
    coefficients_.clear();
    explicit_bzero(words_.data(), words_.size() * sizeof(u32));
    words_.clear();
  }
  hf::HfTableParams params_;
  hf::HfShown shown_;
  std::unique_ptr<IndexStream> store_;
  HfSeams seams_;
  std::vector<E> coefficients_;
  std::vector<u32> words_;
  std::map<void *, size_t> allocations_;
  std::unique_ptr<hf::HfKeeper> keeper_;
};
} // namespace flashcpu
