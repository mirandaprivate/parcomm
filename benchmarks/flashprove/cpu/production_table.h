#pragma once
// CPU execution of the production weight-table rules. No CUDA runtime required.
#include "index_stream.h"
#include "hash_commitment/hf_keeper.h"
#include "hash_commitment/hf_pads.cuh"
#include "common/coin_keys.h"

namespace flashcpu {
// W is the production signed-byte matrix, not a flattened field-element table.
// The caller supplies immutable, thread-safe reads of consecutive columns.
class ProductionRows {
public:
  using Read = std::function<void(u64, u64, int8_t *, size_t)>;
  ProductionRows(hf::HfTableParams params, Read read, const hf_key32 &making_key)
      : params_(std::move(params)), read_(std::move(read)), key_(making_key) {
    auto why = params_.table_lines_first();
    BLK_REQUIRE(why.empty(), why.c_str());
    why = params_.table_derive();
    BLK_REQUIRE(why.empty(), why.c_str());
    BLK_REQUIRE(!hf::seed_is_zero(key_), "production table needs a nonzero making key");
    BLK_REQUIRE(hf::pads_known_answers_hold(), "production pad known answers");
    std::memcpy(again_.data(), key_.w, 32);
  }
  ProductionRows(const ProductionRows &) = delete;
  ~ProductionRows() {
    hf::seed_wipe(key_);
    explicit_bzero(again_.data(), again_.size());
  }
  const hf::HfTableParams &params() const { return params_; }
  IndexShape shape() const { return hf::hf_index_shape(params_); }
  Digest configuration() const { return hf::hf_digest(params_.configuration); }
  void row(u64 row, F *message, F *tail) const {
    const auto &p = params_;
    BLK_REQUIRE(row < p.R, "production row bound");
    std::fill_n(message, p.i0, F::zero());
    const size_t width = size_t(1) << p.lcl;
    std::vector<int8_t> bytes(width);
    for (size_t matrix_row = 0; matrix_row < p.m0; ++matrix_row) {
      read_(matrix_row, row << p.lcl, bytes.data(), width);
      for (size_t column = 0; column < width; ++column) {
        const int value = bytes[column];
        message[(matrix_row << p.lcl) + column] = value < 0 ? -from_u64(-value) : from_u64(value);
      }
    }
    // Fresh buffers for each use: commit, record, fold and reconstructed columns.
    for (u64 group = 0; group < (p.nm + 7) / 8; ++group) {
      uint64_t block[8];
      hf_mask8(key_, row, group, HF_MASK_LIMIT, block);
      for (size_t offset = 0; offset < 8 && group * 8 + offset < p.nm; ++offset)
        tail[group * 8 + offset] = F{block[offset]};
      explicit_bzero(block, sizeof block);
    }
    for (u64 group = 0; group < (p.pads() + 7) / 8; ++group) {
      uint64_t block[8];
      hf::pad_block(key_, row, group, HF_MASK_LIMIT, block);
      for (size_t offset = 0; offset < 8 && group * 8 + offset < p.pads(); ++offset) {
        const u64 index = group * 8 + offset;
        BLK_REQUIRE(block[offset] == hf_mask_ref::pad(again_.data(), row, index, HF_MASK_LIMIT),
                    "production pad self-check");
        message[p.pad_entry(index)] = F{block[offset]};
      }
      explicit_bzero(block, sizeof block);
    }
    // Independently check a block at both ends, including a partial last block.
    for (u64 index : {u64(0), p.nm - 1})
      BLK_REQUIRE(tail[index].v == hf_mask_ref::mask(again_.data(), row, index, HF_MASK_LIMIT),
                  "production mask self-check");
    explicit_bzero(bytes.data(), bytes.size());
  }
  void salt(u64 position, u8 *out) const {
    uint64_t symbols[5];
    hf_salt5(key_, position, symbols);
    for (unsigned index = 0; index < 5; ++index) {
      BLK_REQUIRE(symbols[index] == hf_mask_ref::salt(again_.data(), position, index),
                  "production salt self-check");
      for (unsigned byte = 0; byte < 8; ++byte)
        out[8 * index + byte] = symbols[index] >> (8 * byte);
    }
    explicit_bzero(symbols, sizeof symbols);
  }
  std::unique_ptr<IndexStream> commit(unsigned part, unsigned keep, unsigned threads,
                                      const std::string &counter) const {
    return std::make_unique<IndexStream>(
        shape(), IndexStream::Source{}, CoinKey{}, CoinContext{}, configuration(), part, keep,
        threads, counter, false,
        [this](u64 index, F *message, F *tail) { row(index, message, tail); },
        [this](u64 position, u8 *out) { salt(position, out); });
  }

private:
  hf::HfTableParams params_;
  Read read_;
  hf_key32 key_;
  std::array<uint8_t, 32> again_{};
};
// Exact upstream anchor/leaf key schedule, including shape and configuration.
inline hf_key32 production_table_key(const CoinKey &seed, const IndexShape &shape,
                                     Digest configuration,
                                     const std::array<u8, 32> *fresh_leaf = nullptr, u32 leaf = 0) {
  auto bytes = index_name(Digest{}, shape, configuration);
  Reader in(bytes.data(), bytes.size());
  Digest ignored;
  BLK_REQUIRE(in.get(ignored) && in.get(ignored), "table name prefix");
  coin_keys::Shape words;
  while (!in.at_end()) {
    u64 word;
    BLK_REQUIRE(in.get_u64(word), "table shape words");
    words.push_back(word);
  }
  CoinKey derived =
      fresh_leaf ? coin_keys::copy_table_key(seed, leaf, fresh_leaf->data(), configuration, words)
                 : coin_keys::first_table_key(seed, configuration, words);
  hf_key32 out{};
  coin_keys::key_bytes(reinterpret_cast<u8 *>(out.w), derived);
  wipe(derived);
  return out;
}
} // namespace flashcpu
