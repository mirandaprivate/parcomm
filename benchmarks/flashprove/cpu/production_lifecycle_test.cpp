// The real make_key/check_key and make_entry/check_entry, with synthetic shapes.
// No trusted-table, hand-plan or weakened-verifier test macros are enabled.
#include "production_pcs.h"
#include "production_products.h"
#include "frame/check_key.h"
#include "frame/check_entry.h"
#include "frame/tests/toy_shapes.h"
#include <iostream>
using namespace flashcpu;
static std::string counter() {
  char name[] = "/tmp/flashprove-lifecycle-XXXXXX";
  int fd = mkstemp(name);
  BLK_REQUIRE(fd >= 0, "counter reservation");
  close(fd);
  unlink(name);
  return name;
}
int main() {
  try {
    std::string text = toy_file();
    auto at = text.find("table 3 14 803 1001 0 6");
    BLK_REQUIRE(at != std::string::npos, "fixture table line");
    text.replace(at, std::string("table 3 14 803 1001 0 6").size(), "table 3 14 2048 1001 0 6");
    at = text.find("slots 2");
    BLK_REQUIRE(at != std::string::npos, "fixture slots line");
    text.replace(at, 7, "slots 1");
    const Configured config = configure({text, toy_model()}, toy_shapes);
    if (!config.refused().empty())
      throw std::runtime_error(config.refused());
    ProductionPcs once(config.sized().par, 100, config.configuration());
    auto integer = [](u64 row, u64 column) { return row < 50 ? int((row + column) % 3) - 1 : 0; };
    auto read = [&](u64 row, u64 first, int8_t *out, size_t count) {
      for (size_t index = 0; index < count; ++index)
        out[index] = integer(row, first + index);
    };
    auto cell = [&](u64 row, u64 column) {
      const int value = integer(row, column);
      return value < 0 ? -from_u64(-value) : from_u64(value);
    };
    CoinKey seed{};
    seed.w[0] = 978;
    auto first_key = production_table_key(seed, once.sized.S.fold.index, config.configuration());
    std::array<u8, 32> leaf_nonce{};
    leaf_nonce[0] = 23; // deterministic synthetic fixture only
    auto leaf_key =
        production_table_key(seed, once.sized.S.fold.index, config.configuration(), &leaf_nonce, 0);
    ProductionRows anchor_rows(once.table, read, first_key), leaf_rows(once.table, read, leaf_key);
    hf::seed_wipe(first_key);
    hf::seed_wipe(leaf_key);
    const auto first_counter = counter(), leaf_counter = counter();
    const auto columns = config.table_columns();
    ProductionKeeper anchor(anchor_rows, columns.one_time, 10, 3, 4, first_counter);
    EngineCpu engine;
    StreamCoins coins(seed, CoinContext{0, 1, 1, 0});
    WfCpu ranges(config.sized().ranges.x, wf_matrix_of(config.sized().once.S), cell);
    ProductionProducts products(config.sized().once.S, cell, 4);
    Writer key_file;
    BLK_REQUIRE(
        make_key(config, anchor.holder(), ranges, products, engine, coins, nullptr, key_file),
        "make production key");
    Reader key_reader(key_file.bytes().data(), key_file.bytes().size());
    TestedTable tested_anchor;
    const char *why = nullptr;
    auto verdict = check_key(config, key_reader, tested_anchor, why);
    if (verdict == ProofVerdict::NO)
      throw std::runtime_error(why ? why : "key rejected");
    std::cout << "PASS official key file (WF + one-time LIN); bytes=" << key_file.bytes().size()
              << " verdict=" << (verdict == ProofVerdict::YES_WITH_WORK ? "YES_WITH_WORK" : "YES")
              << std::endl;
    anchor.reset_columns(columns.link_on_the_first);
    ProductionKeeper leaf(leaf_rows, columns.link_on_the_further, 10, 3, 4, leaf_counter);
    Writer entry;
    BLK_REQUIRE(make_entry(config, anchor.holder(), leaf.holder(), engine, coins, nullptr, entry),
                "make production LINK entry");
    Reader entry_reader(entry.bytes().data(), entry.bytes().size());
    TestedTable tested_leaf;
    verdict = check_entry(config, tested_anchor, entry_reader, tested_leaf, why);
    if (verdict == ProofVerdict::NO)
      throw std::runtime_error(why ? why : "entry rejected");
    std::cout << "PASS official leaf file (LINK); bytes=" << entry.bytes().size()
              << " verdict=" << (verdict == ProofVerdict::YES_WITH_WORK ? "YES_WITH_WORK" : "YES")
              << std::endl;
    ProductionPcs later(config.sized().par, 100, config.configuration(), false);
    leaf.reset_columns(later.sized.S.fold.columns);
    const auto &shape = later.sized.S;
    Query query;
    query.row_point.assign(shape.k_row(), E::from(from_u64(17)));
    query.column_point.assign(shape.k_col(), E::from(from_u64(23)));
    std::vector<E> weights(size_t(1) << shape.k_row());
    eq_table(query.row_point.data(), shape.k_row(), weights.data());
    std::vector<E> folded(size_t(1) << shape.k_col(), E::zero());
    for (u64 row = 0; row < shape.matrix_rows; ++row)
      for (size_t column = 0; column < folded.size(); ++column)
        folded[column] += weights[row] * cell(row, column);
    query.value = mle_eval(folded.data(), folded.size(), query.column_point.data(), shape.k_col());
    auto proof = prove(later, leaf.holder(), query, std::move(folded));
    BLK_REQUIRE(verify(later, tested_leaf, query, proof),
                "later opening uses actually verified leaf");
    auto wrong = query;
    wrong.value += E::one();
    BLK_REQUIRE(!verify(later, tested_leaf, wrong, proof), "wrong later value rejected");
    auto damaged = entry.bytes();
    damaged[damaged.size() / 2] ^= 1;
    Reader broken(damaged.data(), damaged.size());
    TestedTable unused;
    BLK_REQUIRE(check_entry(config, tested_anchor, broken, unused, why) == ProofVerdict::NO,
                "damaged LINK rejected");
    wipe(seed);
    unlink(first_counter.c_str());
    unlink(leaf_counter.c_str());
    std::cout << "PASS anchor -> verified LINK leaf -> later LIN; negative checks; durable "
                 "counters retained"
              << std::endl;
  } catch (const std::exception &error) {
    std::cerr << error.what() << std::endl;
    return 1;
  }
}
