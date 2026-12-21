#include "production_pcs.h"
#include "production_layout.h"
#include "frame/tests/toy_file.h"
#include <iostream>
#include <fstream>
using namespace flashcpu;
int main(int argc, char **argv) {
  try {
    std::string policy_text = toy_file();
    const auto start = policy_text.find("table 3 14 803 1001 0 6");
    BLK_REQUIRE(start != std::string::npos, "test fixture table line");
    policy_text.replace(start, std::string("table 3 14 803 1001 0 6").size(),
                        "table 3 14 2048 1001 0 6");
    if (argc == 3 && std::string(argv[1]) == "fixture") {
      std::ofstream policy_file(std::string(argv[2]) + ".policy");
      policy_file << policy_text;
      std::ofstream matrix_file(std::string(argv[2]) + ".W", std::ios::binary);
      for (int row = 0; row < 100; ++row)
        for (int column = 0; column < 64; ++column) {
          int8_t byte = (row * 37 + column * 19) % 256 - 128;
          matrix_file.write(reinterpret_cast<char *>(&byte), 1);
        }
      return policy_file && matrix_file ? 0 : 1;
    }
    Parameters policy;
    std::string why;
    BLK_REQUIRE(read_parameters(policy_text, policy, why), why.c_str());
    // Fixture digest, not a model identity; the real CLI hashes its public files.
    Digest configuration{};
    configuration.w[0] = 0x50524f44;
    ProductionPcs pcs(policy, 100, configuration);
    CoinKey seed{};
    seed.w[0] = 194;
    auto making_key = production_table_key(seed, pcs.sized.S.fold.index, configuration);
    auto cell = [](u64 row, u64 column) { return int((row * 37 + column * 19) % 256) - 128; };
    auto read = [&](u64 row, u64 first, int8_t *out, size_t count) {
      for (size_t index = 0; index < count; ++index)
        out[index] = cell(row, first + index);
    };
    ProductionRows rows(pcs.table, read, making_key);
    char path[] = "/tmp/flashprove-production-lin-XXXXXX";
    int fd = mkstemp(path);
    BLK_REQUIRE(fd >= 0, "counter reservation");
    close(fd);
    unlink(path);
    ProductionKeeper keeper(rows, pcs.sized.S.fold.columns, 10, 3, 4, path);
    const auto &shape = pcs.sized.S;
    Query query;
    query.row_point.assign(shape.k_row(), E::from(from_u64(17)));
    query.column_point.assign(shape.k_col(), E::from(from_u64(23)));
    std::vector<E> weights(u64(1) << shape.k_row());
    eq_table(query.row_point.data(), shape.k_row(), weights.data());
    std::vector<E> folded(u64(1) << shape.k_col(), E::zero());
    for (u64 row = 0; row < shape.matrix_rows; ++row)
      for (size_t column = 0; column < folded.size(); ++column) {
        const int value = cell(row, column);
        folded[column] += weights[row] * (value < 0 ? -from_u64(-value) : from_u64(value));
      }
    query.value = mle_eval(folded.data(), folded.size(), query.column_point.data(), shape.k_col());
    const auto proof = prove(pcs, keeper.holder(), query, folded);
    auto verification_key = keeper.key();
    // Distances are verifier parameters from one sizing pass, never proof data.
    verification_key.table = pcs.sized.S.fold.index;
    BLK_REQUIRE(verify(pcs, verification_key, query, proof), "production LIN accepted");
    auto bad = query;
    bad.value += E::one();
    BLK_REQUIRE(!verify(pcs, verification_key, bad, proof), "wrong evaluation rejected");
    auto corrupted = proof;
    corrupted.shared[corrupted.shared.size() / 2] ^= 1;
    BLK_REQUIRE(!verify(pcs, verification_key, query, corrupted), "corrupted opening rejected");
    unlink(path);
    hf::seed_wipe(making_key);
    wipe(seed);
    std::cout << "PASS production HfKeeper + policy-derived one-time LIN + "
                 "honest/wrong-value/corrupt-proof checks; bytes="
              << proof.first.size() + proof.path.size() + proof.shared.size() + proof.second.size()
              << std::endl;
  } catch (const std::exception &error) {
    std::cerr << error.what() << std::endl;
    return 1;
  }
}
