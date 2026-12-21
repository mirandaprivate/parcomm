// Upstream IndexCpu smoke test and allocation planner. No IndexStream instance.
#include "native_pcs.h"
#include "iop/index_cpu.h"
#include <iostream>
#include <iomanip>
using namespace flashcpu;
int main(int argc, char **argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "plan") {
      for (u64 entries : {8053329920ULL, 70599843840ULL}) {
        const u64 matrix_rows = (1ULL << 20) - 1027;
        NativePcs pcs(ceil_log2((entries + matrix_rows - 1) / matrix_rows), matrix_rows, 0);
        const auto &s = pcs.sized.S.fold.index;
        const long double unit = (1ULL << 30);
        const long double input = (long double)s.rows() * s.plain() * sizeof(F);
        const long double message = (long double)s.rows() * s.code.ell * sizeof(F);
        const long double tail = (long double)s.rows() * s.code.r * sizeof(F);
        const long double word = (long double)s.rows() * s.code.n() * sizeof(F);
        std::cout << std::fixed << std::setprecision(6) << "entries=" << entries
                  << " sizeof_F=" << sizeof(F) << " table_rows=" << s.rows()
                  << " plain=" << s.plain() << " ell=" << s.code.ell << " n=" << s.code.n()
                  << " input_GiB=" << input / unit << " message_GiB=" << message / unit
                  << " tail_GiB=" << tail / unit << " codeword_GiB=" << word / unit
                  << " encode_live_arrays_lower_bound_GiB="
                  << (input + message + tail + word) / unit
                  << " (excludes_Merkle_encoder_workspace_and_opening)\n";
      }
      return 0;
    }
    NativePcs pcs(3, 100, 3);
    const auto &s = pcs.sized.S;
    Table rows(1, s.fold.index.rows(), s.fold.index.plain());
    auto cell = [](u64 row, u64 col) { return from_u64((row * 317 + col * 997) % 256); };
    for (u64 table_row = 0; table_row < rows.rows; ++table_row)
      for (u64 row = 0; row < s.matrix_rows; ++row)
        for (u64 pos = 0; pos < (1ULL << s.k_lo); ++pos)
          rows.a[table_row * rows.len + (row << s.k_lo) + pos] =
              cell(row, (table_row << s.k_lo) + pos);
    CoinKey seed{};
    seed.w[0] = 194;
    StreamCoins coins(seed, CoinContext{});
    IndexCpu index(s.fold.index, rows, coins, pcs.configuration);
    const auto key = index.key();
    Query q;
    q.row_point.assign(s.k_row(), E::from(from_u64(17)));
    q.column_point.assign(s.k_col(), E::from(from_u64(23)));
    std::vector<E> weights(1ULL << s.k_row());
    eq_table(q.row_point.data(), s.k_row(), weights.data());
    std::vector<E> w(1ULL << s.k_col(), E::zero());
    for (u64 row = 0; row < s.matrix_rows; ++row)
      for (size_t col = 0; col < w.size(); ++col)
        w[col] += weights[row] * cell(row, col);
    q.value = mle_eval(w.data(), w.size(), q.column_point.data(), s.k_col());
    auto proof = prove(pcs, index, q, w);
    if (!verify(pcs, key, q, proof))
      throw std::runtime_error("native IndexCpu proof rejected");
    auto bad = q;
    bad.value += E::one();
    if (verify(pcs, key, bad, proof))
      throw std::runtime_error("false evaluation accepted");
    auto corrupt = proof;
    corrupt.shared[corrupt.shared.size() / 2] ^= 1;
    if (verify(pcs, key, q, corrupt))
      throw std::runtime_error("corrupted proof accepted");
    std::cout << "PASS upstream IndexCpu (unmodified): honest proof, false value rejection, "
                 "corrupted proof rejection\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
