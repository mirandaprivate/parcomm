// Small synthetic differential test; never used to report model timings.
#include "production_keeper.h"
#include "hash_commitment/hf_tree_ref.h"
#include "hash_commitment/hf_code_ref.h"
#include "production_layout.h"
#include <atomic>
#include <cstdio>
using namespace flashcpu;
static void check(bool ok, const char *what) {
  if (!ok) {
    fprintf(stderr, "FAIL: %s\n", what);
    exit(1);
  }
}
static std::string counter_name() {
  char path[] = "/tmp/flashprove-production-XXXXXX";
  int fd = mkstemp(path);
  check(fd >= 0, "counter reservation");
  close(fd);
  unlink(path);
  return path;
}
int main() {
  hf::HfTableParams params;
  params.lk = 4;
  params.b = 3;
  params.m0 = 5;
  params.i0 = 32;
  params.nm = 7;
  params.ln = 7;
  params.answers = 2;
  params.configuration[0] = 0x43505550;
  check(params.table_derive().empty(), "production parameters");
  CoinKey seed{};
  seed.w[0] = 837;
  auto key =
      production_table_key(seed, hf::hf_index_shape(params), hf::hf_digest(params.configuration));
  std::atomic<u64> reads{0};
  auto read = [&](u64 row, u64 first, int8_t *out, size_t count) {
    ++reads;
    for (size_t index = 0; index < count; ++index)
      out[index] = int((row * 19 + first + index) % 256) - 128;
  };
  ProductionRows rows(params, read, key);
  // Independent production reference: direct polynomial evaluation and tree hash.
  std::vector<std::vector<u64>> encoded(params.R, std::vector<u64>(params.n));
  std::vector<F> message(params.i0), tail(params.nm);
  auto shape = rows.shape();
  for (u64 row = 0; row < params.R; ++row) {
    rows.row(row, message.data(), tail.data());
    std::vector<u64> coefficients(params.KD);
    for (size_t index = 0; index < params.nm; ++index)
      coefficients[index] = tail[index].v;
    for (size_t index = 0; index < params.i0; ++index)
      coefficients[params.nm + index] = message[index].v;
    for (u64 position = 0; position < params.n; ++position)
      encoded[row][position] =
          hfr::enc_at(params.ln, coefficients.data(), coefficients.size(), position);
  }
  std::vector<uint32_t> leaves(params.n * DW);
  for (u64 position = 0; position < params.n; ++position) {
    std::vector<u64> column(params.R);
    for (u64 row = 0; row < params.R; ++row)
      column[row] = encoded[row][position];
    u64 salt[5];
    for (int index = 0; index < 5; ++index)
      salt[index] = hf_mask_ref::salt(reinterpret_cast<u8 *>(key.w), position, index);
    hf_tree_ref::leaf(leaves.data() + position * DW, column.data(), params.R, salt, params.ln, 0,
                      position, params.configuration);
  }
  auto tree = hf_tree_ref::whole(leaves, params.ln, params.configuration);
  unsigned cases = 0;
  for (unsigned threads : {1u, 4u})
    for (unsigned part : {2u, 4u, 7u}) {
      const auto path = counter_name();
      auto table = rows.commit(part, 1, threads, path);
      check(table->commitment() == digest_bytes(hf::hf_digest(tree.back().data())),
            "production reference root");
      auto positions = PositionList::from_draws({0, 1, 1, 17, 127}, params.ln);
      Writer proof;
      std::vector<F> columns;
      table->open(positions, proof, columns);
      for (size_t index = 0; index < positions.size(); ++index)
        for (size_t row = 0; row < params.R; ++row)
          check(columns[index * params.R + row].v == encoded[row][positions[index]],
                "production reference columns");
      Reader reader(proof.bytes().data(), proof.bytes().size());
      Opening verified;
      const auto oracle = index_tree(shape, rows.configuration());
      check(read_opening(reader, oracle, positions, verified) && reader.at_end() &&
                check_opening(table->key().root, oracle, positions, verified),
            "upstream opening verifier");
      auto keeper_path = counter_name();
      ProductionKeeper production(rows, positions.draws().size(), part, 1, threads, keeper_path);
      reads = 0;
      Writer native_bytes;
      std::vector<F> native_columns;
      production.holder().open(positions, native_bytes, native_columns);
      check(reads == params.R * params.m0, "one weight traversal for all queried runs");
      check(native_bytes.bytes() == proof.bytes() && native_columns == columns,
            "unchanged HfKeeper serialization");
      std::vector<E> gamma(params.b, E::from(from_u64(17))), first_message, first_tail,
          second_message, second_tail;
      BlockSums sums;
      sums.k_lo = params.lcl;
      sums.count = params.m0;
      std::vector<E> low(params.lcl, E::from(from_u64(13)));
      sums.low = low.data();
      auto second_sums = sums;
      table->fold(gamma.data(), first_message, first_tail, &sums);
      production.holder().fold(gamma.data(), second_message, second_tail, &second_sums);
      check(first_message == second_message && first_tail == second_tail &&
                sums.sums == second_sums.sums,
            "unchanged HfKeeper fold and omega coordinates");
      production.holder().forget();
      unlink(keeper_path.c_str());
      unlink(path.c_str());
      ++cases;
    }
  hf::seed_wipe(key);
  wipe(seed);
  // Large-domain interval checks require only a tiny window, not 2^33 storage.
  for (unsigned domain : {32u, 33u, 34u}) {
    Code code{domain, 19, 7};
    std::vector<F> msg(code.ell), rnd(code.r), got(16);
    std::vector<u64> coefficients(code.dim());
    for (size_t index = 0; index < coefficients.size(); ++index)
      coefficients[index] = index * 19 + 7;
    for (size_t index = 0; index < code.r; ++index)
      rnd[index] = F{coefficients[index]};
    for (size_t index = 0; index < code.ell; ++index)
      msg[index] = F{coefficients[index + code.r]};
    for (u64 first : {u64(0), (u64(1) << domain) - 16}) {
      auto tw = interval_twiddles(domain, 4, first);
      encode_interval(code, msg.data(), rnd.data(), 4, first, tw, got.data());
      for (unsigned index = 0; index < 16; ++index)
        check(got[index].v ==
                  hfr::enc_at(domain, coefficients.data(), coefficients.size(), first + index),
              "large-domain interval");
    }
  }
  for (int moe : {0, 1})
    for (int log_columns : {4, 6, 8}) {
      weight_layout::ShapeW model;
      model.moeMode = moe;
      model.L = 2;
      model.d = 8;
      model.dh = 2;
      model.hdR = 8;
      model.dkv = 4;
      model.dq = 8;
      model.f = 12;
      model.fe = 6;
      model.NE = 3;
      model.V = 13;
      auto layout = weight_layout::layoutW(model, log_columns, 4, 0, 1);
      auto tensor = [](const weight_layout::UnitW &unit,
                       const std::vector<u64> &indices) -> int64_t {
        u64 value = unit.X * 31 + unit.l;
        for (auto index : indices)
          value = value * 19 + index;
        return int64_t(value % 60001) - 30000;
      };
      ProductionLayout source(layout, tensor);
      std::vector<int8_t> expected(layout.m0 * layout.k, 0);
      for (const auto &unit : layout.U) {
        size_t count = 1;
        for (const auto &group : unit.g)
          count *= group.R;
        for (size_t linear = 0; linear < count; ++linear) {
          size_t remaining = linear;
          u64 row = 0, pitch = 1, column = 0;
          std::vector<u64> indices;
          for (const auto &group : unit.g) {
            u64 index = remaining % group.R;
            remaining /= group.R;
            indices.push_back(index);
            u64 left, col;
            if (group.cls == 'A') {
              left = group.take ? 0 : index;
              col = group.take ? index : 0;
            } else if (group.cls == 'S') {
              left = index >> group.take;
              col = index & ((u64(1) << group.take) - 1);
            } else {
              const unsigned rest = group.z - group.take;
              col = (index >> rest) & ((u64(1) << group.take) - 1);
              left = ((index >> group.z) << rest) | (index & ((u64(1) << rest) - 1));
            }
            row += pitch * left;
            pitch *= group.left;
            column |= col << group.cb0;
          }
          int64_t value = tensor(unit, indices);
          for (int digit = 0; digit < unit.nlw; ++digit) {
            int byte = int((u64(value) + 128) & 255) - 128;
            value = (value - byte) / 256;
            expected[(unit.off + row + pitch * digit) * layout.k + column] = byte;
          }
        }
      }
      for (u64 row = 0; row < layout.m0; ++row)
        for (u64 column = 0; column < layout.k; ++column)
          check(source.cell(row, column) == expected[row * layout.k + column],
                "production tensor layout and signed digits");
    }
  printf("PASS production encoding/root/columns/opening: %u configurations\n", cases);
  printf("PASS 32/33/34-bit domains; six dense/MoE layouts; one traversal per opening\n");
}
