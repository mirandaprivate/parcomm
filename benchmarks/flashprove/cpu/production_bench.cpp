#include "production_pcs.h"
#include "frame/heads.h"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/resource.h>
using namespace flashcpu;
using Clock = std::chrono::steady_clock;
static double seconds(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}
static std::vector<u8> read_file(const std::string &path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file || file.tellg() < 0 || file.tellg() > (1LL << 30))
    throw std::runtime_error("invalid metadata/proof file");
  std::vector<u8> bytes(size_t(file.tellg()));
  file.seekg(0);
  file.read(reinterpret_cast<char *>(bytes.data()), bytes.size());
  if (!file)
    throw std::runtime_error("file read failed");
  return bytes;
}
static void save(const std::string &path, const std::vector<u8> &bytes) {
  int fd = ::open(path.c_str(), O_CREAT | O_EXCL | O_WRONLY, 0600);
  if (fd < 0)
    throw std::runtime_error("output must be a new file: " + path);
  size_t offset = 0;
  while (offset < bytes.size()) {
    const auto count = ::write(fd, bytes.data() + offset, bytes.size() - offset);
    if (count <= 0) {
      close(fd);
      throw std::runtime_error("output write failed");
    }
    offset += count;
  }
  const bool ok = fsync(fd) == 0;
  close(fd);
  if (!ok)
    throw std::runtime_error("output sync failed");
}
static IndexKey key_of(const ProductionPcs &pcs, const ProductionKeeper &keeper) {
  auto key = keeper.key();
  key.table = pcs.sized.S.fold.index;
  return key;
}
int main(int argc, char **argv) {
  try {
    if (argc < 5)
      throw std::runtime_error("usage: production_bench plan|prove|verify POLICY MATRIX_ROWS "
                               "PREFIX [W_I8 THREADS PART KEEP]");
    const std::string mode = argv[1], prefix = argv[4];
    auto policy_bytes = read_file(argv[2]);
    std::string policy_text(policy_bytes.begin(), policy_bytes.end());
    const u64 matrix_rows = std::stoull(argv[3]);
    Parameters policy;
    std::string why;
    if (!read_parameters(policy_text, policy, why))
      throw std::runtime_error(why);
    const auto configuration = configuration_digest(
        {policy_text,
         "CPU-PCS-W-v1 signed-byte row-major matrix rows=" + std::to_string(matrix_rows) + "\n"});
    auto start = Clock::now();
    ProductionPcs pcs(policy, matrix_rows, configuration);
    double setup = seconds(start);
    const auto &shape = pcs.sized.S;
    std::cout << std::setprecision(12) << "setup_seconds=" << setup << " W_rows=" << matrix_rows
              << " W_columns=" << pcs.table.k << " encoded_rows=" << pcs.table.R
              << " code_length=" << pcs.table.n << " queries=" << shape.fold.columns << std::endl;
    if (mode == "plan")
      return 0;
    if (mode == "verify") {
      start = Clock::now();
      auto data = read_file(prefix + ".statement");
      Reader statement(data.data(), data.size());
      IndexKey key;
      key.table = shape.fold.index;
      key.made_under = configuration;
      if (!statement.get(key.root))
        throw std::runtime_error("missing root");
      key.rec.y.resize(key.table.rows() * key.table.answers);
      for (auto &value : key.rec.y)
        if (!statement.get(value))
          throw std::runtime_error("record decode");
      Query query;
      query.row_point.resize(shape.k_row());
      query.column_point.resize(shape.k_col());
      for (auto *point : {&query.row_point, &query.column_point})
        for (auto &value : *point)
          if (!statement.get(value))
            throw std::runtime_error("point decode");
      if (!statement.get(query.value) || !statement.at_end())
        throw std::runtime_error("statement decode");
      auto encoded = read_file(prefix + ".proof");
      Reader input(encoded.data(), encoded.size());
      NativeProof proof;
      for (auto *part : {&proof.first, &proof.path, &proof.shared, &proof.second}) {
        u64 count;
        if (!input.get_u64(count) || count > encoded.size())
          throw std::runtime_error("proof framing");
        auto *bytes = input.take(count);
        if (!bytes)
          throw std::runtime_error("truncated proof");
        part->assign(bytes, bytes + count);
      }
      const bool accepted = input.at_end() && verify(pcs, key, query, proof);
      std::cout << "verify_decode_io_seconds=" << seconds(start) << " verified=" << accepted
                << std::endl;
      return accepted ? 0 : 2;
    }
    if (mode != "prove" || argc != 9)
      throw std::runtime_error("prove needs W_I8 THREADS PART KEEP");
    const unsigned threads = std::stoul(argv[6]), part = std::stoul(argv[7]),
                   keep = std::stoul(argv[8]);
    if (!threads || threads > 64 || part > 30 || part > unsigned(pcs.table.ln) || keep > part ||
        keep > unsigned(pcs.table.ln - hf::hf_shown(pcs.table, shape.fold.columns).c))
      throw std::runtime_error("invalid CPU memory plan");
    int fd = ::open(argv[5], O_RDONLY);
    struct stat stat{};
    if (fd < 0 || fstat(fd, &stat) || u64(stat.st_size) != matrix_rows * pcs.table.k)
      throw std::runtime_error("W file must contain exactly m0*2^lk signed bytes");
    void *mapping = mmap(nullptr, stat.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapping == MAP_FAILED)
      throw std::runtime_error("W mmap failed");
    auto read = [&](u64 row, u64 column, int8_t *out, size_t count) {
      std::memcpy(out, static_cast<const int8_t *>(mapping) + row * pcs.table.k + column, count);
    };
    u8 fresh[32];
    fresh32(fresh);
    auto seed = coin_key_from_bytes(fresh);
    wipe(fresh, sizeof fresh);
    start = Clock::now();
    auto making_key = production_table_key(seed, shape.fold.index, configuration);
    wipe(seed);
    std::cerr << "phase=commit" << std::endl;
    ProductionRows rows(pcs.table, read, making_key);
    hf::seed_wipe(making_key);
    ProductionKeeper keeper(rows, shape.fold.columns, part, keep, threads, prefix + ".counter");
    const auto key = key_of(pcs, keeper);
    const double commit = seconds(start);
    std::cerr << "phase=open commit_seconds=" << commit << std::endl;
    Query query;
    query.row_point.resize(shape.k_row());
    query.column_point.resize(shape.k_col());
    fresh32(fresh);
    seed = coin_key_from_bytes(fresh);
    wipe(fresh, sizeof fresh);
    StreamCoins coins(seed, CoinContext{0, 1, 3, 0});
    wipe(seed);
    for (auto *point : {&query.row_point, &query.column_point})
      for (auto &value : *point)
        coins.fill(value.c, 3);
    start = Clock::now();
    std::vector<E> weights(u64(1) << shape.k_row());
    eq_table(query.row_point.data(), shape.k_row(), weights.data());
    std::vector<E> folded(pcs.table.k, E::zero());
    // Traverse W in row order. A column-major pass faults a different page for
    // every byte at model scale. The exact signed-byte multiplication table also
    // avoids repeating the same field multiplication across a row.
    std::vector<std::vector<E>> partial(threads, std::vector<E>(pcs.table.k, E::zero()));
#pragma omp parallel num_threads(threads)
    {
      auto &sum = partial[omp_get_thread_num()];
#pragma omp for schedule(static)
      for (u64 row = 0; row < matrix_rows; ++row) {
        E multiples[256];
        multiples[128] = E::zero();
        for (int value = 1; value <= 127; ++value) {
          multiples[128 + value] = multiples[127 + value] + weights[row];
          multiples[128 - value] = -multiples[128 + value];
        }
        multiples[0] = multiples[1] - weights[row];
        const auto *bytes = static_cast<const int8_t *>(mapping) + row * pcs.table.k;
        for (u64 column = 0; column < pcs.table.k; ++column)
          if (bytes[column])
            sum[column] += multiples[int(bytes[column]) + 128];
      }
    }
#pragma omp parallel for num_threads(threads) schedule(static)
    for (u64 column = 0; column < pcs.table.k; ++column)
      for (unsigned worker = 0; worker < threads; ++worker)
        folded[column] += partial[worker][column];
    partial.clear();
    partial.shrink_to_fit();
    query.value = mle_eval(folded.data(), folded.size(), query.column_point.data(), shape.k_col());
    auto proof = prove(pcs, keeper.holder(), query, std::move(folded));
    Writer encoded;
    for (const auto *bytes : {&proof.first, &proof.path, &proof.shared, &proof.second}) {
      encoded.put_u64(bytes->size());
      encoded.put_bytes(bytes->data(), bytes->size());
    }
    const double opening = seconds(start);
    start = Clock::now();
    const bool accepted = verify(pcs, key, query, proof);
    const double verification = seconds(start);
    Writer statement;
    statement.put(key.root);
    for (const auto &value : key.rec.y)
      statement.put(value);
    for (const auto *point : {&query.row_point, &query.column_point})
      for (const auto &value : *point)
        statement.put(value);
    statement.put(query.value);
    save(prefix + ".statement", statement.bytes());
    save(prefix + ".proof", encoded.bytes());
    struct rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    std::cout << "commit_seconds=" << commit << " open_seconds=" << opening
              << " prover_seconds=" << commit + opening << " proof_bytes=" << encoded.bytes().size()
              << " verify_seconds=" << verification << " peak_rss_kib=" << usage.ru_maxrss
              << " verified=" << accepted << std::endl;
    munmap(mapping, stat.st_size);
    close(fd);
    return accepted ? 0 : 2;
  } catch (const std::exception &error) {
    std::cerr << error.what() << std::endl;
    return 1;
  }
}
