// zkGPT Hyrax PCS extraction. See README.md for upstream and adapter boundaries.
#include "hyrax.hpp"
#include <openssl/sha.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
using Bytes = std::vector<unsigned char>;
using Clock = std::chrono::steady_clock;
static size_t threads = 48;
static double elapsed(Clock::time_point t) {
  return std::chrono::duration<double>(Clock::now() - t).count();
}
static void require(bool b, const char *s) {
  if (!b)
    throw std::runtime_error(s);
}
template <class F> void parallel(size_t n, F f) {
  size_t count = std::min(n, threads);
  std::vector<std::thread> workers;
  std::exception_ptr error;
  std::mutex lock;
  for (size_t id = 0; id < count; id++)
    workers.emplace_back([&, id] {
      try {
        f(id, n * id / count, n * (id + 1) / count);
      } catch (...) {
        std::lock_guard<std::mutex> l(lock);
        if (!error)
          error = std::current_exception();
      }
    });
  for (auto &w : workers)
    w.join();
  if (error)
    std::rethrow_exception(error);
}
static void append(Bytes &b, const Bytes &x) { b.insert(b.end(), x.begin(), x.end()); }
static void put_u64(Bytes &b, uint64_t x) {
  for (int i = 0; i < 8; i++)
    b.push_back(x >> (8 * i));
}
static Bytes read_file(const std::string &p) {
  std::ifstream f(p, std::ios::binary);
  require(bool(f), "read file");
  return Bytes(std::istreambuf_iterator<char>(f), {});
}
static void write_file(const std::string &p, const Bytes &b) {
  std::ofstream f(p, std::ios::binary);
  f.write((char *)b.data(), b.size());
  require(bool(f), "write file");
}
template <class T> Bytes encode(const T &x) {
  Bytes b(256);
  size_t n = x.serialize(b.data(), b.size());
  require(n > 0, "serialize");
  b.resize(n);
  return b;
}
template <class T> void put(Bytes &b, const T &x) {
  auto a = encode(x);
  put_u64(b, a.size());
  append(b, a);
}
struct Reader {
  const Bytes &b;
  size_t at = 0;
  uint64_t number() {
    require(at + 8 <= b.size(), "truncated number");
    uint64_t n = 0;
    for (int i = 0; i < 8; i++)
      n |= uint64_t(b[at++]) << (i * 8);
    return n;
  }
  template <class T> T item() {
    auto n = number();
    require(n > 0 && n <= 256 && at + n <= b.size(), "invalid element length");
    T x;
    require(x.deserialize(b.data() + at, n) == n, "invalid encoding");
    at += n;
    return x;
  }
  void end() { require(at == b.size(), "trailing bytes"); }
};
struct Transcript {
  SHA256_CTX state;
  explicit Transcript(const std::string &domain) {
    SHA256_Init(&state);
    SHA256_Update(&state, domain.data(), domain.size());
  }
  void add(const Bytes &x) {
    Bytes length;
    put_u64(length, x.size());
    SHA256_Update(&state, length.data(), length.size());
    SHA256_Update(&state, x.data(), x.size());
  }
  template <class T> void add_element(const T &x) { add(encode(x)); }
  Fr challenge() {
    unsigned char h[32];
    SHA256_CTX copy = state;
    SHA256_Final(h, &copy);
    Fr c;
    c.setHashOf(h, 32);
    add_element(c);
    require(!c.isZero(), "zero challenge");
    return c;
  }
};
struct Bucket {
  size_t offset, ro, co, rows, cols, stride;
};
struct Matrix {
  size_t rows, cols, n;
  std::vector<Bucket> buckets;
};
struct Plan {
  Bytes bytes;
  size_t width, entries;
  std::vector<Matrix> matrices;
  std::map<size_t, std::vector<size_t>> groups;
  explicit Plan(const std::string &p) : bytes(read_file(p)) {
    std::string s(bytes.begin(), bytes.end());
    std::istringstream f(s);
    std::string magic;
    size_t count;
    f >> magic >> width >> entries >> count;
    require(magic == "ZKGPT_HYRAX_PLAN_V1" && (width == 1 || width == 2) && count < 10000,
            "bad plan");
    for (size_t id = 0; id < count; id++) {
      Matrix m;
      size_t nb;
      f >> m.rows >> m.cols >> m.n >> nb;
      require(m.n >= 2 && m.n <= 30 && m.n % 2 == 0 && m.rows * m.cols <= (1ull << m.n) &&
                  nb < 100000,
              "bad matrix");
      size_t covered = 0;
      for (size_t j = 0; j < nb; j++) {
        Bucket b;
        f >> b.offset >> b.ro >> b.co >> b.rows >> b.cols >> b.stride;
        require(b.ro + b.rows <= m.rows && b.co + b.cols <= m.cols && b.stride >= b.cols &&
                    b.offset + b.rows * b.stride <= entries,
                "bad bucket");
        m.buckets.push_back(b);
        covered += b.rows * b.cols;
      }
      require(bool(f) && covered == m.rows * m.cols, "incomplete matrix");
      matrices.push_back(m);
      groups[m.n].push_back(id);
    }
  }
};
struct Source {
  const unsigned char *data;
  size_t len;
  Source(const std::string &path, const Plan &p) {
    int fd = ::open(path.c_str(), O_RDONLY);
    require(fd >= 0, "open input");
    struct stat s;
    require(fstat(fd, &s) == 0, "stat input");
    len = s.st_size;
    require(len == p.entries * p.width, "input length");
    data = (unsigned char *)mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    require(data != MAP_FAILED, "mmap");
  }
  ~Source() { munmap((void *)data, len); }
  std::vector<int16_t> matrix(const Plan &p, size_t id) {
    const auto &m = p.matrices[id];
    std::vector<int16_t> x(1ull << m.n, 0);
    for (auto b : m.buckets)
      parallel(b.rows, [&](size_t, size_t lo, size_t hi) {
        for (size_t r = lo; r < hi; r++)
          for (size_t c = 0; c < b.cols; c++) {
            size_t k = (b.offset + r * b.stride + c) * p.width;
            int v = p.width == 1 ? int(int8_t(data[k]))
                                 : int(int16_t(uint16_t(data[k]) | (uint16_t(data[k + 1]) << 8)));
            x[(b.ro + r) * m.cols + b.co + c] = v;
          }
      });
    return x;
  }
};
struct Keys {
  std::vector<G1> g;
  G1 h;
  explicit Keys(size_t maxcols) {
    g.resize(maxcols);
    parallel(maxcols, [&](size_t, size_t lo, size_t hi) {
      for (size_t i = lo; i < hi; i++) {
        std::string s = "zkgpt-hyrax-extraction-v1/g/" + std::to_string(i);
        hashAndMapToG1(g[i], s.data(), s.size());
        require(!g[i].isZero(), "zero generator");
      }
    });
    std::string s = "zkgpt-hyrax-extraction-v1/evaluation";
    hashAndMapToG1(h, s.data(), s.size());
    require(!h.isZero(), "zero evaluation generator");
  }
};
static G1 msm(const std::vector<G1> &g, const std::vector<Fr> &x) {
  require(g.size() == x.size(), "msm length");
  std::vector<G1> parts(std::min(threads, g.size()));
  parallel(g.size(), [&](size_t id, size_t lo, size_t hi) {
    std::vector<G1> local(g.begin() + lo, g.begin() + hi);
    G1::mulVec(parts[id], local.data(), x.data() + lo, hi - lo);
  });
  G1 out;
  out.clear();
  for (auto &q : parts)
    out += q;
  return out;
}
// Calls the unchanged zkGPT 16-bit-window / 5-block signed integer kernel.
// The upstream driver is replaced solely to join workers and avoid its leaked row allocation.
static std::vector<G1> commit(const std::vector<int16_t> &values, size_t n, const Keys &keys) {
  size_t cols = 1ull << (n - n / 2), rows = 1ull << (n / 2);
  std::vector<G1> out(rows);
  parallel(rows, [&](size_t, size_t lo, size_t hi) {
    std::unique_ptr<G1[]> w(new G1[65536 * 5]);
    for (size_t i = 0; i < 65536 * 5; i++)
      w[i].clear();
    std::vector<ll> row(cols);
    for (size_t r = lo; r < hi; r++) {
      for (size_t c = 0; c < cols; c++)
        row[c] = values[r * cols + c];
      out[r] = perdersen_commit(const_cast<G1 *>(keys.g.data()), row.data(), cols, w.get());
    }
  });
  return out;
}
static std::vector<Fr> eq(const std::vector<Fr> &point) {
  std::vector<Fr> w(1, Fr(1));
  for (auto r : point) {
    size_t old = w.size();
    w.resize(old * 2);
    for (size_t i = 0; i < old; i++) {
      Fr v = w[i];
      w[i] = v * (Fr(1) - r);
      w[i + old] = v * r;
    }
  }
  return w;
}
static Fr dot(const std::vector<Fr> &x, const std::vector<Fr> &a) {
  require(x.size() == a.size(), "dot length");
  std::vector<Fr> parts(std::min(threads, x.size()), Fr(0));
  parallel(x.size(), [&](size_t id, size_t lo, size_t hi) {
    for (size_t i = lo; i < hi; i++)
      parts[id] += x[i] * a[i];
  });
  Fr out = 0;
  for (auto v : parts)
    out += v;
  return out;
}
struct Opening {
  Fr value, final_x;
  std::vector<std::pair<G1, G1>> rounds;
  Bytes encode_proof() const {
    Bytes b;
    put_u64(b, 1);
    put(b, value);
    put_u64(b, rounds.size());
    for (auto q : rounds) {
      put(b, q.first);
      put(b, q.second);
    }
    put(b, final_x);
    return b;
  }
  static Opening decode(const Bytes &b) {
    Reader r{b};
    require(r.number() == 1, "proof version");
    Opening o;
    o.value = r.item<Fr>();
    size_t n = r.number();
    require(n <= 30, "round bound");
    for (size_t i = 0; i < n; i++) {
      G1 l = r.item<G1>();
      G1 rr = r.item<G1>();
      o.rounds.emplace_back(l, rr);
    }
    o.final_x = r.item<Fr>();
    r.end();
    return o;
  }
};
static Transcript proof_transcript(const Bytes &meta, const Bytes &commitments, size_t n,
                                   const Fr &value) {
  Transcript t("zkgpt-hyrax-ipa-v1");
  t.add(meta);
  t.add(commitments);
  Bytes b;
  put_u64(b, n);
  t.add(b);
  t.add_element(value);
  return t;
}
// zkGPT bullet_reduce equations, with serialized messages and Fiat-Shamir challenges.
static Opening prove(std::vector<Fr> x, std::vector<Fr> a, std::vector<G1> g, const G1 &h,
                     Transcript t, Fr value) {
  Opening out;
  out.value = value;
  while (x.size() > 1) {
    size_t half = x.size() / 2;
    std::vector<Fr> xl(x.begin(), x.begin() + half), xr(x.begin() + half, x.end()),
        al(a.begin(), a.begin() + half), ar(a.begin() + half, a.end());
    std::vector<G1> gl(g.begin(), g.begin() + half), gr(g.begin() + half, g.end());
    G1 left = msm(gr, xl) + h * dot(xl, ar), right = msm(gl, xr) + h * dot(xr, al);
    out.rounds.emplace_back(left, right);
    t.add_element(left);
    t.add_element(right);
    Fr c = t.challenge(), inv;
    Fr::inv(inv, c);
    parallel(half, [&](size_t, size_t lo, size_t hi) {
      for (size_t i = lo; i < hi; i++) {
        x[i] = c * xl[i] + inv * xr[i];
        a[i] = inv * al[i] + c * ar[i];
        g[i] = gl[i] * inv + gr[i] * c;
      }
    });
    x.resize(half);
    a.resize(half);
    g.resize(half);
  }
  out.final_x = x[0];
  return out;
}
static bool check(const Opening &o, std::vector<Fr> a, std::vector<G1> g, const G1 &h, G1 tprime,
                  Transcript t) {
  if ((1ull << o.rounds.size()) != g.size())
    return false;
  G1 gamma = tprime + h * o.value;
  for (auto lr : o.rounds) {
    t.add_element(lr.first);
    t.add_element(lr.second);
    Fr c = t.challenge(), inv;
    Fr::inv(inv, c);
    gamma += lr.first * (c * c) + lr.second * (inv * inv);
    size_t half = g.size() / 2;
    parallel(half, [&](size_t, size_t lo, size_t hi) {
      for (size_t i = lo; i < hi; i++) {
        g[i] = g[i] * inv + g[i + half] * c;
        a[i] = a[i] * inv + a[i + half] * c;
      }
    });
    g.resize(half);
    a.resize(half);
  }
  return gamma == g[0] * o.final_x + h * (o.final_x * a[0]);
}
struct Challenges {
  std::vector<Fr> alpha;
  std::map<size_t, std::vector<Fr>> points;
  Challenges(const Plan &p, const Bytes &commitments) {
    Transcript t("zkgpt-hyrax-batch-v1");
    t.add(p.bytes);
    t.add(commitments);
    for (size_t i = 0; i < p.matrices.size(); i++)
      alpha.push_back(t.challenge());
    for (auto group : p.groups) {
      auto &v = points[group.first];
      for (size_t i = 0; i < group.first; i++)
        v.push_back(t.challenge());
    }
  }
};
static Bytes encode_commitments(const std::vector<std::vector<G1>> &cs) {
  Bytes b;
  put_u64(b, 1);
  put_u64(b, cs.size());
  for (auto &c : cs) {
    put_u64(b, c.size());
    for (auto &v : c)
      put(b, v);
  }
  return b;
}
static std::vector<std::vector<G1>> decode_commitments(const Plan &p, const Bytes &b) {
  Reader r{b};
  require(r.number() == 1 && r.number() == p.matrices.size(), "commitments header");
  std::vector<std::vector<G1>> cs;
  for (auto m : p.matrices) {
    size_t size = r.number();
    require(size == (1ull << (m.n / 2)), "commitments dimension");
    cs.emplace_back();
    for (size_t i = 0; i < size; i++)
      cs.back().push_back(r.item<G1>());
  }
  r.end();
  return cs;
}
static std::vector<G1> aggregate_commitments(const std::vector<std::vector<G1>> &cs,
                                             const std::vector<size_t> &ids,
                                             const std::vector<Fr> &alpha) {
  std::vector<G1> out(cs[ids[0]].size());
  parallel(out.size(), [&](size_t, size_t lo, size_t hi) {
    std::vector<G1> bases(ids.size());
    std::vector<Fr> exps;
    for (auto id : ids)
      exps.push_back(alpha[id]);
    for (size_t r = lo; r < hi; r++) {
      for (size_t i = 0; i < ids.size(); i++)
        bases[i] = cs[ids[i]][r];
      G1::mulVec(out[r], bases.data(), exps.data(), ids.size());
    }
  });
  return out;
}
static size_t maxcols(const Plan &p) {
  size_t n = 0;
  for (auto m : p.matrices)
    n = std::max(n, size_t(1) << (m.n - m.n / 2));
  return n;
}
static void verify(const std::string &dir) {
  Plan p(dir + "/layout.tbl");
  auto t = Clock::now();
  Keys keys(maxcols(p));
  double setup = elapsed(t);
  t = Clock::now();
  Bytes cb = read_file(dir + "/commitments.bin");
  auto cs = decode_commitments(p, cb);
  Challenges challenges(p, cb);
  double ag = 0;
  for (auto group : p.groups) {
    size_t n = group.first;
    auto at = Clock::now();
    auto ac = aggregate_commitments(cs, group.second, challenges.alpha);
    ag += elapsed(at);
    const auto &point = challenges.points[n];
    auto l = eq(std::vector<Fr>(point.begin(), point.begin() + n / 2)),
         r = eq(std::vector<Fr>(point.begin() + n / 2, point.end()));
    G1 tp = msm(ac, l);
    Opening o = Opening::decode(read_file(dir + "/group-" + std::to_string(n) + ".proof"));
    auto transcript = proof_transcript(p.bytes, cb, n, o.value);
    require(check(o, r, std::vector<G1>(keys.g.begin(), keys.g.begin() + r.size()), keys.h, tp,
                  transcript),
            "verification failed");
  }
  std::cout << std::setprecision(14) << "{\"verified\":true,\"setup_seconds\":" << setup
            << ",\"verify_decode_io_seconds\":" << elapsed(t)
            << ",\"commitment_aggregation_seconds\":" << ag << "}\n";
}
static void run(const std::string &input, const std::string &plan, const std::string &out) {
  Plan p(plan);
  write_file(out + "/layout.tbl", p.bytes);
  Source src(input, p);
  auto t = Clock::now();
  Keys keys(maxcols(p));
  double setup = elapsed(t), load = 0, ct = 0, ag = 0, op = 0;
  size_t proof_bytes = 0;
  std::vector<std::vector<G1>> cs(p.matrices.size());
  for (size_t id = 0; id < cs.size(); id++) {
    t = Clock::now();
    auto v = src.matrix(p, id);
    load += elapsed(t);
    t = Clock::now();
    cs[id] = commit(v, p.matrices[id].n, keys);
    ct += elapsed(t);
    std::cerr << "committed=" << id + 1 << "/" << cs.size() << " commit_seconds=" << ct
              << std::endl;
  }
  auto cb = encode_commitments(cs);
  write_file(out + "/commitments.bin", cb);
  t = Clock::now();
  Challenges ch(p, cb);
  ag += elapsed(t);
  for (auto group : p.groups) {
    size_t n = group.first, cols = 1ull << (n - n / 2), rows = 1ull << (n / 2);
    t = Clock::now();
    std::vector<Fr> sum(1ull << n, Fr(0));
    ag += elapsed(t);
    for (auto id : group.second) {
      t = Clock::now();
      auto v = src.matrix(p, id);
      load += elapsed(t);
      t = Clock::now();
      parallel(v.size(), [&](size_t, size_t lo, size_t hi) {
        for (size_t i = lo; i < hi; i++)
          sum[i] += ch.alpha[id] * Fr(int(v[i]));
      });
      ag += elapsed(t);
    }
    t = Clock::now();
    auto ac = aggregate_commitments(cs, group.second, ch.alpha);
    ag += elapsed(t);
    t = Clock::now();
    const auto &point = ch.points[n];
    auto l = eq(std::vector<Fr>(point.begin(), point.begin() + n / 2)),
         r = eq(std::vector<Fr>(point.begin() + n / 2, point.end()));
    std::vector<Fr> x(cols, Fr(0));
    parallel(cols, [&](size_t, size_t lo, size_t hi) {
      for (size_t c = lo; c < hi; c++)
        for (size_t rr = 0; rr < rows; rr++)
          if (!sum[rr * cols + c].isZero())
            x[c] += l[rr] * sum[rr * cols + c];
    });
    std::vector<Fr>().swap(sum);
    std::vector<G1> g(keys.g.begin(), keys.g.begin() + cols);
    G1 tp = msm(ac, l);
    Fr value = dot(x, r);
    require(msm(g, x) == tp, "aggregated commitment mismatch");
    auto transcript = proof_transcript(p.bytes, cb, n, value);
    Opening o = prove(std::move(x), r, g, keys.h, transcript, value);
    Bytes proof = o.encode_proof();
    op += elapsed(t);
    t = Clock::now();
    require(check(o, r, g, keys.h, tp, transcript), "in-process check");
    double vtime = elapsed(t);
    proof_bytes += proof.size();
    write_file(out + "/group-" + std::to_string(n) + ".proof", proof);
    std::cerr << "opened_group=" << n << " opening_seconds=" << ag + op
              << " in_process_check_seconds=" << vtime << std::endl;
  }
  struct rusage usage;
  getrusage(RUSAGE_SELF, &usage);
  std::ofstream f(out + "/summary.json");
  f << std::setprecision(14) << "{\"setup_seconds\":" << setup << ",\"input_seconds\":" << load
    << ",\"commit_seconds\":" << ct << ",\"aggregation_seconds_in_open\":" << ag
    << ",\"native_open_seconds\":" << op << ",\"open_seconds\":" << ag + op
    << ",\"prover_seconds\":" << ct + ag + op << ",\"proof_bytes\":" << proof_bytes
    << ",\"commitment_bytes\":" << cb.size() << ",\"peak_rss_kib\":" << usage.ru_maxrss
    << ",\"threads\":" << threads << ",\"matrix_count\":" << cs.size()
    << ",\"group_count\":" << p.groups.size()
    << ",\"verified_in_process\":true,\"zero_knowledge\":false}\n";
}
static void selftest() {
  Keys keys(32);
  for (int width : {1, 2}) {
    std::vector<int16_t> values(1024);
    for (size_t i = 0; i < values.size(); i++)
      values[i] = width == 1 ? int8_t(i * 79) : int16_t(i * 7919);
    values[0] = width == 1 ? -128 : -32768;
    auto cs = commit(values, 10, keys);
    for (size_t row = 0; row < 32; row++) {
      std::vector<Fr> x(32);
      for (size_t c = 0; c < 32; c++)
        x[c] = int(values[row * 32 + c]);
      require(cs[row] == msm(keys.g, x), "integer kernel mismatch");
    }
  }
  std::vector<Fr> x(32), a(32);
  for (size_t i = 0; i < 32; i++) {
    x[i] = int(i) - 16;
    a[i] = i * i + 3;
  }
  Fr value = dot(x, a);
  G1 tp = msm(keys.g, x);
  Transcript t("test");
  t.add_element(value);
  Opening o = prove(x, a, keys.g, keys.h, t, value);
  auto bytes = o.encode_proof();
  auto parsed = Opening::decode(bytes);
  require(check(parsed, a, keys.g, keys.h, tp, t), "proof roundtrip");
  auto bad = parsed;
  bad.final_x += 1;
  require(!check(bad, a, keys.g, keys.h, tp, t), "wrong witness accepted");
  bad = parsed;
  bad.rounds[0].first += keys.h;
  require(!check(bad, a, keys.g, keys.h, tp, t), "wrong message accepted");
  bad = parsed;
  bad.value += 1;
  require(!check(bad, a, keys.g, keys.h, tp, t), "wrong value accepted");
  require(!check(parsed, a, keys.g, keys.h, tp + keys.h, t), "wrong commitment accepted");
  a[0] += 1;
  require(!check(parsed, a, keys.g, keys.h, tp, t), "wrong point accepted");
  std::cout
      << "SELFTEST_OK integer_commit_matches_generic_MSM,proof_roundtrip,tampering_rejected\n";
}
int main(int argc, char **argv) {
  try {
    require(argc >= 2, "usage");
    initPairing(mcl::BN254);
    if (std::string(argv[1]) == "selftest") {
      threads = argc > 2 ? std::stoul(argv[2]) : 4;
      selftest();
    } else if (std::string(argv[1]) == "verify") {
      require(argc == 4, "verify DIR THREADS");
      threads = std::stoul(argv[3]);
      verify(argv[2]);
    } else {
      require(argc == 6, "prove INPUT PLAN OUT THREADS");
      threads = std::stoul(argv[5]);
      require(threads > 0 && threads <= 256, "threads");
      run(argv[2], argv[3], argv[4]);
    }
  } catch (const std::exception &e) {
    std::cerr << "ERROR: " << e.what() << std::endl;
    return 1;
  }
}
