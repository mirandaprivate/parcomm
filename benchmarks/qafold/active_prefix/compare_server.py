"""Verify the archived active-prefix run, then compare with the Dec 16 IntMul baseline."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent
WRAP = ROOT.parent / "repeated_r1cs_wrap"
BASE = WRAP / "build/intmul-four-20261216"
RUN = ROOT / "server-20261216"
SOURCE = "d256c243fab6b87d7593341eecd0740048f15e9ad811f711d788d705861c367c"
spec = importlib.util.spec_from_file_location("v10", WRAP / "mikros128/shift/server/report.py")
v10 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v10)
check, sha, hashes, read = v10.check, v10.sha, v10.hashes, v10.read


def provenance(ev):
    check(sha(RUN / "active-prefix.tar.gz") == SOURCE, "wrong source package")
    with tarfile.open(RUN / "active-prefix.tar.gz", "r:gz") as tf:
        src = {p.name: hashlib.sha256(tf.extractfile(p).read()).hexdigest()
               for p in tf if p.isfile()}
    check(src.pop("manifest.sha256") == sha(ev / "manifest.sha256")
          and src == hashes(ev / "manifest.sha256"), "source hashes")
    for name in ("fixed.sha256", "native-src.sha256"):
        check(sha(ev / name) == src[name], name)
    for name, value in hashes(ev / "fixed.sha256").items():
        check(sha(BASE / "evidence" / name) == value, "baseline " + name)
    for name in ("converters.sha256", "public.sha256", "plans.json", "expected-inputs.json",
                 "options.txt"):
        check(sha(BASE / "evidence" / name) == sha(ev / name), name)
    before = hashes(BASE / "evidence/binaries.sha256")
    after = hashes(ev / "binaries.sha256")
    check(before == hashes(ev / "previous-binaries.sha256") and before.keys() == after.keys(),
          "binary set")
    for path, value in after.items():
        check((value != before[path]) == path.startswith("native/"), "binary change " + path)
    for path, value in hashes(ev / "runner.sha256").items():
        if path in src:
            check(value == src[path], path)
    tests = (ev / "tests.log").read_text(encoding="utf8")
    check(tests.count("test result: ok.") == 4 and tests.count(" 0 failed;") == 4
          and tests.count("framed_128_rows_match_blake3_for_all_zero_suffixes_and_gaps ... ok") == 2,
          "native tests")
    smoke = (ev / "smoke.log").read_text(encoding="utf8")
    for field in ("f65521-ext8", "koalabear-ext4"):
        check(smoke.count(field + " " + v10.BACKEND + " verified ") == 1, field)
    check((RUN / "exit.status").read_text().strip() == "0", "server exit")
    end = (RUN / "run.log").read_text().strip()
    check(end == (ev / "runner.log").read_text().strip() + "\nALL_REQUESTED_CASES_VERIFIED",
          "completion")
    check({p.parent.name for p in ev.glob("*/result.json")} == set(v10.CASES), "cases")
    timeline = (ev / "timeline").read_text()
    for k in v10.CASES:
        check(timeline.count(f" start {k}\n") == timeline.count(f" finish {k} code=0\n") == 1,
              "run count " + k)
        cap = (ev / f"capacity-{k}.log").read_text(encoding="utf8")
        check("CAPACITY_OK" in cap and "Exit status: 0" in cap, "layout " + k)


def paired(ev, k):
    prev = BASE / "evidence"
    old = v10.audit(prev, k)
    new = v10.audit(ev, k)
    for name in ("input_sha256", "field", "terminal_log", "switches", "inner_KiB", "proof_KiB"):
        check(old[name] == new[name], k + " " + name)
    a, b = [read(x / k / "commands.json") for x in (prev, ev)]
    check(a["converter"] == b["converter"], "converter " + k)
    cmd = b["driver"]
    check(cmd[cmd.index("--native-tree-cache-mib")+1] == "1024", k + " cap argument")
    native = read(ev / k / "result.json")["native"]
    check(native["native_tree_cache_limit_bytes"] == 2**30
          and native["native_tree_cached_bytes"] == 2**30 - 32, k + " cache receipt")
    workloads = [{m: value for m, value in read(x / k / "wrapper.json").items()
                  if not m.endswith("_seconds")} for x in (prev, ev)]
    check(workloads[0] == workloads[1], "wrapper workload " + k)
    new["native_tree_cached_bytes"] = native["native_tree_cached_bytes"]
    diff = {"case": k}
    for name in ("total_prover_s", "native_s", "commit_s", "open_s", "wrap_s", "witness_s",
                 "zk_prove_s", "proof_KiB", "verifier_s", "peak_RSS_GiB", "native_RSS_GiB",
                 "wrap_RSS_GiB", "prover_setup_s", "verifier_setup_s", "wrapper_load1"):
        diff["before_"+name] = old[name]
        diff["after_"+name] = new[name]
        diff["saved_"+name] = old[name] - new[name]
    diff["prover_speedup"] = old["total_prover_s"] / new["total_prover_s"]
    diff["prover_reduction_pct"] = diff["saved_total_prover_s"] / old["total_prover_s"] * 100
    diff["native_reduction_pct"] = diff["saved_native_s"] / old["native_s"] * 100
    return new, diff


def report(rows, pairs):
    lines = [
        "# ParComm(QAFold) v10 优化前后对比",
        "",
        "两轮均在 swiftlab 的双路 Xeon Gold 6342 上按每组一次、64 个 CPU 证明线程和 1 个独立验证线程执行。",
        "本轮优化内层并保留最多 1 GiB 原生 Merkle 摘要。两轮使用相同的 v10 外层二进制、256 MiB 外层缓存、两次切换和同一组输入哈希。",
        "每组均通过独立验证。下表的耗时变化包含单次测量和系统负载波动。",
        "",
        "| 配置 | 内层 (s) | Wrap (s) | 总 Prover (s) | 节省 (s) | 加速比 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    labels = ("8B 8-bit", "8B 16-bit", "70B 8-bit", "70B 16-bit")
    for name, d in zip(labels, pairs):
        phases = " | ".join(f"{d['before_'+key]:.2f} → {d['after_'+key]:.2f}"
                            for key in ("native_s", "wrap_s", "total_prover_s"))
        lines.append(f"| {name} | {phases} | {d['saved_total_prover_s']:.2f} | {d['prover_speedup']:.3f}× |")
    lines += [
        "",
        "| 配置 | 最终证明 (KiB) | 独立验证 (s) | Peak RSS (GiB) | 证明端 Setup (s) | 验证端 Setup (s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, d in zip(labels, pairs):
        phases = " | ".join(f"{d['before_'+key]:.3f} → {d['after_'+key]:.3f}"
                            for key in ("verifier_s", "peak_RSS_GiB", "prover_setup_s", "verifier_setup_s"))
        lines.append(f"| {name} | {d['after_proof_KiB']:.2f} | {phases} |")
    lines += ["", "总 Prover 包括内层承诺、ZK 承诺与绑定、打开与序列化，以及外层 witness 和 ZK 证明。",
              "Setup、输入加载、求值生成及内部自检单列。独立验证包含证明读取。Peak RSS 取内层和外层两个进程的峰值较大者。",
              "实测范围为参数承诺与多点打开，未测模型推理。详细记录见 [新测量](wrap_timings.csv) 和 [对照数据](before_vs_after.csv)。"]
    (RUN / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        digest = v10.unpack(RUN, Path(tmp))
        evidence = Path(tmp) / "evidence"
        provenance(evidence)
        rows, pairs = zip(*(paired(evidence, key) for key in v10.CASES))
        if not (RUN / "evidence").exists():
            evidence.rename(RUN / "evidence")
        else:
            check({p.relative_to(evidence): sha(p) for p in evidence.rglob("*") if p.is_file()} ==
                  {p.relative_to(RUN / "evidence"): sha(p) for p in (RUN / "evidence").rglob("*")
                   if p.is_file()}, "existing export differs")
    for name, records in (("wrap_timings.csv", rows), ("before_vs_after.csv", pairs)):
        with (RUN / name).open("w", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
    summary = dict(source_sha256=SOURCE, results_sha256=digest, baseline=BASE.name,
                   all_verified=True, trials=1, rows=rows)
    (RUN / "result_v10_wrap_4scenarios.log").write_text(json.dumps(summary, indent=2, allow_nan=False)
                                                       + "\n", encoding="utf8")
    report(rows, pairs)
