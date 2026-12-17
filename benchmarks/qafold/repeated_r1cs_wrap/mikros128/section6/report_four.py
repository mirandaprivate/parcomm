#!/usr/bin/env python3
"""Check unpacked Section 6 receipts against joint v16 and report all four cases."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent / "joint/server-20261217/wrap_timings.csv"
CAPACITIES = HERE.parents[1] / "model-capacities.json"
CASES = {"8b8": "8B 8-bit", "8b16": "8B 16-bit", "70b8": "70B 8-bit", "70b16": "70B 16-bit"}
METRICS = ("native_s", "wrap_s", "total_prover_s", "proof_KiB", "verifier_s",
           "peak_RSS_GiB", "prover_setup_s", "verifier_setup_s")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def timings(record, label):
    for name, value in record.items():
        if name.endswith("_seconds"):
            check(type(value) in (int, float) and math.isfinite(value) and value >= 0,
                  f"{label} invalid {name}")


def total(record, name, *parts):
    value = record[name]
    check(value > 0 and math.isclose(value, sum(parts), abs_tol=1e-6), f"invalid {name}")
    return value


def baseline():
    with BASELINE.open(encoding="utf8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    check(len(rows) == len(CASES) and {r["case"] for r in rows} == set(CASES), "v16 cases")
    for r in rows:
        for name in METRICS:
            r[name] = float(r[name])
            check(math.isfinite(r[name]) and r[name] > 0, f"invalid v16 {name}")
        check(r["verified"] == "True" and r["switches"] == "2"
              and r["outer_merkle_hash"] == r["outer_fiat_shamir"] == "blake3-256",
              f"v16 {r['case']} receipt")
        total(r, "total_prover_s", r["native_s"], r["wrap_s"])
        total(r, "wrap_s", float(r["witness_s"]), float(r["zk_prove_s"]))
        total(r, "prover_setup_s", float(r["native_setup_s"]), float(r["wrap_setup_s"]))
    return {r["case"]: r for r in rows}


def audit(folder, old, expected, capacity):
    key = folder.name
    stream = read(folder / "input.json")
    timings(stream, "stream")
    width = 2 if key.endswith("16") else 1
    field = "koalabear-ext4" if width == 2 else "f65521-ext8"
    check(stream["sha256"] == expected["sha256"] == old["input_sha256"]
          and expected["element_bytes"] == width
          and stream["bytes"] == width * expected["active_entries"]
          and stream["exit"] == 0, "input stream")
    for name in ("active_entries", "logical_entries", "packed_log"):
        check(expected[name] == int(old[name]), f"input {name}")

    records, peaks = {}, {}
    for phase, threads in (("native", 64), ("native-check", 64), ("wrap", 64), ("verify", 1)):
        record = read(folder / f"{phase}.json")
        timings(record, phase)
        status, kib = map(int, (folder / f"{phase}.rss").read_text().split())
        check(status == 0 and kib > 0 and record["threads"] == threads, f"{phase} resources")
        records[phase], peaks[phase] = record, kib / 2**20
    n, private, w, v = (records[k] for k in ("native", "native-check", "wrap", "verify"))
    timings(n["profile"], "native profile")
    timings(private["profile"], "native check profile")
    check(private["verified"] is True and private["profile"]["authenticated_roots"] == 5
          and private["profile"]["native_openings"] == n["profile"]["native_openings"] == 2,
          "private opening check")
    check(n["native_tree_cache_limit_bytes"] == 1 << 30
          and 0 < n["native_tree_cached_bytes"] == int(old["native_tree_cached_bytes"]) <= 1 << 30,
          "native tree cache")

    public = folder / "public"
    statement = read(public / "public.json")
    config = dict(chunk_log=30, packed_log=expected["packed_log"], interleave_log=7,
                  merged_switches=2, query_rf_bits=100, terminal_log=int(old["terminal_log"]))
    aux_log = 8 if key == "70b8" else 7
    check(statement["version"] == 2 and statement["field"] == old["field"] == field
          and statement["capacity"] == capacity and capacity["max_entries"] == int(old["max_entries"])
          and statement["config"] == config and statement["aux_interleave_log"] == aux_log,
          "public statement or configuration")
    for name in ("parameter_digest", "aux_parameters", "value_root", "shape_root", "points", "values"):
        data = statement[name]
        check(len(data) == 32 and all(type(x) is int and 0 <= x < 256 for x in data), name)
    proof = (public / "proof.bin").read_bytes()
    digest = hashlib.sha256(proof).hexdigest()
    check(len(proof) > 48 and proof[:8] == b"PCS6J002"
          and int.from_bytes(proof[40:48], "little") == len(proof) - 48, "outer frame")
    for r in (n, w, v):
        check(r["aux_pcs"] == "direct-rs-ligero" and r["aux_code_switches"] == 0
              and r["aux_interleave_log"] == aux_log, "auxiliary PCS")
    for r in (w, v):
        check(r["verified"] is True and r["zk"] is True and r["backend"] == "parcomm-section6-joint-v2"
              and r["field"] == field and r["large_code_switches"] == 2
              and r["outer_merkle_hash"] == r["outer_fiat_shamir"] == "blake3-256"
              and r["outer_pcs"] == "masked-additive-fri-ghash128"
              and r["fri_log_inverse_rate"] == 1 and r["fri_queries"] == 232
              and r["proof_sha256"] == digest and r["proof_bytes"] == len(proof), "outer receipt")
    check(0 < n["small_proof_bytes"] < n["opening_bytes"] and n["large_proof_bytes"] > 0
          and n["small_proof_bytes"] + n["large_proof_bytes"] <= n["opening_bytes"], "native sizes")

    native = total(n, "total_prover_seconds", n["commit_seconds"], n["certificate_issue_seconds"],
                   n["opening_with_serialization_seconds"])
    wrap = total(w, "wrapper_prover_seconds", w["witness_seconds"], w["zk_prover_seconds"])
    verify = total(v, "independent_verifier_seconds", v["input_seconds"], v["zk_verifier_seconds"])
    ws = w["circuit_setup_seconds"] + w["zk_setup_seconds"]
    vs = v["circuit_setup_seconds"] + v["zk_setup_seconds"]
    total(v, "verifier_including_compilation_seconds", verify, vs)
    check(0 <= n["aux_setup_seconds"] <= n["setup_seconds"] and min(ws, vs) > 0, "setup")
    row = dict(case=key, verified=True, field=field, packed_log=config["packed_log"],
               terminal_log=config["terminal_log"], aux_interleave_log=aux_log,
               input_sha256=stream["sha256"], input_bytes=stream["bytes"], proof_sha256=digest,
               proof_bytes=len(proof), proof_KiB=len(proof) / 1024, inner_KiB=n["opening_bytes"] / 1024,
               auxiliary_bytes=n["small_proof_bytes"], native_tree_cached_bytes=n["native_tree_cached_bytes"],
               commit_s=n["commit_seconds"], certificate_issue_s=n["certificate_issue_seconds"],
               open_s=n["opening_with_serialization_seconds"], native_s=native,
               witness_s=w["witness_seconds"], zk_prove_s=w["zk_prover_seconds"],
               wrap_s=wrap, total_prover_s=native + wrap, verifier_s=verify,
               prover_setup_s=n["setup_seconds"] + ws, verifier_setup_s=vs,
               native_setup_s=n["setup_seconds"], aux_setup_s=n["aux_setup_seconds"],
               circuit_setup_s=w["circuit_setup_seconds"], zk_setup_s=w["zk_setup_seconds"],
               stream_s=stream["stream_seconds"], input_s=n["input_seconds"], claim_s=n["claim_generation_seconds"],
               wrapper_input_s=w["input_seconds"], internal_verify_s=w["in_process_verifier_seconds"],
               verifier_input_s=v["input_seconds"], zk_verify_s=v["zk_verifier_seconds"],
               peak_RSS_GiB=max(peaks["native"], peaks["wrap"]), native_RSS_GiB=peaks["native"],
               wrap_RSS_GiB=peaks["wrap"], verifier_RSS_GiB=peaks["verify"])
    for metric in METRICS:
        row["v16_" + metric] = old[metric]
        row[metric + "_change_pct"] = (row[metric] / old[metric] - 1) * 100
    return row


def markdown(rows):
    lines = [
        "# ParComm V16 与第 6 节直接 Ligero 方案的 Llama 3.1 实测",
        "",
        "V16 采用 2026-12-17 的联合优化结果。两组实验各测一次，证明使用 64 个线程，独立验证使用 1 个线程。"
        "四组输入流的 SHA-256 与 V16 一致，均通过独立验证。求值点和机器负载可能不同。",
        "",
        "下表按 V16 → 第 6 节列出各项数据。变化率为（第 6 节 / V16 − 1）× 100%，负值表示减少。",
        "",
        "| 配置 | 内层 (s) | Wrap (s) | 总 Prover (s) | Prover 变化 | 外层证明 (KiB) | 独立验证 (s) | 峰值 RSS (GiB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        cells = [f"{row['v16_' + name]:.2f} → {row[name]:.2f}" for name in METRICS[:6]]
        cells.insert(3, f"{row['total_prover_s_change_pct']:+.2f}%")
        lines.append("| " + " | ".join([CASES[row["case"]]] + cells) + " |")
    lines.extend([
        "",
        "总 Prover 为内层与 Wrap 之和。第 6 节的内层包含承诺、一次形状证书签发、打开与序列化。"
        "Wrap 包含 witness 生成与外层证明。独立验证包括读取和解码。"
        "两项耗时均排除输入流转换与加载、求值生成、进程内自检和额外的私有数据检查。"
        "峰值 RSS 取内层与 Wrap 两个证明进程的较大值。",
        "",
        "## 第 6 节各阶段耗时及两版 setup",
        "",
        "各列单位为秒。最后两列按 V16 → 第 6 节列出。两端 setup 单列，辅助 PCS 初始化已计入内层 setup。",
        "",
        "| 配置 | Commit | 证书签发 | Open | Witness | ZK prove | Prover setup | Verifier setup |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in rows:
        cells = [f"{row[k]:.3f}" for k in ("commit_s", "certificate_issue_s", "open_s", "witness_s", "zk_prove_s")]
        cells.extend(f"{row['v16_' + k]:.2f} → {row[k]:.2f}" for k in METRICS[6:])
        lines.append("| " + " | ".join([CASES[row["case"]]] + cells) + " |")
    lines.extend([
        "",
        "实验覆盖模型参数承诺与多点打开，不含推理。第 6 节对大向量使用 QAFold，对辅助表使用直接 RS-Ligero。"
        "内层打开包含私有数据，表中证明大小仅计带掩码的外层证明。该方案依赖注册时对私有形状的检查和外部认证的公开声明。"
        "本次验证未提供可公开验证的形状合法性证明。",
        "",
        "[详细计时与输入、证明哈希](timings.csv)",
        "",
    ])
    return "\n".join(lines)


def report(path):
    evidence = path / "evidence" if (path / "evidence").is_dir() else path
    check("ALL_REQUESTED_CASES_VERIFIED" in (evidence / "flags.log").read_text().splitlines(),
          "missing success marker")
    old, expected, capacities = baseline(), read(evidence / "expected-inputs.json"), read(CAPACITIES)
    rows = []
    for key in CASES:
        try:
            rows.append(audit(evidence / key, old[key], expected[key + "-recompute"], capacities[key]))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{key}: {error}") from error
    data = io.StringIO()
    writer = csv.DictWriter(data, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    outputs = {evidence.parent / "timings.csv": data.getvalue().encode(),
               evidence.parent / "comparison.md": markdown(rows).encode()}
    for target, content in outputs.items():
        check(not target.is_symlink() and (not target.exists() or target.read_bytes() == content),
              f"refusing to overwrite {target}")
    for target, content in outputs.items():
        if not target.exists():
            with target.open("xb") as handle:
                handle.write(content)
        print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="unpacked evidence directory or its parent")
    report(parser.parse_args().path.resolve(strict=True))
