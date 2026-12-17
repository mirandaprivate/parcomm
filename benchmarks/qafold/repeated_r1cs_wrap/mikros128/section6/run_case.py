"""One fresh Section 6 run. Reuse only the v16 input recipe and public bounds."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

# Native field, packing, terminal size, direct Ligero interleaving.
CASES = {"8b8": ("f65521", 4, 10, 7), "8b16": ("koalabear", 4, 11, 7),
         "70b8": ("f65521", 6, 13, 8), "70b16": ("koalabear", 6, 14, 7)}
CONVERTER = "f2d07b500be65483bb5158159c95565f5c49801f325a648a76d855c3233f3567"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_bytes())


def save(path, record):
    with path.open("x") as out:
        json.dump(record, out, indent=2)
        out.write("\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def event(*fields):
    print(time.strftime("%FT%TZ", time.gmtime()), *fields, "load", *os.getloadavg(), flush=True)


def stream(command, target, expected, out):
    start = time.monotonic()
    total = 0
    hashed = hashlib.sha256()
    with (out / "stream.err").open("xb") as err, subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=err) as source:
        with source.stdout, target:
            while True:
                part = source.stdout.read(4 << 20)
                if not part:
                    break
                target.write(part)
                hashed.update(part)
                total += len(part)
        status = source.wait()
    save(out / "input.json", dict(bytes=total, sha256=hashed.hexdigest(), exit=status,
                                  stream_seconds=time.monotonic() - start))
    check(status == 0 and total == expected["active_entries"] * expected["element_bytes"]
          and hashed.hexdigest() == expected["sha256"], "input stream mismatch")
    event(out.name, "input verified", total)


def measure(out, name, argv, threads, source=None, cwd=None):
    event(out.name, name, "start")
    command = list(map(str, argv))
    save(out / (name + ".cmd.json"), dict(argv=command, threads=threads, cwd=str(cwd or Path.cwd())))
    rss = out / (name + ".rss")
    with (out / (name + ".log")).open("xb") as stdout, (out / (name + ".err")).open("xb") as stderr:
        with subprocess.Popen(["/usr/bin/time", "-f", "%x %M", "-o", str(rss), *command],
                              env=dict(os.environ, RAYON_NUM_THREADS=str(threads)),
                              cwd=cwd, stdout=stdout, stderr=stderr,
                              stdin=subprocess.PIPE if source else subprocess.DEVNULL) as child:
            if source:
                stream(source[0], child.stdin, source[1], out)
            check(child.wait() == 0, name + " failed, see stderr")
    status, peak = map(int, rss.read_text().split())
    check(status == 0 and peak > 0, name + " resources")
    data = json.loads((out / (name + ".log")).read_bytes().splitlines()[-1])
    check(data.get("threads", threads) == threads, "wrong thread count")
    data["threads"] = threads
    if name in ("wrap", "verify"):
        proof = out / "public/proof.bin"
        check(data["proof_bytes"] == proof.stat().st_size and proof.read_bytes()[:8] == b"PCS6J002",
              "wrong proof length or version")
        data["proof_sha256"] = digest(proof)
    save(out / (name + ".json"), data)
    event(out.name, name, "done", peak, "KiB")
    return data


def run(args):
    key, root = args.case, Path.cwd()
    demo = key in ("f65521", "koalabear")
    field = key if demo else CASES[key][0]
    out = root / ("smoke" if demo else "evidence") / key
    private = root / "private" / key
    public = out / "public"
    out.mkdir()
    public.mkdir()
    native = root / "bin" / field
    outer = root / "bin" / "section6-zk"
    threads = 4 if demo else 64
    cmd = [native, "demo" if demo else "prove", "--native-tree-cache-mib", "1024", "--output", private]
    source = None
    if not demo:
        prev = args.baseline.resolve()
        prior = prev / "evidence" / key
        expected = read(root / "evidence/expected-inputs.json")[key + "-recompute"]
        config = read(prior / "public/zk-commitment.json")
        _, packing, terminal, aux = CASES[key]
        check(config["config"] == dict(chunk_log=30, interleave_log=7, packed_log=packing,
                                      query_rf_bits=100, terminal_log=terminal, merged_switches=2)
              and config["capacity"] == read(prior / "capacity.json"), "baseline config")
        save(out / "config.json", config["config"])
        save(out / "capacity.json", config["capacity"])
        description = prev / "private" / key / "description.json"
        desc = read(description)
        check(desc["layout"]["logical_entries"] == expected["logical_entries"]
              and desc["stream_bytes"] == expected["active_entries"] * expected["element_bytes"],
              "description mismatch")
        converter = read(prior / "commands.json")["converter"]
        check(converter[:2] == ["/usr/bin/python3", "-B"] and converter[3] == "stream"
              and digest(Path(converter[2])) == CONVERTER, "unexpected converter")
        save(out / "recipe.json", dict(converter=converter, converter_sha256=CONVERTER,
                                       description_sha256=digest(description)))
        source = (converter, expected)
        cmd += ["--input", "-", "--description", description, "--config", out / "config.json",
                "--hidden-capacity", out / "capacity.json", "--aux-interleave-log", str(aux)]
    data = measure(out, "native", cmd, threads, source)
    statement = read(private / "public.json")
    check(data["profile"]["native_openings"] == 2 and data["aux_code_switches"] == 0
          and data["aux_pcs"] == "direct-rs-ligero" and statement["version"] == 2
          and statement["config"]["merged_switches"] == 2, "native protocol")
    if not demo:
        check(statement["capacity"] == config["capacity"] and statement["config"] == config["config"]
              and statement["field"] == config["field"] and statement["aux_interleave_log"] == aux
              and data["native_tree_cached_bytes"] == (1 << 30) - 32, "config mismatch")
    check((private / "small.bin").read_bytes()[:8] == b"PCLIG001", "expected direct Ligero")
    for part in ("large", "small"):
        check(data[part + "_proof_bytes"] == (private / (part + ".bin")).stat().st_size, part)
    checked = measure(out, "native-check", [native, "verify", "--output", private], threads)
    check(checked["verified"] and checked["profile"]["authenticated_roots"] == 5
          and checked["profile"]["native_openings"] == 2, "private native check")
    shutil.copyfile(private / "public.json", public / "public.json")
    wrap = measure(out, "wrap", [outer, "prove", public / "public.json", private,
                                 public / "proof.bin"], threads)
    ver = measure(out, "verify", [outer, "verify", "public.json", "proof.bin"], 1, cwd=public)
    for record in (wrap, ver):
        check(record["verified"] and record["zk"] and record["backend"] == "parcomm-section6-joint-v2"
              and record["aux_code_switches"] == 0 and record["large_code_switches"] == 2
              and record["outer_merkle_hash"] == record["outer_fiat_shamir"] == "blake3-256"
              and record["proof_sha256"] == wrap["proof_sha256"], "wrapper verification")
    event(key, "VERIFIED", "native_s", data["total_prover_seconds"], "wrap_s",
          wrap["wrapper_prover_seconds"], "proof_bytes", ver["proof_bytes"],
          "verify_s", ver["independent_verifier_seconds"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=[*CASES, "f65521", "koalabear"])
    parser.add_argument("--baseline", type=Path)
    run(parser.parse_args())
