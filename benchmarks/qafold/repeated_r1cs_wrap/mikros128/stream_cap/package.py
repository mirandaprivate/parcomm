#!/usr/bin/env python3
"""Freeze the isolated v16 build with the previous model driver's input checks."""
import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[2] / "active_prefix/server-20261216/package"


def driver():
    path = OLD / "run_model.py"
    if sha256(path.read_bytes()).hexdigest() != "437619315226103652dd692c97cc859f34748a86595298143e79ae4fad8429b6":
        raise ValueError("unexpected model driver")
    s = path.read_text()
    s = s.replace("v10", "v16").replace("'--outer-version','10'", "'--outer-version','16'")
    s = s.replace("BACKENDS[10]", "BACKENDS[16]").replace(",'70b8','70b16'", "")
    s = s.replace("('single_private_words',", "('stream_mask','direct_masked_fri','merkle_stream_trees','native_rounds','single_private_words',")
    s = s.replace("    save(records/'phase_totals.json',counters)", """    for report in (wrapper,verification):
        check(report['outer_fiat_shamir']==report['outer_merkle_hash']=='blake3-256','hash suite')
    check(counters.get('stream_mask')==[1] and counters.get('merkle_stream_trees',[0])[0]>0,'stream path')
    save(records/'phase_totals.json',counters)""")
    compile(s, str(path), "exec")
    return s


def package(tree, out):
    src = tree / "benchmarks/qafold/repeated_r1cs_wrap"
    if "merkle_stream_trees" not in (src/"src/outer_merkle.rs").read_text():
        raise ValueError("expected the v16 streaming tree")
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    work = out / "package"
    for name in ("benchmarks", "qafold", "binius", ".cargo"):
        shutil.copytree(tree/name, work/"tree"/name, ignore=shutil.ignore_patterns("__pycache__", "target", "*.pyc"))
    shutil.copyfile(HERE/"run_once.sh", work/"run_once.sh")
    shutil.copyfile(HERE.parent/"fast_commit/smoke.py", work/"smoke.py")
    (work/"run_model.py").write_text(driver(), newline="\n")
    files = sorted(p for p in work.rglob("*") if p.is_file())
    with (work/"manifest.sha256").open("w", newline="\n") as f:
        for p in files:
            print(sha256(p.read_bytes()).hexdigest(), p.relative_to(work).as_posix(), sep="  ", file=f)
    archive = out/"source.tar.gz"
    subprocess.run(["tar","--sort=name","--mtime=@0","--owner=0","--group=0","--numeric-owner","-czf",
                    archive.resolve(), "-C", work, "."],check=True)
    digest = sha256(archive.read_bytes()).hexdigest()
    (out/"source.sha256").write_text(digest+"  source.tar.gz\n")
    print(digest, archive.stat().st_size, len(files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    package(args.tree.resolve(strict=True), args.out)
