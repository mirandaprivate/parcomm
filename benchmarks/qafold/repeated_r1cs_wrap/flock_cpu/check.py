"""Check a completed on-server run using only the local receipts."""
from pathlib import Path
import csv
import hashlib
import json
import sys
import tarfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check(cond, message):
    if not cond:
        raise ValueError(message)


def report(folder):
    archive = folder / "receipts.tar.gz"
    check((folder/"exit.status").read_text().strip()=="0", "runner failed")
    check("ALL_12_VERIFIED" in (folder/"run.log").read_text(encoding="utf-8"), "missing run receipt")
    check(digest(archive.read_bytes()) == (folder/"receipts.sha256").read_text().split()[0],
          "wrong archive digest")
    # Never extract an arbitrary archive path. Only copy the checked metrics to disk.
    with tarfile.open(archive, "r:gz") as tar:
        files = {}
        for member in tar:
            if member.isdir():
                continue
            check(member.isfile() and member.name not in files, "unexpected member")
            files[member.name] = tar.extractfile(member).read()
    manifest = dict()
    for line in files.pop("results.sha256").decode().splitlines():
        sha, path = line.split("  ",1)
        check(path not in manifest, "duplicate hash")
        manifest[path] = sha
    check({p:digest(data) for p,data in files.items()} == manifest, "file digest mismatch")
    summary = json.loads(files["results/summary.json"])
    check(summary["executable_sha256"] == files["logs/binary.sha256"].decode().split()[0], "binary digest")
    check((summary["threads"],summary["verifier_threads"]) == (32,1), "thread count")
    check(set(summary["fields"]) == {"f65521-ext8","koalabear-ext4"}, "fields")
    for log, count in (("fold-test",2),("merkle-test",7)):
        check(f"test result: ok. {count} passed; 0 failed".encode() in files[f"logs/{log}.log"], log)
    rows = []
    for field, case in summary["fields"].items():
        results = case["results"]
        check(list(results) == ["base","gfni","cap","direct","fused","whole_32"], "configuration order")
        base = results["base"]["wrapper"]["wrapper_prover_seconds"]
        statements = set()
        for name,record in results.items():
            w,v = record["wrapper"],record["independent"]
            path = "results/"+field+"/"+name+"/"
            statements.add(tuple(files[path+f] for f in ("zk-commitment.json","zk-claims.json")))
            data = files[path+"proof.bin"]
            check(digest(data) == record["proof_sha256"] and len(data)==w["proof_bytes"]==v["proof_bytes"], "proof")
            for r in (w,v):
                check(r["zk"] and r["verified"] and r["backend"]=="parcomm-matrix-outer-v7"
                      and r["outer_pcs"]=="masked-additive-fri-ghash128"
                      and (r["fri_queries"], r["fri_log_inverse_rate"])==(232,1), "policy")
            g,c,d,n,m = record["flags"]
            expected = [k for k,flag in zip(("gfni_word_axis","direct_masked_fri","fused_worker_ntt"),(g,d,n)) if flag]
            check(w["kernels"]==expected and w["merkle_cached_bytes"]<=m<<20, "kernel dispatch / budget")
            if name=="fused":
                check(set(record["rejected"])=={"bit_flip","projection_flip"}, "negative checks")
            rows.append(dict(field=field,variant=name,prover_s=w["wrapper_prover_seconds"],
                saved_pct=100*(1-w["wrapper_prover_seconds"]/base),
                m4_links_s=w["masked_m4_and_links_s"],spartan_pcs_s=w["spartan_and_joint_pcs_s"],
                merkle_build_s=w["merkle_build_s"],merkle_rebuild_s=w["merkle_rebuild_s"],
                cached_mib=w["merkle_cached_bytes"]/2**20,rebuilt_mib=w["merkle_rebuilt_bytes"]/2**20,
                proof_kib=len(data)/1024,independent_s=v["independent_verifier_seconds"],
                peak_gib=w["peak_rss_kib"]/2**20,prover_setup_s=w["setup_seconds"],
                verifier_setup_s=v["setup_seconds"],load1=record["load_before"][0]))
        check(len(statements)==1,"statement changed")
    (folder/"summary.json").write_bytes(files["results/summary.json"])
    with (folder/"comparison.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(files)} artifacts and {len(rows)} proof receipts.")


if __name__=="__main__":
    report(Path(sys.argv[1]))
