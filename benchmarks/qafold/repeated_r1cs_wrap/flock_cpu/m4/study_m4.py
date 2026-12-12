"""One fresh hidden v4 fixture per field, one outer v7 proof per configuration."""
import argparse, hashlib, json, os, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'benchmarks/qafold/repeated_r1cs_wrap'))
from profile_variants import fixture, run, check_frame, proof_hash, check_projected_ports
from test_outer import PUBLIC, negative_cases
from run_outer import stage_statements, require, FIELDS
# Same binary, same private input per field. CSPRNG is never seeded by the driver.
CASES = ['fused_prev','raw','packed','stripe','sumcheck','borrow']
def knobs(gfni,cap,direct,ntt):
    os.environ.update(PARCOMM_GFNI=str(gfni),PARCOMM_CUT_LOG=str(cap),
                      PARCOMM_DIRECT_FRI=str(direct), PARCOMM_FUSE_NTT=str(ntt))
def save():
    (out/"summary.tmp").write_text(json.dumps(report,indent=2)+"\n")
    (out/"summary.tmp").replace(out/"summary.json")
def measure(field):
    case = report["fields"][field] = {"results":{}}
    path = out/field
    path.mkdir()
    os.environ["PARCOMM_M4_LEVEL"]="0"
    os.environ["PARCOMM_BORROW_SCHEDULE"]="0"
    knobs(0,0,0,0)
    with tempfile.TemporaryDirectory(dir=ROOT,prefix="private-") as td:
        tmp = Path(td)
        bundle = tmp / "native"
        config, case["native"] = fixture(args,field,tmp,bundle)
        original = tuple((bundle / n).read_bytes() for n in PUBLIC[:2])
        for level,name in enumerate(CASES):
            if args.quick and level not in (0,5): continue
            g,c,d,n,m=1,12,1,1,32
            os.environ["PARCOMM_M4_LEVEL"]=str(min(level,4))
            os.environ["PARCOMM_BORROW_SCHEDULE"]=str(int(level==5))
            folder = path/name
            folder.mkdir()
            inputs = [folder / f for f in PUBLIC]
            require(stage_statements(config,bundle,*inputs[:2])==original,"statement differs")
            knobs(g,c,d,n)
            load = os.getloadavg()
            print(field,name,"proving",load,flush=True)
            result = run(tmp,7,exe,args.threads,"wrap-outer",bundle,*inputs,cache_bytes=m<<20)
            check_frame(inputs[2],original,7)
            check_projected_ports(result,field,7)
            require(inputs[2].stat().st_size==result["proof_bytes"],"proof length")
            case["results"][name]=dict(wrapper=result,proof_sha256=proof_hash(inputs[2]),
                level=level,load_before=load,load_after=os.getloadavg(),flags=[g,c,d,n,m])
            print(name,result['wrapper_prover_seconds'],result['merkle_rebuild_s'],result['kernels'],flush=True)
            save()
    os.environ["PARCOMM_M4_LEVEL"]="0"
    os.environ["PARCOMM_BORROW_SCHEDULE"]="0"
    knobs(0,0,0,0)
    with tempfile.TemporaryDirectory(dir=ROOT,prefix="verify-") as td:
        tmp=Path(td)
        base=case["results"]["fused_prev"]["wrapper"]
        for name in case["results"]:
            folder=path/name
            inputs=[folder/f for f in PUBLIC]
            require(set(inputs)==set(folder.iterdir()),"unexpected public file")
            record=case["results"][name]
            require(tuple(x.read_bytes() for x in inputs[:2])==original,"public statement changed")
            require(record["proof_sha256"]==proof_hash(inputs[2]),"proof changed")
            record["independent"]=run(tmp,7,verifier,1,"verify-outer",*inputs)
            for metric in ("blake2s_compressions","extension_products","modular_sums",
                           "physical_port_words","traces","batch_logs","opening_queries_and_rows"):
                require(base[metric]==record["wrapper"][metric],metric+" changed")
            if name=="borrow":
                record["rejected"]=negative_cases(verifier,folder,tmp,cases=("bit_flip","projection_flip"),version=7)
            save()
            print(field,name,"independent verified",flush=True)
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--native-dir",type=Path,required=True)
    parser.add_argument("--threads",type=int,default=32)
    parser.add_argument("--out",type=Path,default=ROOT/"results")
    parser.add_argument("--bin",type=Path,default=ROOT/"target/release/model_zk")
    parser.add_argument("--quick",action="store_true")
    parser.add_argument("--verify-bin",type=Path,required=True)
    args=parser.parse_args()
    verifier=args.verify_bin.resolve(strict=True)
    exe=args.baseline=args.bin.resolve(strict=True)
    args.dimension_log,args.slots,args.logical_log=9,8,14
    os.umask(0o077)
    out=args.out.resolve()
    out.mkdir(exist_ok=False)
    report=dict(scope="hidden v4 synthetic, 8 slots, log 14, outer v7, one proof per variant",
                threads=args.threads,verifier_threads=1,verifier_sha256=proof_hash(verifier),executable_sha256=proof_hash(exe),
                native_binary_sha256={k:proof_hash(args.native_dir/v[0]) for k,v in FIELDS.items()},
                fields={})
    for key in FIELDS: measure(key)
    print("QUICK_OK" if args.quick else "ALL_12_VERIFIED",flush=True)
