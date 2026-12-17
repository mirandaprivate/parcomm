"""Run one real model stream with the frozen v10 driver. Never export the private bundle."""
import os,sys,time,json,hashlib,subprocess,threading,traceback,math
from pathlib import Path
from datetime import datetime,timezone
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'tree/benchmarks/qafold/repeated_r1cs_wrap'))
import run_outer as driver
source=Path.home()/'parcomm-v4-hidden-20261212'
key=sys.argv[1]
if key not in ('8b8','8b16','70b8','70b16'): raise ValueError('unexpected model')
records=root/'evidence'/key
records.mkdir(mode=0o700)
private=root/'private'/key
private.mkdir(mode=0o700)
def save(path,data):
    temp=path.with_suffix('.part')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    temp.replace(path)
def event(stage):
    msg={'time':datetime.now(timezone.utc).isoformat(),'case':key,'stage':stage,'load':os.getloadavg(),'available_kib':int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])}
    print(json.dumps(msg),file=sys.stderr,flush=True)
    save(root/'progress.json',msg)
    with (records/'events.jsonl').open('a') as f: print(json.dumps(msg),file=f)
def check(ok,msg):
    if not ok: raise RuntimeError(msg)
entry=json.loads((root/'expected-inputs.json').read_bytes())[key+'-recompute']
profile=json.loads((root/'evidence/plans.json').read_bytes())['profiles'][key]
plan=profile['selected']
check(plan['interleave_log']==7 and plan['packed_log']==entry['packed_log'] and plan['query_rf_bits']==100 and plan['merged_switches']==2,'policy')
tag='70B' if key.startswith('70') else '8B'
word=key.endswith('16')
field='koalabear' if word else 'f65521'
model='Llama-3.1-'+tag+('-BF16'+('-community' if tag=='70B' else '') if word else '-W8A8')
opts=['--input','/data/mscong1/model-data/'+model,'--model-family','llama-bf16' if word else 'llama-w8a8','--storage-dtype','i16' if word else 'i8']
conv=[sys.executable,'-B',str(source/'qafold'/field/'modelconvert.py')]
save(records/'capacity.json',profile['capacity'])
cmd=[str(root/'tree/benchmarks/qafold/repeated_r1cs_wrap/run_outer.py'),'--bin',str(root/'tree/target/release/model_zk'),'--outer-version','10','--merged-switches','2','--tree-cache-mib','256','--native-dir',str(root/'native'),'--field',plan['field'],'--input','-','--description',str(private/'description.json'),'--hidden-capacity',str(records/'capacity.json'),'--output',str(records/'public'),'--threads','64','--packed-log',str(entry['packed_log']),'--interleave-log','7','--chunk-log','30']
save(records/'commands.json',{'driver':cmd,'converter':conv+['stream']+opts})
event('describe')
with (private/'describe.stderr').open('xb') as err:
    desc=json.loads(subprocess.check_output(conv+['describe-json']+opts,stderr=err))
check(all(desc['layout'][p]==entry[p] for p in ('active_entries','logical_entries')) and desc['stream_bytes']==entry['element_bytes']*entry['active_entries'],'input description')
save(private/'description.json',desc)
stream_result={}
def stream(fd):
    try:
        start=time.monotonic()
        h=hashlib.sha256()
        count=0
        with os.fdopen(fd,'wb',buffering=1<<20) as pipe,(private/'stream.stderr').open('xb') as err:
            proc=subprocess.Popen(conv+['stream']+opts,stdout=subprocess.PIPE,stderr=err)
            try:
                while True:
                    buf=proc.stdout.read(4<<20)
                    if not buf:break
                    h.update(buf);count+=len(buf);pipe.write(buf)
            finally:
                proc.stdout.close()
                rc=proc.wait()
        stream_result.update(sha256=h.hexdigest(),nbytes=count,exit_code=rc,elapsed_seconds=time.monotonic()-start)
        save(records/'input.json',stream_result)
    except Exception:
        (private/'stream.error').write_text(traceback.format_exc())
class Monitor:
    def __getattr__(self,name):return getattr(subprocess,name)
    def run(self,argv,**kw):
        if argv[0]!='/usr/bin/time':
            return subprocess.run(argv,**kw)
        phase=Path(argv[4]).stem
        check(phase in ('native','wrapper','verifier'),'stage')
        event(phase)
        save(private/(phase+'.cmd.json'),list(map(str,argv)))
        if phase=='native':
            rd,wr=os.pipe()
            t=threading.Thread(target=stream,args=(wr,))
            t.start()
            kw['stdin']=rd
        try:
            with (private/(phase+'.stderr')).open('xb') as err:
                kw['stderr']=err
                p=subprocess.run(argv,**kw)
        finally:
            if phase=='native':
                os.close(rd);t.join()
        (private/(phase+'.stdout')).write_bytes(p.stdout)
        if Path(argv[4]).is_file():(records/(phase+'.rss')).write_bytes(Path(argv[4]).read_bytes())
        check(p.returncode==0,phase+' exit '+str(p.returncode))
        if phase=='native':
            check(stream_result.get('exit_code')==0 and stream_result['nbytes']==desc['stream_bytes'] and stream_result['sha256']==entry['sha256'],'stream hash/bytes')
        return p
driver.subprocess=Monitor()
original=driver.measure
def monitored(work,phase,*args,**kwargs):
    record,rss=original(work,phase,*args,**kwargs)
    if phase!='native':save(records/(phase+'.json'),record)
    event(phase+'-passed')
    return record,rss
driver.measure=monitored
sys.argv=cmd
def publish():
    import contextlib
    with (private/'driver.json').open('x') as stdout,contextlib.redirect_stdout(stdout):
        driver.main()
    result=json.loads((private/'driver.json').read_text())
    native=result['native'];wrapper=result['wrapper'];verification=result['verifier']
    check(result['verified'] and result['zk'] and result['backend']==driver.BACKENDS[10]=='parcomm-single-packed-v10' and result['prover_threads']==64 and result['verifier_threads']==1,'backend')
    check(native['plan']==plan and native['proof_bytes']==plan['native_proof_bytes'] and verification['verified'] and wrapper['verified'],'plan and verification')
    check(math.isclose(wrapper['wrapper_prover_seconds'],wrapper['witness_seconds']+wrapper['zk_prover_seconds'],abs_tol=1e-6),'wrap timing')
    check(math.isclose(result['total_prover_seconds'],native['total_prover_seconds']+wrapper['wrapper_prover_seconds'],abs_tol=1e-6),'prover timing')
    check(wrapper['decide_levels']==2 and wrapper['blake3_compressions']>0 and wrapper['fri_queries']==232,'BLAKE3 v10 switching')
    check(wrapper['control_shards']==1 and wrapper['physical_port_words']==0 and wrapper['batch_logs']==[0,0,0], 'single binary relation')
    check(wrapper['outer_pcs']=='masked-additive-fri-ghash128' and wrapper['fri_log_inverse_rate']==1, 'outer PCS')
    import re
    trace=(private/'wrapper.stderr').read_text(errors='replace')
    counters={}
    for name in ('single_private_words','single_template_rows','single_instances','single_and','single_zero','single_imul','single_bmul','native_oracles','outer_mul','native_shift_key_bytes','native_shift_logical_refs','native_shift_total_s','native_shift_g_s','native_shift_monster_s','native_iop_commit_s','native_iop_intmul_s','native_iop_bitand_s','native_iop_binmul_s','native_prover_setup_s','native_verifier_setup_s','spartan_and_joint_pcs_s','retained_basefold_bytes','merkle_build_s','merkle_rebuild_s','merkle_node_bytes','merkle_cached_bytes','merkle_rebuilt_bytes','merkle_cache_limit_bytes'):
        values=re.findall(r'(?<!\w)'+name+r'=([0-9]+(?:\.[0-9]+)?)',trace)
        if values:
            counters[name]=list(map(float if name.endswith('_s') else int,values))
    save(records/'phase_totals.json',counters)
    save(records/'result.json',result)
    event('verified')
try:publish()
except BaseException:
    (private/'error.txt').write_text(traceback.format_exc())
    event('failed')
    raise
