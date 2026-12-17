"""Build an incremental source bundle against the verified BLAKE3 v7 tree."""
from pathlib import Path
import hashlib, sys, shutil, tarfile
here = Path(__file__).resolve().parent
prev, tree, archive, evidence, output = (Path(p).resolve(strict=True) for p in sys.argv[1:])
out = output / "package"
out.mkdir(mode=0o700)
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def files(p):
    for path in sorted(p.rglob('*')):
        if path.is_symlink():
            raise ValueError(path)
        if path.is_file():
            yield path.relative_to(p)
def checksum(path,paths,folder):
    path.write_text(''.join(f"{digest(folder / x)}  {x.as_posix()}\n" for x in paths))
if digest(archive) != "8c52ec660ed67b0369b7eeb8eeee4a781f478dc04d7abed10c7fc6a2c3813c27":
    raise ValueError('wrong base package')
with tarfile.open(archive) as tf:
    base = {Path(m.name).relative_to('tree'):hashlib.sha256(tf.extractfile(m).read()).hexdigest()
            for m in tf if m.isfile() and Path(m.name).parts[0]=='tree'}
if base != {p:digest(prev/p) for p in files(prev)}: raise ValueError("base differs")
src = {p:digest(tree/p) for p in files(tree)}
if base.keys() - src.keys(): raise ValueError("missing files")
for path,sha in src.items():
    if sha==base.get(path): continue
    if path.suffix not in ('.py','.rs','.toml','.csv','.sha256','.lock'):
        raise ValueError(path)
    dest=out/'overlay'/path
    dest.parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(tree/path,dest)
probe=Path('benchmarks/qafold/repeated_r1cs_wrap/src/bin/capacity_check.rs')
(out/'overlay'/probe).parent.mkdir(exist_ok=True,parents=True)
shutil.copyfile(here/probe.name,out/'overlay'/probe)
src[probe]=digest(here/probe.name)
(out/'source.sha256').write_text(''.join(f'{v}  {p}\n' for p,v in src.items()))
for key in ('run_once.sh','run_model.py','smoke.py','check_shift.py','differential.rs'):
    origin = (here if (here/key).exists() else here.parent) / key
    shutil.copyfile(origin,out/key)
    if key.endswith('.py'):compile(origin.read_bytes(),str(origin),'exec')
(out/'native.sha256').write_text(''.join(x+'\n' for x in (evidence/'binaries.sha256').read_text().splitlines() if '  native/' in x))
shutil.copyfile(evidence/'converters.sha256',out/'converters.sha256')
checksum(out/'public.sha256',sorted(f.relative_to(evidence) for f in evidence.glob('*/public/zk-*.json')),evidence)
if len((out/'public.sha256').read_text().splitlines())!=8:raise ValueError("missing public statement")
checksum(out/'manifest.sha256',list(files(out)),out)
print("source files",len(src),"overlay files",len(list(files(out/'overlay'))))
