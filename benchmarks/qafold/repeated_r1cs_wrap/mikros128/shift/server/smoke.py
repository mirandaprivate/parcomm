"""Exercise the same driver as the model runs on two small synthetic inputs."""
from pathlib import Path
import json, subprocess, sys, tempfile
root = Path.cwd()
tree = root / 'tree/benchmarks/qafold/repeated_r1cs_wrap'
sys.path.insert(0, str(tree))
from run_collection_wrap import CASES, SAMPLED_SHAPES, sample_matrices, save
from test_outer import private_points
import run_outer as driver

for field in driver.FIELDS:
    width = CASES[field][2]
    with tempfile.TemporaryDirectory(dir=root/'private') as tmp:
        d = Path(tmp)
        _, stream = sample_matrices(width, SAMPLED_SHAPES)
        (d/'input.bin').write_bytes(stream)
        save(d/'capacity.json', dict(slots=8, dimension_log=9, logical_log=14, max_entries=14400))
        save(d/'points.json', private_points(width, SAMPLED_SHAPES))
        save(d/'desc.json', dict(format="parcomm-dense-bva-stream-description",
             storage_dtype=f"i{width*8}",shapes=SAMPLED_SHAPES, stream_bytes=len(stream),
             layout=dict(logical_entries=1 << (len(stream) // width - 1).bit_length())))
        data = json.loads(subprocess.check_output([sys.executable,'-B',tree/'run_outer.py',
             '--bin',root/'tree/target/release/model_zk','--outer-version','10',
             '--native-dir',root/'native','--field',field,'--description',d/'desc.json',
             '--input',d/'input.bin','--hidden-capacity',d/'capacity.json',
             '--private-points',d/'points.json','--output',d/'output','--threads','4',
             '--packed-log','4','--chunk-log','14','--interleave-log','3',
             '--merged-switches','2','--tree-cache-mib','256']))
        if not (data['verified'] and data['zk'] and data['backend']==driver.BACKENDS[10]
                and data['wrapper']['decide_levels']==2 and data['verifier']['verified']):
            raise ValueError('smoke verification failed')
        print(field, data['backend'], 'verified', data['proof_bytes'],flush=True)
