"""Selected once-only global-interleave model runs in an isolated server directory."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import tarfile
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / 'logs'
CASES = [('8b8-recompute', 'f65521', 'parcomm-qafold', 'Llama-3.1-8B-W8A8', 'llama-w8a8', 'i8', 4, 33, 8053329920, '5b3bccda178bea933b34100f2112fad6819d281be85cc9a9131728e4d883db5d'), ('8b16-recompute', 'koalabear', 'parcomm-qafold-koalabear-8b', 'Llama-3.1-8B-BF16', 'llama-bf16', 'i16', 4, 33, 8053329920, '4a402790ceb49665c11d0f1466f0893b3b32d9445740756ee7eaf1a65c8d1c5f'), ('70b8-recompute', 'f65521', 'parcomm-qafold', 'Llama-3.1-70B-W8A8', 'llama-w8a8', 'i8', 6, 37, 70599843840, '1831cb4b5de22794fb7a98f0de0a54fc303738d572ca17934bc695cdee4bc6f8'), ('70b16-recompute', 'koalabear', 'parcomm-qafold-koalabear-8b', 'Llama-3.1-70B-BF16-community', 'llama-bf16', 'i16', 6, 37, 70599843840, '0aa5428f88d876241ce08db0a16c5a1d7a395cf6fde2a563052dc02a9ad6c7c3')]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def snapshot():
    memory = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
    processes = subprocess.check_output(['ps', '-eo', 'pid,pcpu,rss,comm', '--sort=-pcpu'], text=True)
    return dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), load=list(os.getloadavg()),
                available_gib=int(memory['MemAvailable'].split()[0]) / 2**20,
                processes='\n'.join(processes.splitlines()[:16]))


def status(phase, **values):
    record = dict(phase=phase, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **values)
    save(LOGS / 'progress.json', record)
    print(json.dumps(record), flush=True)


def wait_resources(label, minimum_gib):
    consecutive = 0
    while consecutive < 3:
        sample = snapshot()
        eligible = sample['available_gib'] >= minimum_gib and sample['load'][0] <= 30
        consecutive = consecutive + 1 if eligible else 0
        status('checking_resources', next_step=label, consecutive=consecutive, minimum_gib=minimum_gib, host=sample)
        if consecutive < 3:
            time.sleep(10)


def monitor(stop):
    while not stop.is_set():
        with (LOGS / 'load.jsonl').open('a') as out:
            out.write(json.dumps(snapshot()) + '\n')
        stop.wait(15)


def check_package():
    manifest = json.loads((ROOT / 'source-sha256.json').read_text())
    for name, digest in manifest.items():
        path = (ROOT / name).resolve()
        assert path.is_relative_to(ROOT.resolve()) and sha(path) == digest, name
    return len(manifest)


def accepted(bundle, log_n, packed_log):
    result = json.loads((bundle / 'result.json').read_text())
    verification = json.loads((bundle / 'verification.json').read_text())
    statement = json.loads((bundle / 'commitment.json').read_text())
    assert result['verified'] and verification['verified']
    assert result['cache_mode'] == 'recompute' and result['prover_threads'] == 64
    assert verification['threads'] == 1
    assert result['logical_entries'] == 2**log_n
    assert result['pcs_layout'] == 'whole-matrix-interleaved'
    assert statement['version'] == 3 and len(statement['roots']) == 1
    assert statement['config']['interleave_log'] == 7
    assert statement['config']['packed_log'] == packed_log and statement['config']['terminal_log'] == 10
    assert statement['config']['query_rf_bits'] == 100
    assert result['root_bytes'] == 32
    assert result['prover_profile']['native_openings'] == verification['profile']['native_openings'] == 1
    assert verification['profile']['authenticated_roots'] == 1
    assert result['prover_profile']['terminal_batch_binding_seconds'] == 0
    assert abs(result['total_prover_seconds'] - result['commit_seconds'] - result['opening_with_serialization_seconds']) < 1e-7
    assert (bundle / 'proof.bin').stat().st_size == result['proof_bytes']
    return result, verification


def main():
    LOGS.mkdir(exist_ok=False)  # Prevent any repeat, including after failure.
    build_root = Path('/dev/shm/mscong1-qafold-brakefold-refresh-four-20261128-build')
    build_root.mkdir(exist_ok=False)
    (ROOT / 'tmp').mkdir()
    (ROOT / 'bundles').mkdir()
    stop = threading.Event()
    watcher = threading.Thread(target=monitor, args=(stop,), daemon=True)
    env = os.environ.copy()
    env['PATH'] = str(Path.home() / '.cargo/bin') + ':' + env['PATH']
    env.update(RUSTFLAGS='-C target-cpu=native', RAYON_NUM_THREADS='64', CARGO_BUILD_JOBS='4',
               TMPDIR=str(ROOT / 'tmp'), LC_ALL='C', QAFOLD_WHT_SCHEDULE='local')

    def run(command, label):
        save(LOGS / (label + '-command.json'), command)
        with (LOGS / (label + '.log')).open('w') as out:
            subprocess.run(command, check=True, stdout=out, stderr=subprocess.STDOUT, env=env, cwd=ROOT)

    try:
        status('checking_source', files=check_package())
        watcher.start()
        config = ROOT / 'cargo-vendor.toml'
        config.write_text('[source.crates-io]\nreplace-with="vendored-sources"\n[source.vendored-sources]\ndirectory=' + json.dumps(str(ROOT / 'deps')) + '\n')
        cargo = ['cargo', '+1.95', '--config', str(config)]
        wait_resources('build_and_validation', 96)
        for command, label in [(['lscpu'], 'cpu'), (['free', '-b'], 'memory'), (['df', '-h', '/', '/dev/shm'], 'disk'), (['rustc', '+1.95', '-Vv'], 'rust')]:
            run(command, label)
        binaries = {}
        for field, name in [('f65521', 'parcomm-qafold'), ('koalabear', 'parcomm-qafold-koalabear-8b')]:
            status('build_and_validation', field=field)
            env['CARGO_TARGET_DIR'] = str(build_root / ('target-' + field))
            manifest = str(ROOT / field / 'Cargo.toml')
            run(cargo + ['test', '--release', '--offline', '--locked', '--manifest-path', manifest, '--', '--test-threads=1'], field + '-tests')
            native = str(ROOT / field / 'vendor/qafold/Cargo.toml')
            run(cargo + ['test', '--release', '--offline', '--locked', '--manifest-path', native, '--', '--test-threads=1'], field + '-native-tests')
            hash_manifest = str(ROOT / field / 'vendor/blake2s_simd/Cargo.toml')
            if Path(hash_manifest).is_file():
                run(cargo + ['test', '--release', '--offline', '--locked', '--manifest-path', hash_manifest, '--lib'], field + '-hash-tests')
            run(cargo + ['build', '--release', '--offline', '--locked', '--manifest-path', manifest, '--features', 'encoding-profile', '--bin', name, '--example', 'qa_encoding'], field + '-build')
            binary = build_root / ('target-' + field) / 'release' / name
            binaries[field] = binary
            wait_resources(field + '-encoding-comparison', 96)
            encoding_results = []
            for schedule in ('dram', 'local'):
                env['QAFOLD_WHT_SCHEDULE'] = schedule
                command = [str(binary.parent / 'examples/qa_encoding'), '23', '64', '8']
                label = field + '-encoding-' + schedule
                run(command, label)
                encoding_results.append(json.loads((LOGS / (label + '.log')).read_text()))
            assert encoding_results[0]['codeword_blake2s'] == encoding_results[1]['codeword_blake2s']
            env['QAFOLD_WHT_SCHEDULE'] = 'local'
            save(LOGS / (field + '-encoding-comparison.json'), encoding_results)

            (LOGS / (field + '-binary.sha256')).write_text(sha(binary) + '\n')
            bundle = ROOT / 'bundles' / (field + '-smoke')
            run([str(binary), 'demo', '--output', str(bundle), '--threads', '64', '--interleave-log', '7', '--packed-log', '4', '--terminal-log', '10', '--cache-mode', 'recompute'], field + '-smoke')
            run([str(binary), 'verify', '--output', str(bundle), '--threads', '1'], field + '-smoke-verify')
            smoke = json.loads((bundle / 'result.json').read_text())
            accepted(bundle, smoke['logical_entries'].bit_length() - 1, 4)
        records = []
        for label, field, _, model, family, dtype, packed, log_n, active, input_hash in CASES:
            # Bounded encoding buffers and recompute mode fit the 70B input,
            # row hash states and opening workspaces with 280 GiB available.
            wait_resources(label, 280 if log_n == 37 else 96)
            converter = ['python3', str(ROOT / field / 'modelconvert.py')]
            args = ['--input', '/home/mscong1/git/model-data/' + model, '--model-family', family, '--storage-dtype', dtype]
            description_file = LOGS / (label + '-description.json')
            describe = converter + ['describe-json'] + args
            save(LOGS / (label + '-description-command.json'), describe)
            with description_file.open('w') as out:
                subprocess.run(describe, check=True, stdout=out, env=env)
            description = json.loads(description_file.read_text())
            assert description['layout']['active_entries'] == active and description['layout']['logical_entries'] == 2**log_n
            (LOGS / (label + '-started')).open('x').close()
            bundle = ROOT / 'bundles' / label
            binary = str(binaries[field])
            command = ['/usr/bin/time', '-v', '-o', str(LOGS / (label + '-resources.log')), binary, 'prove', '--description', str(description_file), '--input', '-', '--output', str(bundle), '--threads', '64', '--interleave-log', '7', '--chunk-log', '30', '--packed-log', str(packed), '--terminal-log', '10', '--cache-mode', 'recompute']
            convert = converter + ['stream'] + args
            save(LOGS / (label + '-command.json'), command)
            save(LOGS / (label + '-stream-command.json'), convert)
            before = snapshot()
            status('single_run_start', label=label)
            started = time.monotonic()
            digest, count = hashlib.sha256(), 0
            with (LOGS / (label + '-stdout.jsonl')).open('w') as out, (LOGS / (label + '-stages.log')).open('w') as err, (LOGS / (label + '-conversion.log')).open('w') as cerr:
                prover = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=out, stderr=err, env=env)
                producer = subprocess.Popen(convert, stdout=subprocess.PIPE, stderr=cerr, env=env)
                try:
                    for block in iter(lambda: producer.stdout.read(8 << 20), b''):
                        digest.update(block)
                        count += len(block)
                        assert count <= description['stream_bytes']
                        prover.stdin.write(block)
                    producer.stdout.close()
                    assert producer.wait() == 0
                    prover.stdin.close()
                    assert count == description['stream_bytes'] and digest.hexdigest() == input_hash
                    status('proving', label=label, input_sha256=digest.hexdigest())
                    assert prover.wait() == 0
                finally:
                    # Only reap children launched by this failed case, never other jobs.
                    for process in (producer, prover):
                        if process.poll() is None:
                            process.terminate()
                            process.wait()
            wall = time.monotonic() - started
            after = snapshot()
            wait_resources(label + '-independent-verifier', 32)
            status('independent_verification', label=label)
            run(['/usr/bin/time', '-v', '-o', str(LOGS / (label + '-verify-resources.log')), binary, 'verify', '--output', str(bundle), '--threads', '1'], label + '-verify')
            result, verification = accepted(bundle, log_n, packed)
            assert result['active_entries'] == active
            resources = (LOGS / (label + '-resources.log')).read_text()
            assert 'Exit status: 0' in resources
            peak = int(next(line.split(':')[1] for line in resources.splitlines() if 'Maximum resident set size' in line))
            hashes = {name: sha(bundle / name) for name in ('commitment.json', 'claims.json', 'proof.bin', 'result.json', 'verification.json')}
            record = dict(label=label, runs=1, terminal_log=10, interleave_log=7, result=result, verification=verification, artifact_sha256=hashes, input_sha256=digest.hexdigest(), input_bytes=count, peak_rss_kib=peak, pipeline_wall_seconds=wall, host_before=before, host_after=after)
            records.append(record)
            save(LOGS / 'measurements.json', records)
            status('trial_complete', label=label, prover_seconds=result['total_prover_seconds'], proof_bytes=result['proof_bytes'])
        check_package()
        (LOGS / 'status.txt').write_text('success\n')
        status('success', cases=len(records))
        (ROOT / 'exit.status').write_text('0\n')
        stop.set()
        watcher.join()
        paths = [p for directory in ('logs', 'bundles') for p in (ROOT / directory).rglob('*') if p.is_file()]
        paths += [ROOT / name for name in ('run_interleaved_four.py', 'source-sha256.json', 'exit.status')]
        save(ROOT / 'artifacts-sha256.json', {str(p.relative_to(ROOT)): sha(p) for p in paths})
        paths.append(ROOT / 'artifacts-sha256.json')
        with tarfile.open(ROOT / 'results-once.tar.gz', 'w:gz') as archive:
            for p in paths:
                archive.add(p, arcname=str(p.relative_to(ROOT)), recursive=False)
        (ROOT / 'results-once.sha256').write_text(sha(ROOT / 'results-once.tar.gz') + '\n')
        print('ALL_REQUESTED_CASES_VERIFIED', flush=True)
    except Exception:
        (LOGS / 'failure.txt').write_text(traceback.format_exc())
        (ROOT / 'exit.status').write_text('1\n')
        status('failed')
        raise
    finally:
        stop.set()
        if watcher.is_alive():
            watcher.join()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-package-only', action='store_true')
    parser.add_argument('--models', choices=('8B', '70B', 'all'), default='all')
    options = parser.parse_args()
    if options.models != 'all':
        CASES = [case for case in CASES if case[0].startswith(options.models.lower())]
    if options.check_package_only:
        print(json.dumps(dict(validated_files=check_package())))
    else:
        main()
