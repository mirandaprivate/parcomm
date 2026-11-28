"""Validate the selected frozen global-interleave cases and update their logs."""
from pathlib import Path
import hashlib
import json
import tarfile

REPO = Path(__file__).resolve().parents[1].parent
RUN = REPO / 'qafold/brakefold_refresh_four_20261128'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main(run_directory=None):
    global RUN
    if run_directory is not None:
        RUN = Path(run_directory).resolve()
    package = json.loads((RUN / 'package.json').read_text())
    assert sha(RUN / 'source.tar.gz') == package['sha256']
    archive = RUN / 'results-once.tar.gz'
    archive_hash = sha(archive)
    assert archive_hash == (RUN / 'results-once.sha256').read_text().strip()
    evidence = RUN / 'evidence'
    if not (evidence / 'bundles').exists():
        evidence.mkdir(exist_ok=True)
        with tarfile.open(archive) as tf:
            members = tf.getmembers()
            assert sum(m.size for m in members) < 2**31
            for m in members:
                assert m.isfile() or m.isdir()
                assert (evidence / m.name).resolve().is_relative_to(evidence.resolve())
            for m in members:
                destination = evidence / m.name
                if destination.exists():
                    if m.isfile():
                        assert destination.is_file() and sha(destination) == hashlib.sha256(tf.extractfile(m).read()).hexdigest(), m.name
                    else:
                        assert destination.is_dir(), m.name
                else:
                    tf.extract(m, evidence, filter='data')
    for name, digest in json.loads((evidence / 'artifacts-sha256.json').read_text()).items():
        path = (evidence / name).resolve()
        assert path.is_relative_to(evidence.resolve()) and sha(path) == digest, name
    assert json.loads((evidence / 'source-sha256.json').read_text()) == json.loads((RUN / 'source-sha256.json').read_text())
    assert (evidence / 'exit.status').read_text().strip() == '0'
    logs = evidence / 'logs'
    assert (logs / 'status.txt').read_text().strip() == 'success'
    for field in ('f65521', 'koalabear'):
        for suffix in ('tests', 'native-tests'):
            text = (logs / f'{field}-{suffix}.log').read_text()
            assert 'test result: ok.' in text and 'test result: FAILED' not in text
        hash_tests = logs / f'{field}-hash-tests.log'
        if hash_tests.exists():
            text = hash_tests.read_text()
            assert 'test result: ok.' in text and 'test result: FAILED' not in text
    records = json.loads((logs / 'measurements.json').read_text())
    expected_inputs = json.loads((RUN / 'expected-inputs.json').read_text())
    assert len(records) == len(expected_inputs) and {r['label'] for r in records} == set(expected_inputs)
    comparison, writes = [], []
    for record in records:
        label = record['label']
        expected = expected_inputs[label]
        filename = expected['filename']
        previous_path = RUN / 'previous_results' / filename
        old_text = previous_path.read_text(encoding='utf-8-sig')
        previous, _ = json.JSONDecoder().raw_decode(old_text.split('=== Full original measurement record (JSON) ===', 1)[1].lstrip())
        r, v = record['result'], record['verification']
        bundle = evidence / 'bundles' / label
        assert record['runs'] == 1 and record['interleave_log'] == 7 and record['terminal_log'] == 10
        assert r['verified'] and v['verified'] and r['prover_threads'] == 64 and v['threads'] == 1
        assert r['cache_mode'] == 'recompute' and r['pcs_layout'] == 'whole-matrix-interleaved'
        assert r['active_entries'] == expected['active_entries'] and r['logical_entries'] == expected['logical_entries']
        assert record['input_sha256'] == expected['sha256'] == previous['input_sha256']
        assert record['input_bytes'] == expected['active_entries'] * expected['element_bytes']
        assert r['prover_profile']['native_openings'] == v['profile']['native_openings'] == 1
        assert v['profile']['authenticated_roots'] == 1 and r['root_bytes'] == 32
        assert r['prover_profile']['terminal_batch_binding_seconds'] == 0
        assert abs(r['total_prover_seconds'] - r['commit_seconds'] - r['opening_with_serialization_seconds']) < 1e-7
        statement = json.loads((bundle / 'commitment.json').read_text())
        assert statement['version'] == 3 and len(statement['roots']) == 1
        config = statement['config']
        assert config['interleave_log'] == 7 and config['terminal_log'] == 10 and config['query_rf_bits'] == 100
        assert config['packed_log'] == expected['packed_log']
        for name, digest in record['artifact_sha256'].items():
            assert name in {'commitment.json', 'claims.json', 'proof.bin', 'result.json', 'verification.json'}
            assert sha(bundle / name) == digest
        assert (bundle / 'proof.bin').stat().st_size == r['proof_bytes']
        previous_hashes = previous.get('artifact_sha256', previous.get('artifacts_sha256', {}))
        assert record['artifact_sha256']['proof.bin'] == previous_hashes['proof.bin'], ('proof changed', label)
        assert record['artifact_sha256']['commitment.json'] == previous_hashes['commitment.json'], ('commitment changed', label)
        for suffix in ('resources', 'verify-resources'):
            assert 'Exit status: 0' in (logs / f'{label}-{suffix}.log').read_text()
        resources = (logs / f'{label}-resources.log').read_text()
        rss = int(next(line.split(':')[1] for line in resources.splitlines() if 'Maximum resident set size' in line))
        assert rss == record['peak_rss_kib']
        row = dict(label=label, prover_seconds=r['total_prover_seconds'], commit_seconds=r['commit_seconds'],
                   opening_with_serialization_seconds=r['opening_with_serialization_seconds'],
                   independent_verifier_seconds=v['verification_with_read_decode_seconds'],
                   prover_setup_seconds=r['setup_seconds'], verifier_setup_seconds=v['setup_seconds'],
                   peak_rss_gib=rss / 2**20, proof_bytes=r['proof_bytes'], proof_kib=r['proof_bytes'] / 1024,
                   old_prover_seconds=previous['result']['total_prover_seconds'],
                   old_proof_kib=previous['result']['proof_bytes'] / 1024)
        row['proof_reduction_percent'] = 100 * (1 - row['proof_kib'] / row['old_proof_kib'])
        comparison.append(row)
        lines = [
            'QAFold ParComm full public-metadata end-to-end experiment',
            'Layout: whole-matrix interleave; version=3; interleave_log=7 (128 columns).',
            'Persistent roots=1; native openings=1; no chunk or cross-root binding proof.',
            f"packed_log={config['packed_log']}; terminal_log=10; query_rf_bits=100",
            'cache_mode=recompute (low memory); runs=1; CPU only; prover_threads=64; independent_verifier_threads=1.',
            'Scope: public shape/point/value; full verification; no ZK wrapper or model inference.',
            '8-bit: W8A8 signed integers; 16-bit: BF16 raw bit patterns.',
            'Prover=commit+opening/serialization; setup, input loading and claim generation are separate.',
            'Verifier includes proof read/decode, excludes setup. All Merkle/codeword reconstruction is in prover time.',
            'Unrelated concurrent workloads were preserved; see logs/load.jsonl. Single-run comparisons are not controlled speedup measurements.',
            'source_measurement = ' + str(logs / 'measurements.json'), 'source_record = ' + label,
            'previous_result = ' + str(previous_path), 'source_archive_sha256 = ' + package['sha256'],
            'results_archive_sha256 = ' + archive_hash, '',
        ]
        lines += [f'{key} = {value}' for key, value in row.items() if key != 'label']
        lines += [f"input_seconds = {r['input_seconds']}", f"claim_generation_seconds = {r['claim_generation_seconds']}",
                  f"pipeline_wall_seconds = {record['pipeline_wall_seconds']}", '',
                  '=== Full original measurement record (JSON) ===', json.dumps(record, indent=2), '']
        writes.append((REPO / filename, '\n'.join(lines)))
    # Validate every case before replacing any current result.
    for path, text in writes:
        path.write_text(text, encoding='utf-8')
    (RUN / 'comparison.json').write_text(json.dumps(comparison, indent=2) + '\n')
    print(json.dumps(comparison, indent=2))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-directory', type=Path, default=RUN)
    main(parser.parse_args().run_directory)
