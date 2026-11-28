from pathlib import Path
r=Path(__file__).resolve().parents[1]
s=(r/'run_interleaved_four.py').read_text()
s=s.replace("LOGS.mkdir(exist_ok=False)", "assert LOGS.is_dir()")
s=s.replace("build_root.mkdir(exist_ok=False)", "assert build_root.is_dir()")
s=s.replace("(ROOT / 'tmp').mkdir()", "assert (ROOT / 'tmp').is_dir()")
s=s.replace("(ROOT / 'bundles').mkdir()", "assert (ROOT / 'bundles').is_dir()")
start=s.index("        wait_resources('build_and_validation', 96)")
end=s.index("        records = []",start)
s=s[:start]+"        binaries = {field: build_root / ('target-' + field) / 'release' / name for field, name in [('f65521','parcomm-qafold'),('koalabear','parcomm-qafold-koalabear-8b')]}\n"+s[end:]
s=s.replace('/home/mscong1/git/model-data/','/data/mscong1/model-data/')
ns={'__file__':str(r/'run_interleaved_four.py'),'__name__':'resume_validated_models'}
exec(compile(s,str(r/'run_interleaved_four.py'),'exec'),ns)
ns['main']()
