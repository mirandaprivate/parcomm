"""One small CLI run per tail profile, followed by witness-free verification."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

binary = sys.argv[1]
with tempfile.TemporaryDirectory(prefix="qafold-proof-size-") as directory:
    for terminal_log in (0, 10):
        output = Path(directory) / str(terminal_log)
        command = [
            binary,
            "demo",
            "--output",
            str(output),
            "--chunk-log",
            "10",
            "--terminal-log",
            str(terminal_log),
            "--threads",
            "2",
            "--cache-mode",
            "recompute",
        ]
        proved = subprocess.run(command, check=True, capture_output=True, text=True)
        verify_command = [binary, "verify", "--output", str(output), "--threads", "1"]
        verified = subprocess.run(verify_command, check=True, capture_output=True, text=True)
        assert json.loads(verified.stdout)["verified"]
        statement_path = output / "commitment.json"
        statement = json.loads(statement_path.read_text())
        if terminal_log == 0:
            assert "terminal_log" not in statement["config"]
        else:
            assert statement["config"]["terminal_log"] == 10
        # Changing the configured stopping point must not preserve acceptance.
        statement["config"]["terminal_log"] = 10 if terminal_log == 0 else 0
        statement_path.write_text(json.dumps(statement))
        rejected = subprocess.run(verify_command, capture_output=True, text=True)
        assert rejected.returncode != 0
        print(
            json.dumps(
                {
                    "binary": binary,
                    "terminal_log": terminal_log,
                    "proof_bytes": (output / "proof.bin").stat().st_size,
                    "independent_verified": True,
                    "profile_tamper_rejected": True,
                }
            )
        )
