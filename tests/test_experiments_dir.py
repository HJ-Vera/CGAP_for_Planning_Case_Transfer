"""实验产物目录：写方（runner）和读方（run_eval / analyze_results）必须是同一个目录。"""

import os
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def test_eval_reads_from_the_directory_runner_writes_to():
    import config
    from experiments import RESULTS_DIR
    from eval import run_eval

    expected = (REPO / config.OUTPUT_DIR / "experiments").resolve()
    assert Path(RESULTS_DIR).resolve() == expected
    assert run_eval.EXPERIMENTS_DIR == expected


def test_no_code_hardcodes_the_old_outputtt_directory():
    for root, dirs, files in os.walk(REPO):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", "venv", ".venv", "output", "outputtt", "models", "tests")]
        for fn in files:
            if fn.endswith(".py"):
                path = os.path.join(root, fn)
                with open(path, encoding="utf-8") as f:
                    assert "outputtt" not in f.read(), path
