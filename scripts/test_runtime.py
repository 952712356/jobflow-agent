"""为手工回归脚本分配隔离的临时运行目录。"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


def isolate_test_runtime() -> Path:
    runtime_dir = Path(tempfile.mkdtemp(prefix="jobflow-test-"))
    os.environ["JOBFLOW_RUNTIME_DIR"] = str(runtime_dir)
    return runtime_dir
