"""报告交付的最小约定，由生成器与实验入口共同使用。"""

import hashlib
import os
from pathlib import Path
import uuid
from threading import RLock

_commit_lock = RLock()


def report_fingerprint(content):
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def write_text_atomic(path, content):
    with _commit_lock:
        _write_text_atomic(path, content)


def _write_text_atomic(path, content):
    path = Path(path)
    prefix = "report" if "report" in path.name else "tmp"
    temporary = path.with_name(f".{prefix}-{uuid.uuid4().hex[:8]}")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            stream.write(content)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def require_report(content):
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("报告生成失败：模型未返回有效正文")
    return content
