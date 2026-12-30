"""
Checkpoint 断点恢复 — 每个 agent 完成后自动保存 state，失败后可从断点恢复
"""

import os
import json
import time
import copy
import uuid
from threading import RLock
from report_delivery import write_text_atomic
from router import should_continue
from typing import Optional

import numpy as np
import pandas as pd

import config
from config import OUTPUT_DIR


CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")


class CheckpointManager:
    """管理 state 的序列化、保存与加载"""

    def __init__(self, run_id: str = None):
        self._lock = RLock()
        self.run_id = run_id or f"run_{time.time_ns()}_{uuid.uuid4().hex[:8]}"
        self.run_dir = os.path.join(config.setting("CHECKPOINT_DIR", CHECKPOINT_DIR), self.run_id)
        os.makedirs(self.run_dir, exist_ok=True)
        print(f"📁 Checkpoint 目录: {self.run_dir}")

    def save_step(self, before, update, step_name):
        with self._lock:
            _, latest = self.load_latest()
            state = {**before, **update}
            if step_name.startswith("case_query_"):
                state["case_results"] = {
                    **before.get("case_results", {}),
                    **(latest or {}).get("case_results", {}),
                    **update.get("case_results", {}),
                }
            self.save(state, step_name)

    @staticmethod
    def _resumable(step, state):
        if step == "generate_report" or state.get("review_status") == "pending":
            return False
        return step != "evaluation" or should_continue(state) != "review_pending"

    def save(self, state: dict, step_name: str):
        with self._lock:
            progress = self._progress()
            completed = set(progress.get("completed", []))
            if step_name == "feedback_loop":
                completed = {"scenario_deconstruction"}
            completed.add(step_name)
            serializable = self._make_serializable(copy.deepcopy(state))
            # 进度索引同时提交状态和完成清单，分支快照不再充当完整状态。
            write_text_atomic(os.path.join(self.run_dir, step_name + ".json"),
                              json.dumps(serializable, ensure_ascii=False, default=str))
            write_text_atomic(os.path.join(self.run_dir, "_progress.json"), json.dumps({
                "state": serializable, "completed": sorted(completed),
                "last_step": step_name, "version": 1,
            }, ensure_ascii=False, default=str))
            write_text_atomic(os.path.join(self.run_dir, "_meta.json"), json.dumps({
                "run_id": self.run_id, "last_step": step_name,
                "resumable": self._resumable(step_name, state),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "user_query": state.get("user_query", ""),
            }, ensure_ascii=False))

    def _progress(self):
        path = os.path.join(self.run_dir, "_progress.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as stream:
                return json.load(stream)
        return {}

    def load(self, step_name: str) -> Optional[dict]:
        """加载指定步骤的 state 快照"""
        path = os.path.join(self.run_dir, f"{step_name}.json")
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def get_last_step(self) -> Optional[str]:
        """获取最近完成的步骤名"""
        meta_path = os.path.join(self.run_dir, "_meta.json")
        if not os.path.exists(meta_path):
            return None
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        return meta.get("last_step")

    def load_latest(self) -> tuple:
        """加载最近的 checkpoint，返回 (step_name, state) 或 (None, None)"""
        progress = self._progress()
        if progress:
            return progress["last_step"], progress["state"]
        step = self.get_last_step()
        if step is None:
            return None, None
        state = self.load(step)
        if state is not None and not state.get("user_query"):
            # 旧分支增量不含情境，只能回到可证明完整的情境快照重跑。
            state = self.load("scenario_deconstruction")
            step = "scenario_deconstruction"
        return step, state

    @staticmethod
    def list_runs() -> list:
        """列出所有可恢复的运行"""
        directory = config.setting("CHECKPOINT_DIR", CHECKPOINT_DIR)
        if not os.path.exists(directory):
            return []
        runs = []
        for d in sorted(os.listdir(directory), reverse=True):
            meta_path = os.path.join(directory, d, "_meta.json")
            if os.path.exists(meta_path):
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                if meta.get("run_id") != d:
                    continue
                # 旧元数据不含终态，只有停在评审节点的记录需要读取完整快照。
                if "resumable" not in meta:
                    step = meta.get("last_step")
                    state = {}
                    if step == "evaluation":
                        step, state = CheckpointManager(d).load_latest()
                    meta["resumable"] = CheckpointManager._resumable(step, state or {})
                if meta["resumable"]:
                    runs.append(meta)
        return runs

    def get_completed_steps(self) -> list:
        """读取与完整状态一起提交的已完成清单。"""
        progress = self._progress()
        if progress:
            return progress["completed"]
        return ["scenario_deconstruction"] if self.load("scenario_deconstruction") else []

    @classmethod
    def find_latest_run(cls, query: str):
        """查找同一 query 的最新运行，返回 CheckpointManager 或 None"""
        if not os.path.exists(CHECKPOINT_DIR):
            return None
        for d in sorted(os.listdir(CHECKPOINT_DIR), reverse=True):
            meta_path = os.path.join(CHECKPOINT_DIR, d, "_meta.json")
            if not os.path.exists(meta_path):
                continue
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if meta.get("user_query") == query:
                return cls(run_id=d)
        return None

    def _make_serializable(self, obj):
        """递归清理不可序列化的对象"""
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(v) for v in obj]
        elif isinstance(obj, (np.integer,)):
            return int(obj)
        elif isinstance(obj, (np.floating,)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, pd.DataFrame):
            return obj.to_dict("records")
        elif isinstance(obj, pd.Series):
            return obj.to_dict()
        elif isinstance(obj, (np.bool_,)):
            return bool(obj)
        else:
            return obj
