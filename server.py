"""
FastAPI 服务端 — 多智能体城市规划系统 Web 界面 (异步版)

功能:
  - SSE (Server-Sent Events) 实时流式输出各智能体的运行日志
  - 异步执行工作流，前端实时显示进度
  - 最终报告 Markdown 渲染
"""

import os
import sys
import asyncio
import json
import queue
import uuid
import warnings
import logging
import io
import contextvars

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

import config
from state import AgentState, case_result_key, merge_case_results
from pipeline import STEP_LABELS, MAX_REVIEW_ITERATIONS, ordered_step_ids, case_query_step_ids

import langsmith

os.environ["MPLBACKEND"] = "Agg"
import matplotlib                          # noqa: E402
matplotlib.use("Agg")

warnings.filterwarnings("ignore", category=UserWarning, module="bs4")
logging.getLogger("bs4.dammit").setLevel(logging.ERROR)

app = FastAPI(title="Urban Planning Multi-Agent System")

app.mount(
    "/static",
    StaticFiles(directory=os.path.join(os.path.dirname(__file__), "web", "static")),
    name="static",
)
os.makedirs(config.OUTPUT_DIR, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=config.OUTPUT_DIR), name="outputs")

_tasks: dict = {}
_cancel_events: dict = {}
_active_captures: contextvars.ContextVar = contextvars.ContextVar("active_capture", default=None)


class _StreamCapture:
    """异步 stdout 捕获器，通过 contextvars 路由 print 输出到 SSE 队列"""

    def __init__(self, msg_queue: queue.Queue, step_id: str, cancel_event=None):
        self._queue = msg_queue
        self._step_id = step_id
        self._buffer = ""
        self._cancel = cancel_event

    def receive(self, text: str) -> int:
        if not text:
            return 0
        if self._cancel and self._cancel.is_set():
            raise InterruptedError("用户取消")
        self._buffer += text
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            line = line.strip()
            if line:
                self._queue.put({
                    "type": "log",
                    "step_id": self._step_id,
                    "text": line,
                })
        return len(text)

    def flush(self):
        if self._buffer.strip():
            self._queue.put({
                "type": "log",
                "step_id": self._step_id,
                "text": self._buffer.strip(),
            })
            self._buffer = ""


class _RoutedStdout(io.TextIOBase):
    """全局 sys.stdout 替换，通过 contextvars 路由到当前任务捕获器"""

    def __init__(self, fallback: io.TextIOBase):
        self._fallback = fallback

    def write(self, text: str) -> int:
        cap = _active_captures.get(None)
        if cap is not None:
            return cap.receive(text)
        return self._fallback.write(text)

    def flush(self):
        cap = _active_captures.get(None)
        if cap is not None:
            cap.flush()
        else:
            self._fallback.flush()

    @property
    def encoding(self):
        return getattr(self._fallback, "encoding", "utf-8")

    def fileno(self):
        return self._fallback.fileno()


_real_stdout = sys.stdout
sys.stdout = _RoutedStdout(_real_stdout)


@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = os.path.join(os.path.dirname(__file__), "web", "index.html")
    with open(html_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.post("/api/cancel/{task_id}")
async def cancel_task(task_id: str):
    if task_id not in _tasks:
        return JSONResponse({"error": "task not found"}, status_code=404)
    if task_id in _cancel_events:
        _cancel_events[task_id].set()
    task = _tasks[task_id]
    task["status"] = "cancelled"
    task["queue"].put({"type": "status", "agent": "system", "text": "\u23f9\ufe0f \u7528\u6237\u5df2\u7ec8\u6b62\u5206\u6790\u6d41\u7a0b"})
    return JSONResponse({"status": "cancelled"})


@app.post("/api/run")
async def start_run(request: Request):
    body = await request.json()
    user_query = body.get("query", "").strip()
    if not user_query:
        return JSONResponse({"error": "query \u4e0d\u80fd\u4e3a\u7a7a"}, status_code=400)

    from checkpoint import CheckpointManager
    requested = body.get("run_id") or body.get("resume_run_id")
    candidates = [r for r in CheckpointManager.list_runs()
                  if r.get("user_query") == user_query and r.get("last_step") != "generate_report"]
    if requested:
        candidates = [r for r in candidates if r["run_id"] == requested]
        if not candidates:
            return JSONResponse({"error": "找不到匹配的可恢复任务"}, status_code=404)
    if len(candidates) > 1:
        return JSONResponse({"error": "请选择要恢复的运行编号", "runs": candidates}, status_code=409)
    run_id = candidates[0]["run_id"] if candidates else None
    if run_id and any(t["run_id"] == run_id and t["status"] == "running" for t in _tasks.values()):
        return JSONResponse({"error": "此任务正在运行"}, status_code=409)
    ckpt = CheckpointManager(run_id)
    task_id = f"task_{uuid.uuid4().hex}"
    msg_queue: queue.Queue = queue.Queue()

    _tasks[task_id] = {
        "queue": msg_queue,
        "run_id": ckpt.run_id,
        "result": None,
        "status": "running",
    }

    asyncio.create_task(_run_workflow(task_id, user_query, msg_queue))

    return JSONResponse({"task_id": task_id, "run_id": ckpt.run_id})


@app.get("/api/stream/{task_id}")
async def stream(task_id: str):
    if task_id not in _tasks:
        return JSONResponse({"error": "task not found"}, status_code=404)
    return StreamingResponse(_sse_generator(task_id), media_type="text/event-stream")


@app.get("/api/status/{task_id}")
async def status(task_id: str):
    if task_id not in _tasks:
        return JSONResponse({"error": "task not found"}, status_code=404)
    task = _tasks[task_id]
    resp = {"status": task["status"], "run_id": task["run_id"]}
    if task["result"] is not None:
        resp["result"] = task["result"]
    return JSONResponse(resp)


async def _sse_generator(task_id: str):
    task = _tasks[task_id]
    q = task["queue"]

    while True:
        try:
            msg = q.get_nowait()
        except queue.Empty:
            if task["status"] != "running":
                if task["result"]:
                    yield _sse_data("result", task["result"])
                yield _sse_data("done", {"status": task["status"]})
                return
            await asyncio.sleep(0.1)
            continue
        yield _sse_data("log", msg)


def _sse_data(event: str, data) -> str:
    payload = (
        json.dumps(data, ensure_ascii=False)
        if isinstance(data, (dict, list))
        else json.dumps({"text": str(data)}, ensure_ascii=False)
    )
    return f"event: {event}\ndata: {payload}\n\n"


def _send_agent_result(msg_queue: queue.Queue, step_id: str, title: str, markdown: str):
    """向 SSE 队列推送智能体的 markdown 中间结果"""
    if not markdown:
        print(f"⚠️ [server] _send_agent_result: '{title}' (step={step_id}) 内容为空，跳过渲染")
        return
    msg_queue.put({
        "type": "agent_result",
        "step_id": step_id,
        "title": title,
        "markdown": markdown,
    })


WORKFLOW_STEPS = [(step_id, *STEP_LABELS[step_id])
                  for step_id in ordered_step_ids() if step_id in STEP_LABELS]


async def _run_workflow(task_id: str, user_query: str, msg_queue: queue.Queue):
    task = _tasks[task_id]
    cancel_event = asyncio.Event()
    _cancel_events[task_id] = cancel_event

    async def _check_cancelled():
        if cancel_event.is_set():
            raise InterruptedError("\u7528\u6237\u53d6\u6d88")

    with langsmith.trace(
        name="urban_planning_analysis",
        run_type="chain",
        metadata={
            "user_query": user_query,
            "task_id": task_id,
            "entry_point": "web",
        },
        tags=["urban-planning", "web"],
    ):
        await _run_workflow_inner(task_id, user_query, msg_queue, task, cancel_event, _check_cancelled)


async def _run_workflow_inner(task_id, user_query, msg_queue, task, cancel_event, _check_cancelled):
    try:
        msg_queue.put({"type": "status", "agent": "system",
                       "text": f"\U0001f680 \u7cfb\u7edf\u542f\u52a8\uff0c\u5f00\u59cb\u5206\u6790: {user_query}"})
        msg_queue.put({"type": "steps", "steps": [
            {"id": s[0], "label": s[1], "desc": s[2], "status": "pending"}
            for s in WORKFLOW_STEPS
        ]})

        from agents.scenario_agent import scenario_deconstruction_agent
        from agents.case_query_agent import case_query_agent
        from agents.gap_analysis_agent import gap_analysis_agent
        from agents.evaluation_agent import evaluation_agent
        from agents.feedback import feedback_loop
        from agents.report_generator import generate_final_report
        from router import should_continue
        from checkpoint import CheckpointManager

        completed_steps: set = set()

        def _fresh_state():
            return {
                "user_query": user_query,
                "target_city": "\u9999\u6e2f",
                "local_context": {},
                "core_problems": [],
                "rewritten_problems": [],
                "case_results": {},
                "gap_analysis": {},
                "adaptation_plan": "",
                "evaluation_scores": {},
                "feedback": "",
                "iteration_count": 0,
                "final_report": "",
                "is_complete": False,
            }

        ckpt = CheckpointManager(task["run_id"])
        _, saved_state = ckpt.load_latest()
        if saved_state:
            if saved_state.get("user_query") != user_query:
                raise ValueError("断点中的问题与请求不一致")
            state = saved_state
            completed_steps = set(ckpt.get_completed_steps())
            msg_queue.put({"type": "status", "agent": "system",
                           "text": f"从断点恢复 run_id={ckpt.run_id}，跳过: {sorted(completed_steps)}"})
        else:
            state = _fresh_state()

        msg_queue.put({"type": "status", "agent": "system",
                       "text": f"\U0001f4c1 Run ID: {ckpt.run_id}"})

        from workflow import build_workflow

        async def step_runner(step_id, fn, current):
            await _check_cancelled()
            try:
                return await _run_step_async(
                    task_id, msg_queue, step_id, lambda: fn(current), cancel_event)
            except Exception:
                task.setdefault("step", step_id)
                raise

        state = await build_workflow(ckpt, step_runner=step_runner, completed_steps=completed_steps).ainvoke(state)
        if state.get("review_status") == "pending":
            task["status"] = "pending_review"
            task["result"] = {"adaptation_plan": state.get("adaptation_plan", ""),
                              "evaluation_scores": state.get("evaluation_scores", {})}
            msg_queue.put({"type": "status", "agent": "system", "text": "方案待人工复核"})
            return

        task["result"] = {
            "final_report":      state.get("final_report", ""),
            "core_problems":     state.get("core_problems", []),
            "matched_area":      state.get("local_context", {}).get("matched_area", ""),
            "evaluation_scores": state.get("evaluation_scores", {}),
            "adaptation_plan":   state.get("adaptation_plan", ""),
        }
        task["status"] = "done"
        msg_queue.put({"type": "status", "agent": "system", "text": "\u2705 \u5206\u6790\u5b8c\u6210\uff01"})

    except InterruptedError:
        task["status"] = "cancelled"
        msg_queue.put({"type": "status", "agent": "system", "text": "\u23f9\ufe0f \u5206\u6790\u5df2\u7ec8\u6b62"})

    except Exception as e:
        import traceback
        traceback.print_exc()
        step = task.get("step", "初始化")
        msg_queue.put({"type": "error", "agent": "system",
                       "text": f"错误: {e}（运行 {task['run_id']}，失败步骤 {step}）"})
        task["status"] = "error"
        task["result"] = {"error": str(e), "retry_step": step,
                          "resume_run_id": task["run_id"] if task.get("step") and ckpt.get_last_step() else None}

    finally:
        _cancel_events.pop(task_id, None)


async def _run_step_async(task_id: str, msg_queue: queue.Queue, step_id: str, fn, cancel_event=None, on_done=None):
    """异步执行单个步骤，通过 contextvars 路由 print 输出到 SSE 队列"""
    if cancel_event and cancel_event.is_set():
        raise InterruptedError("\u7528\u6237\u53d6\u6d88")

    msg_queue.put({"type": "step_start", "step_id": step_id})

    capture = _StreamCapture(msg_queue, step_id, cancel_event)
    token = _active_captures.set(capture)
    try:
        result = await fn()
    finally:
        _active_captures.reset(token)
        capture.flush()

    # 在 step_done 之前推送中间结果，确保前端在步骤切换前看到 markdown
    if on_done:
        on_done(result)

    msg_queue.put({"type": "step_done", "step_id": step_id})
    return result


if __name__ == "__main__":
    import uvicorn
    print("\U0001f310 \u542f\u52a8 Web \u754c\u9762: http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)
