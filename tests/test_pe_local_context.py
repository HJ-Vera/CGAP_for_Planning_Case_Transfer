"""PE 模式的本地数据分析任务必须按 LocalContext 的 schema 写 state。"""

def test_pe_local_data_task_writes_data_analysis_key(monkeypatch, tmp_path):
    import pandas as pd
    import plan_execute.sub_agents as sa

    df = pd.DataFrame({"DCCA": ["A", "B", "C"], "pop": [1.0, 2.0, 3.0]})
    monkeypatch.setattr(sa, "load_hongkong_data", lambda _path: df)
    monkeypatch.setattr(sa, "analyze_regional_data", lambda *_a, **_k: "聚类分析结果")
    monkeypatch.setattr(sa, "load_prompt", lambda *_a, **_k: "prompt")
    monkeypatch.setattr(sa, "OUTPUT_DIR", str(tmp_path))

    class _Resp:
        content = "深水埗"

    class _FakeLLM:
        def invoke(self, _msgs):
            return _Resp()

    monkeypatch.setattr(sa, "get_llm", lambda **_k: _FakeLLM())

    state = {"user_query": "深水埗城市更新案例", "target_city": "香港"}
    sa._exec_analyze_local_data(state, task=None)

    ctx = state["local_context"]
    assert ctx["data_analysis"] == "聚类分析结果"
    assert "analysis_text" not in ctx
