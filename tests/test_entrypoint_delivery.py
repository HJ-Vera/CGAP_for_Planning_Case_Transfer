"""用真实检查点、工作流与 HTTP 入口验证交付，模型响应为离线替身。"""
import asyncio
from types import SimpleNamespace
import pytest


@pytest.mark.parametrize('entrypoint', ['cli', 'web'])
@pytest.mark.parametrize('failure', [False, True])
def test_resumed_entrypoints_deliver_success_or_report_error(monkeypatch, tmp_path, entrypoint, failure):
    import checkpoint
    import config
    from agents import report_generator
    from pipeline import case_query_step_ids
    monkeypatch.setattr(checkpoint, 'CHECKPOINT_DIR', str(tmp_path / 'checkpoints'))
    monkeypatch.setattr(report_generator, 'OUTPUT_DIR', str(tmp_path))
    monkeypatch.setattr(config, 'OUTPUT_DIR', str(tmp_path))
    ckpt = checkpoint.CheckpointManager('entrypoint')
    state = {'user_query': '入口恢复测试', 'target_city': '香港', 'local_context': {},
             'core_problems': ['住房', '交通', '社区'], 'rewritten_problems': [],
             'case_results': {}, 'gap_analysis': {}, 'adaptation_plan': '规划方案',
             'evaluation_scores': {}, 'iteration_count': 0, 'is_complete': True, 'final_report': ''}
    for step in ['scenario_deconstruction', *case_query_step_ids(), 'gap_analysis', 'evaluation']:
        ckpt.save(state, step)

    class Model:
        async def ainvoke(self, messages):
            if failure:
                raise RuntimeError('controlled endpoint failure')
            return SimpleNamespace(content='# 已恢复的规划报告\n案例依据明确。')

    monkeypatch.setattr(report_generator, 'get_llm', lambda **kw: Model())
    if entrypoint == 'cli':
        from main import main
        result = asyncio.run(main(state['user_query'], resume_run_id=ckpt.run_id))
        if failure:
            assert result is None
        else:
            assert '已恢复' in result['final_report']
    else:
        from fastapi.testclient import TestClient
        from server import app
        with TestClient(app) as client:
            started = client.post('/api/run', json={'query': state['user_query']}).json()
            events = client.get('/api/stream/' + started['task_id']).text
            status = client.get('/api/status/' + started['task_id']).json()
        assert status['status'] == ('error' if failure else 'done')
        assert 'event: done' in events
        if not failure:
            assert '已恢复' in status['result']['final_report']
