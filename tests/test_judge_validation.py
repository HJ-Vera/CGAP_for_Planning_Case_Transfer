import json
import pytest
from eval.runners.pairwise_runner import PairwiseRunner

KEYS = ['D1_precision', 'D2_scenario', 'D3_source', 'D4_timeliness',
        'D5_regulatory', 'D6_local', 'D7_transfer', 'D8_inspiration']


class Judge:
    model = "offline"
    def __init__(self, missing=False):
        self.missing = missing
        self.n = 0

    def evaluate(self, prompt, response_schema=None):
        self.n += 1
        keys = KEYS[:4] if self.n == 1 else KEYS[4:]
        scores = {side: {key: value for key in keys} for side, value in [('A', 4), ('B', 3)]}
        if self.missing and self.n > 1:
            del scores['A']['D5_regulatory']
        reasons = {side: {key[:2]: {'evidence': f'{side}证据', 'score_rationale': '依据明确'}
                          for key in keys} for side in ['A', 'B']}
        return json.dumps({'query_id': 'Q001', 'scores': scores, 'reasoning_chain': reasons,
                           'overall_preference': 'A'})


def test_missing_regulatory_score_is_invalid_instead_of_becoming_zero():
    with pytest.raises(ValueError, match='D5'):
        PairwiseRunner(Judge(missing=True), verbose=False).run('Q001', 'q', 'A报告', 'B报告')


def test_complete_split_scores_have_no_false_validation_errors():
    result = PairwiseRunner(Judge(), verbose=False).run('Q001', 'q', 'A报告', 'B报告')
    assert result['overall_preference'] == 'A'
    assert result['scores']['A']['total'] == 32
    assert all(not record['errors'] for record in result['judge_records'])


@pytest.mark.parametrize('value', [True, 0, 6, '4'])
def test_score_contract_rejects_non_integer_or_out_of_range(value):
    from eval.parser.pairwise_parser import PairwiseParser
    raw = json.dumps({'query_id': 'Q001', 'scores': {'A': {'D5_regulatory': value},
        'B': {'D5_regulatory': 3}}, 'reasoning_chain': {}, 'overall_preference': 'A'})
    assert PairwiseParser().parse(raw, dimensions=['D5_regulatory'])['errors']


def test_swapped_evidence_blocks_preference(capsys):
    a = (" ".join(f"Alpine{i}" for i in range(25)) + " ") * 3
    b = (" ".join(f"Brook{i}" for i in range(25)) + " ") * 3

    class Swapped(Judge):
        def evaluate(self, *args, **kwargs):
            raw = json.loads(super().evaluate(*args, **kwargs))
            for side, evidence in [('A', b), ('B', a)]:
                for reason in raw['reasoning_chain'][side].values():
                    reason['evidence'] = evidence
            return json.dumps(raw)

    with pytest.raises(ValueError, match="混淆"):
        PairwiseRunner(Swapped()).run('Q001', 'q', a, b)
    assert "overall_preference:" not in capsys.readouterr().out


def test_blank_judge_evidence_cannot_support_preference():
    class Blank(Judge):
        def evaluate(self, *args, **kwargs):
            raw = json.loads(super().evaluate(*args, **kwargs))
            raw['reasoning_chain']['A']['D5' if self.n > 1 else 'D1']['evidence'] = '  '
            return json.dumps(raw)

    with pytest.raises(ValueError, match='缺少评分依据'):
        PairwiseRunner(Blank(), verbose=False).run('Q001', 'q', 'A报告', 'B报告')


@pytest.fixture
def batch(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from experiments import runner
    from eval import run_eval
    monkeypatch.setattr(runner, "RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(run_eval, "EXPERIMENTS_DIR", tmp_path)
    monkeypatch.setattr(run_eval, "EVAL_OUTPUT_DIR", tmp_path / "eval")
    monkeypatch.setattr(run_eval, "TEST_QUERIES", ["q"])
    for side in ("left", "right"):
        monkeypatch.setattr(runner, "get_llm", lambda **kw: SimpleNamespace(
            invoke=lambda messages: SimpleNamespace(content=f"# {side}")))
        assert runner.run_single_experiment(side, {"mode": "single_llm"}, "q", 0)["status"] == "success"

    def evaluate(judge, **kwargs):
        monkeypatch.setattr(run_eval, "get_judge", lambda *a: judge)
        return run_eval.run_pairwise_evaluation("left", "right", **kwargs)
    return evaluate


def test_veto_summary_counts_veto_without_d8_note(batch, capsys):
    class Veto(Judge):
        def evaluate(self, *args, **kwargs):
            raw = json.loads(super().evaluate(*args, **kwargs))
            if self.n > 1:
                raw['scores']['A'].update(D5_regulatory=1, D8_inspiration=2)
                raw['scores']['B']['D5_regulatory'] = 5
            return json.dumps(raw)

    record, = batch(Veto())
    assert record["veto_triggered"] and not record["d8_note"]
    assert '触发D5否决: 1 次' in capsys.readouterr().out


def test_replay_manifest_after_reorder_keeps_pair_and_verifies_method(batch, monkeypatch, tmp_path):
    from eval import run_eval
    first, = batch(Judge())
    manifest = next(tmp_path.rglob("Q001.comparison.json"))
    monkeypatch.setattr(run_eval, "TEST_QUERIES", ["other", "q"])
    second, = batch(Judge(), comparison_file=manifest)
    assert first["comparison"] == second["comparison"]
    assert first["batch_id"] != second["batch_id"]
    assert len(list(tmp_path.rglob("Q001.comparison.json"))) == 2
    pair = first["comparison"]
    pair["options"]["A"]["method"] = "wrong"
    with pytest.raises(ValueError):
        run_eval.load_comparison(pair)


def test_incomplete_report_exports_missing_problem_and_coverage(batch, tmp_path):
    class Incomplete(Judge):
        def evaluate(self, *a, **kw):
            raw = json.loads(Judge().evaluate(*a, **kw))
            case = {"problem_id": "p1", "case_id": "c", "evidence": "案例事实",
                    "scores": {f"D{i}": 3 for i in range(1, 5)}}
            raw["case_scores"] = {"A": [case, dict(case, problem_id="p2")], "B": [case]}
            return json.dumps(raw)

    assert batch(Incomplete(), problem_ids=["p1", "p2"]) == []
    rejected = json.loads(next(tmp_path.rglob("*.rejected.json")).read_text(encoding="utf-8"))
    assert rejected["report_coverage"]["A"]["coverage"] == 1
    assert rejected["report_coverage"]["B"]["coverage"] == 0.5
    assert rejected["report_coverage"]["B"]["missing_problems"] == ["p2"]
    assert "overall_preference" not in rejected


def test_same_reports_share_pair_id_across_rating_batches(batch):
    first, = batch(Judge())
    second, = batch(Judge())
    assert first["pair_id"] == second["pair_id"]
    assert first["batch_id"] != second["batch_id"]


def test_policy_replay_uses_saved_scores_without_another_judge(batch, tmp_path):
    from eval import run_eval
    judge = Judge()
    original, = batch(judge)
    source = next(tmp_path.rglob("Q001_OPTION*.json"))
    before = source.read_bytes()
    path = run_eval.recompute_policy(source)
    decision = json.loads(path.read_text(encoding="utf-8"))
    assert path != source and source.read_bytes() == before
    assert judge.n == 2
    assert decision["batch_id"] == original["batch_id"]
    assert decision["pair_id"] == original["pair_id"]
    assert decision["overall_preference"] == "A"
    assert decision["policy_version"] and "scores" not in decision
    del original["scores"]["A"]["D5_regulatory"]
    source.write_text(json.dumps(original), encoding="utf-8")
    with pytest.raises(ValueError):
        run_eval.recompute_policy(source)


def test_default_judge_compares_whole_reports_without_inventing_case_weights():
    class ReportJudge(Judge):
        def evaluate(self, prompt, response_schema=None):
            assert "两份完整规划报告" in prompt
            assert "两个来自香港以外地区的参考案例" not in prompt
            assert "case_scores" not in prompt
            assert ("综合全部案例证据" if self.n == 0 else "整份本地化方案") in prompt
            return super().evaluate(prompt, response_schema)

    PairwiseRunner(ReportJudge(), verbose=False).run("Q001", "q", "A报告", "B报告")
