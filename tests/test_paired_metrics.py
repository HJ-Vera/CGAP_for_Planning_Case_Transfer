import pandas as pd
import pytest
from eval.metrics.pipeline import MetricsPipeline


@pytest.mark.parametrize('n', [3, 40])
def test_complete_comparisons_produce_eight_differences_each(n):
    table = pd.DataFrame([(f'Q{i}', method, f'D{d}', score)
        for i in range(n) for method, score in [('workflow', 4), ('baseline', 2)]
        for d in range(1, 9)], columns=['case', 'group', 'dimension', 'human_score'])
    pipe = MetricsPipeline()
    pipe.human_df = table.sample(frac=1, random_state=7)
    pipe.llm_df = table.rename(columns={'human_score': 'llm_score'}).sample(frac=1, random_state=8)
    diff = pipe.merge_and_compute_diff()
    assert len(diff) == n * 8
    assert set(diff['llm_diff']) == {2}
    assert set(diff['human_diff']) == {2}


def test_both_ties_use_the_same_bootstrap_population():
    from eval.metrics.bootstrap import bootstrap_agreement
    from eval.metrics.agreement import compute_agreement
    data = pd.DataFrame({'llm_diff': [0, 1], 'human_diff': [0, -1]})
    assert compute_agreement(data)['agreement_rate'] == 0.5
    boot = bootstrap_agreement(data, n_boot=1000, seed=42)
    assert 0.4 < boot['mean'] < 0.6
    assert boot['ci_lower'] <= 0.5 <= boot['ci_upper']


def test_absolute_average_icc_detects_constant_rater_offset():
    from eval.metrics.agreement import compute_icc
    data = pd.DataFrame({'llm_diff': [1, 2, 3, 4], 'human_diff': [2, 3, 4, 5]})
    # MSR=10/3, MSC=2, MSE=0，ICC(A,2)=(10/3)/(10/3+2/4)=20/23。
    assert compute_icc(data)['icc'] == pytest.approx(20 / 23)


def test_loader_preserves_real_method_identity_when_positions_are_reversed(tmp_path):
    import json
    from eval.policies.aggregation_policy import SCORE_KEY_TO_DIM
    data = {'query_id': 'Q001', 'pair_id': 'pair-1', 'batch_id': 'batch-1',
            'evaluation_unit': 'report-legacy-v1', 'rubric_version': 'version-1',
            'comparison': {'options': {'A': {'method': 'baseline'}, 'B': {'method': 'workflow'}}},
            'scores': {'A': {k: 2 for k in SCORE_KEY_TO_DIM}, 'B': {k: 4 for k in SCORE_KEY_TO_DIM}}}
    (tmp_path / 'good.json').write_text(json.dumps(data))
    (tmp_path / 'bad.json').write_text('{broken')
    p = MetricsPipeline()
    scores = p.load_llm(tmp_path)
    p.human_df = scores.rename(columns={'llm_score': 'human_score'})
    differences = p.merge_and_compute_diff()
    assert set(differences['llm_diff']) == {2}
    assert len(differences) == 8
    assert len(p.exclusions) == 1


def test_duplicate_human_scores_are_not_silently_multiplied():
    from eval.metrics.agreement import compute_diffs
    frame = pd.DataFrame([['q', 'workflow', 'D1', 4]] * 2,
                         columns=['case', 'group', 'dimension', 'human_score'])
    with pytest.raises(ValueError, match='重复'):
        compute_diffs(frame, frame.rename(columns={'human_score': 'llm_score'}))


def test_full_metrics_run_records_its_population_and_seed():
    frame = pd.DataFrame([(f'Q{i}', method, f'D{d}', max(1, min(5, score + (i % 2))))
        for i in range(4) for method, score in [('workflow', 3), ('baseline', 1)]
        for d in range(1, 9)], columns=['case', 'group', 'dimension', 'human_score'])
    p = MetricsPipeline(n_boot=12, seed=7)
    p.human_df = frame
    p.llm_df = frame.rename(columns={'human_score': 'llm_score'})
    results = p.run()
    assert results['n_comparisons'] == 4
    assert results['n_differences'] == 32
    assert results['bootstrap_agreement']['seed'] == 7
    assert results['agreement']['agreement_rate'] == 1
