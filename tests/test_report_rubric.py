import pytest


def test_case_count_does_not_change_equal_problem_weight():
    from eval.policies.report_rubric import aggregate_cases
    rows = []
    for problem, values in [('p1', [5]), ('p2', [3, 3]), ('p3', [1, 1, 1])]:
        for i, value in enumerate(values):
            rows.append({'case_id': f'{problem}-{i}', 'problem_id': problem, 'evidence': '明确案例证据',
                         'scores': {f'D{d}': value for d in range(1, 5)}})
    result = aggregate_cases(rows, ['p1', 'p2', 'p3'])
    assert result['scores'] == {'D1': 3, 'D2': 3, 'D3': 3, 'D4': 3}
    assert result['coverage'] == 1
    assert result['missing_problems'] == []
    incomplete = aggregate_cases(rows[:1], ['p1', 'p2', 'p3'])
    assert incomplete['scores'] is None
    assert incomplete['missing_problems'] == ['p2', 'p3']


def test_full_report_comparison_uses_declared_problem_weights():
    import json
    from eval.runners.pairwise_runner import PairwiseRunner
    keys = ['D1_precision', 'D2_scenario', 'D3_source', 'D4_timeliness',
            'D5_regulatory', 'D6_local', 'D7_transfer', 'D8_inspiration']
    class Judge:
        model = 'offline'
        n = 0
        def evaluate(self, prompt, response_schema=None):
            self.n += 1
            assert "两份完整规划报告" in prompt
            assert "评审对象是**外部（非港）案例**" not in prompt
            assert "p3" in prompt
            if self.n == 1:
                assert "case_scores" in prompt and "问题间等权" in prompt
            else:
                assert "整份本地化方案" in prompt and "case_scores" not in prompt
            dims = keys[:4] if self.n == 1 else keys[4:]
            data = {'query_id': 'Q001', 'overall_preference': 'A',
                'scores': {s: {k: 4 for k in dims} for s in ['A', 'B']},
                'reasoning_chain': {s: {k[:2]: {'evidence': '报告证据', 'score_rationale': '理由'}
                                       for k in dims} for s in ['A', 'B']}}
            if self.n == 1:
                rows = [{'problem_id': p, 'case_id': str(i), 'evidence': '案例事实',
                         'scores': {f'D{d}': v for d in range(1, 5)}}
                        for p, values in [('p1', [5]), ('p2', [3, 3]), ('p3', [1, 1, 1])]
                        for i, v in enumerate(values)]
                data['case_scores'] = {'A': rows, 'B': rows}
            return json.dumps(data)
    result = PairwiseRunner(Judge(), verbose=False).run('Q001', 'q', 'A报告', 'B报告',
                                                       problem_ids=['p1', 'p2', 'p3'])
    assert result['scores']['A']['D1_precision'] == 3
    assert result['report_coverage']['A']['coverage'] == 1
    assert result['evaluation_unit'] == 'report-problem-equal-v2'
