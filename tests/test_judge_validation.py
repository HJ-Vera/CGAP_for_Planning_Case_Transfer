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
