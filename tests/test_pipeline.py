"""流水线序列：步骤、并行分组、评审循环、合并规则只在 pipeline.py / state.py 定义，三处驱动都读它。"""

import os

from pipeline import (
    CASE_QUERY_COUNT, MAX_REVIEW_ITERATIONS, STAGES, STEP_LABELS,
    case_query_step_ids, ordered_step_ids, edges,
)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _src(rel):
    with open(os.path.join(REPO, rel), encoding="utf-8") as f:
        return f.read()


def test_case_query_step_ids_follow_parallel_count():
    assert case_query_step_ids() == ["case_query_1", "case_query_2", "case_query_3"]
    assert len(case_query_step_ids()) == CASE_QUERY_COUNT


def test_ordered_step_ids_follow_execution_order():
    assert ordered_step_ids() == [
        "scenario_deconstruction",
        "case_query_1", "case_query_2", "case_query_3",
        "gap_analysis",
        "evaluation", "feedback_loop",
        "generate_report",
    ]


def test_fixed_edges_fan_out_fan_in_and_review_loop_back():
    assert set(edges()) == {
        ("scenario_deconstruction", "case_query_1"),
        ("scenario_deconstruction", "case_query_2"),
        ("scenario_deconstruction", "case_query_3"),
        ("case_query_1", "gap_analysis"),
        ("case_query_2", "gap_analysis"),
        ("case_query_3", "gap_analysis"),
        ("gap_analysis", "evaluation"),
        ("feedback_loop", "case_query_1"),
        ("feedback_loop", "case_query_2"),
        ("feedback_loop", "case_query_3"),
    }


def test_exactly_one_review_stage():
    review = [s for s in STAGES if s.review]
    assert len(review) == 1
    assert review[0].members == ("evaluation", "feedback_loop")


def test_router_stops_review_after_max_iterations():
    from router import should_continue

    assert should_continue({"iteration_count": MAX_REVIEW_ITERATIONS}) == "review_pending"
    assert should_continue({"iteration_count": MAX_REVIEW_ITERATIONS - 1}) == "feedback_loop"


def test_langgraph_build_follows_the_table():
    from workflow import build_workflow

    g = build_workflow().get_graph()
    graph_edges = {(e.source, e.target) for e in g.edges
                   if not e.source.startswith("__") and not e.target.startswith("__")}

    assert set(edges()) <= graph_edges
    assert ("evaluation", "generate_report") in graph_edges
    assert ("evaluation", "feedback_loop") in graph_edges
    assert ("feedback_loop", "generate_report") not in graph_edges


def test_ui_labels_cover_every_visible_step():
    visible = {s for s in ordered_step_ids() if s != "feedback_loop"}
    assert set(STEP_LABELS) == visible
    assert all(len(v) == 2 and all(v) for v in STEP_LABELS.values())


def test_case_result_merge_rule_is_shared():
    from state import merge_case_results

    assert merge_case_results({"problem_1": [1]}, {"problem_2": [2]}) == {"problem_1": [1], "problem_2": [2]}
    assert merge_case_results({"problem_1": [1]}, {"problem_1": [9]}) == {"problem_1": [9]}


def test_drivers_read_loop_bound_and_ids_from_pipeline():
    for rel in ("main.py", "server.py", "router.py", "agents/evaluation_agent.py"):
        src = _src(rel)
        assert "from pipeline import" in src, rel
        assert "MAX_REVIEW_ITERATIONS" in src, rel
    for rel in ("main.py", "server.py"):
        src = _src(rel)
        assert "range(3)" not in src, rel
        assert "merge_case_results" in src, rel
