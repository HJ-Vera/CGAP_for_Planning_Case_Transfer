"""冒烟：所有核心模块都能导入。任何一个 agent 文件有语法/缩进/导入错误，这里先红。"""

import importlib

import pytest

MODULES = [
    "state", "config", "workflow", "server",
    "agents.scenario_agent", "agents.case_query_agent", "agents.gap_analysis_agent",
    "agents.evaluation_agent", "agents.feedback", "agents.report_generator",
    "plan_execute.sub_agents", "plan_execute.plan_agent", "plan_execute.pe_workflow", "plan_execute.pe_report",
    "tools.retrieval", "tools.data_loader", "tools.web_fetcher", "tools.deep_research",
    "services.fetch_service", "services.llm_service", "services.search_service",
    "experiments.runner",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    importlib.import_module(name)
