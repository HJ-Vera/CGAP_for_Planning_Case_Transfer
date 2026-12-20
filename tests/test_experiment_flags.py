"""实验开关：定义在 config，agent 运行时读取，没有死开关。"""

import os
import re

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _agent_sources():
    for sub in ("agents", "plan_execute"):
        d = os.path.join(REPO, sub)
        for fn in sorted(os.listdir(d)):
            if fn.endswith(".py"):
                with open(os.path.join(d, fn), encoding="utf-8") as f:
                    yield f"{sub}/{fn}", f.read()


def test_config_exposes_experiment_flags_enabled_by_default():
    import config

    for name in (
        "USE_LOCAL_ANALYSIS",
        "USE_WEB_SEARCH",
        "USE_HYBRID",
        "USE_DEEP_RESEARCH",
        "USE_GAP_ANALYSIS",
    ):
        assert getattr(config, name) is True, name


def test_every_flag_is_read_by_some_agent_via_config():
    import config

    src = "\n".join(s for _, s in _agent_sources())
    for name in (n for n in dir(config) if n.startswith("USE_")):
        assert re.search(rf"\bconfig\.{name}\b", src), f"{name} 没有任何 agent 通过 config 读取"


def test_agents_do_not_depend_on_experiments_package():
    for path, src in _agent_sources():
        assert "experiments" not in src, f"{path} 依赖了 experiments 包"


def test_exp_flags_module_is_gone():
    assert not os.path.exists(os.path.join(REPO, "experiments", "exp_flags.py"))
