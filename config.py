"""
配置文件 — 从 .env 加载 API Keys 和全局参数
"""

import os
from dotenv import load_dotenv

load_dotenv()  # 从 .env 文件加载环境变量

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '60'

# ========================== API Keys ==========================
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
DEEPSEEK_API_BASE = os.environ.get("DEEPSEEK_API_BASE", "https://api.deepseek.com")

GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "")

CLAUDE_API_BASE = os.environ.get("CLAUDE_API_BASE", "")
CLAUDE_API_KEY = os.environ.get("CLAUDE_API_KEY", "")

MINIMAX_API_KEY = os.environ.get("MINIMAX_API_KEY", "")
MINIMAX_API_BASE = os.environ.get("MINIMAX_API_BASE", "https://api.minimax.chat/v1")
MINIMAX_MODEL = os.environ.get("MINIMAX_MODEL", "")

QWEN_API_KEY = os.environ.get("QWEN_API_KEY", "")
QWEN_BASE_URL = os.environ.get("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")

GLM_API_KEY = os.environ.get("GLM_API_KEY", "")
GLM_BASE_URL = os.environ.get("GLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4/")

SERPER_API_KEY = os.environ.get("SERPER_API_KEY", "")

# ========================== Token 限制配置 ==========================
TOKEN_LIMITS = {
    "scenario_agent": 50000,
    "case_query_agent": 50000,
    "gap_analysis_agent": 50000,
    "evaluation_agent": 50000,
}

# ========================== 检索参数 ==========================
BM25_CANDIDATE_K = 20       # BM25 筛选保留前 N 条
FINAL_CASE_COUNT = 10      # 最终选出的案例数
HYBRID_ALPHA = 0.5         # 混合权重: alpha*BM25 + (1-alpha)*SBERT
SBERT_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

# ========================== 实验开关 ==========================
# runner.py 在运行时改写这些值；agent 必须在函数内用 config.USE_X 读取，
# 不要在模块顶层 from config import USE_X —— 那样拿到的是导入时的旧值。
#
# USE_HYBRID=False 是一个合并消融：检索退化为"仅 BM25 排序"且跳过 LLM 筛选，
# 两者一起关闭，不是两个独立开关。
USE_LOCAL_ANALYSIS = True
USE_WEB_SEARCH = True
USE_HYBRID = True
USE_DEEP_RESEARCH = True
USE_GAP_ANALYSIS = True

# ========================== 搜索参数 ==========================
SKIP_SEMANTIC_SCHOLAR = True  # 设为 True 可跳过 Semantic Scholar

SEARCH_MAX_RESULTS = 50     # 每次搜索返回的最大结果数
ACADEMIC_SEARCH_LIMIT = 50  # 学术搜索返回的最大结果数

# ========================== 文件路径 ==========================
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OUTPUT_DIR = "./output"
HONGKONG_DATA_FILE = f"{DATA_DIR}/hongkong_llm_data.xlsx"
PLANNING_KNOWLEDGE_MD = f"{DATA_DIR}/HK_Planning_Knowledge.md"
GEOJSON_PATH = f"{DATA_DIR}/hk_districts.geojson"  # 可选，地图文件


# 每次运行覆盖配置保存在上下文中，异步任务和线程之间互不影响。
from contextvars import ContextVar
from contextlib import contextmanager
from pathlib import Path

_run_settings = ContextVar("planning_run_settings", default={})
_UNSET = object()

def setting(name, default=_UNSET):
    if default is _UNSET:
        default = globals()[name]
    return _run_settings.get().get(name, default)

@contextmanager
def run_settings(values):
    token = _run_settings.set({**_run_settings.get(), **values})
    try:
        yield
    finally:
        _run_settings.reset(token)

OUTPUT_DIR = str((Path(__file__).resolve().parent / OUTPUT_DIR).resolve())
USE_LLM_SELECTION = True
