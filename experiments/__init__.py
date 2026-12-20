"""实验包：实验组定义、运行器、结果分析。产物目录的唯一归属在 RESULTS_DIR。"""

import os

import config

# 所有实验产物写到 <OUTPUT_DIR>/experiments/<exp_name>/query_N_<query>/，
# runner（写方）、run_eval（评审读方）、analyze_results（统计读方）都从这里取。
RESULTS_DIR = os.path.join(config.OUTPUT_DIR, "experiments")
