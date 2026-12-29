# CGAP 运行与评估说明

第 13–20 分支使用离线模型响应、真实工作流、HTTP 入口、临时目录及合成评分验证。历史报告和原始评分不被改写。

## 运行和恢复

命令行与网页共享同一固定工作流。评审退回后重新检索、差异分析再评审。评分格式错误最多重试三次，三轮内容评审仍未通过的方案标为 `pending_review`，不交付正式报告。

```powershell
python main.py --query "深水埗城市更新案例研究"
python main.py --resume <run_id>
python server.py
```

检查点保存同一轮的情境、合并案例、已完成节点。旧断点若只包含分支增量，则从情境阶段重新执行，防止误跳步骤。

## 实验隔离

每次实验在 `output/experiments/<组>/<查询>/runs/<run_id>/` 保留正文、配置快照和中间产物。查询目录的元数据只指向最近一次尝试，失败或运行中的记录不会被评估入口当作成功。已完成报告的指纹用于检测正文变化。

```powershell
python -m experiments.runner --exp workflow_full --query-index 12
python -m experiments.runner --exp ablation_bm25_only --query-index 12
```

`ablation_bm25_only` 仅关闭语义混合排序，保留模型筛选和深度研究。原组合消融保留原名与配置。

## 离线评估

```powershell
python -m eval.run_eval --exp-a workflow_full --exp-b baseline_single_llm --query-index 12
```

每批评分独立存放，比较清单记录两侧运行编号、正文指纹和方法身份。评委读取匿名文本。评分记录同时保存原始响应、验证错误、模型偏好、程序偏好和规则版本。未知身份、缺失或越界的评分不会参与排名。

旧报告缺少指纹时，先人工确认来源，再使用 `--allow-legacy-reports` 显式读取。该选项不补造身份或修改原始内容。

新版多案例报告量表需给同一对报告指定固定问题清单，例如 UTF-8 JSON 文件中保存 `["住房更新", "社区参与", "交通接驳"]`。

```powershell
python -m eval.run_eval --exp-a workflow_full --exp-b baseline_single_llm --query-index 12 --problems-file problems.json
```

新量表逐案例评价 D1–D4，在每个问题内取平均，再对问题等权平均。D5–D8 依据整份适配方案评分。缺少任何核心问题时暂停综合排名。新量表独立标记为 `report-problem-equal-v2`，尚需真实规划样本试评。

## 人机统计

人工 Excel 表需包含 `pair_id`、`method`、`dimension`、`human_score`、`rubric_version`、`batch_id`。后两个字段必须与选定的模型评分批次一致。`rubric_version` 使用加载器输出的“评价单位:量表指纹”。可用 `MetricsPipeline.load_llm()` 获取待人工评分的身份清单，只复制身份列，人工分数独立填写。

```powershell
python -m eval.metrics.pipeline --human human.xlsx --eval-dir eval/eval_output/<比较组>/<批次> --target-method workflow_full --control-method baseline_single_llm --n-boot 10000 --seed 42
```

统计固定为目标方法减对照方法，双方平局计为方向一致。重采样保留同一次比较的八维关系，同一查询重复出现时按查询分组抽样。结果记录纳入和排除清单、比较数、分差数、次数与种子。3 组完整比较应有 24 个分差，40 组应有 320 个。

历史数据需要明确声明匿名位置对应的方法，才可使用统计入口的 `--allow-legacy`。名称不同的样本不会按字母顺序自动配对。

ICC(A,k) 使用平衡两评委的 ANOVA 公式，已核对 [Pingouin 源码](https://github.com/raphaelvallat/pingouin/blob/main/src/pingouin/reliability.py)，并通过已知偏移样例验证。计算不再依赖本机是否安装 Pingouin。常量数据无法估计的相关性保留为未定义，不能解释成可靠性证据。

## 仍需真实数据完成的验证

历史人工评分原表尚未找回。报告缺失、格式异常和图表差异需按原始记录追溯，不能用本次代码测试宣称论文结果已复现。真实模型、搜索和地图效果也尚未进行付费联调。

## 验收修复后的使用方式

同名未完成任务超过一个时，网页显示带运行编号、时间和上次步骤的选择按钮。调用 `POST /api/run` 时可传 `{"query":"原始问题","run_id":"所选编号"}`。存在歧义时返回 409 和候选列表，指定编号与查询不符时返回 404。若只有一个可恢复任务，仍自动续跑。三轮退回的草稿在网页展示，实验保存为 `pending_review`，不送评。

命令行生成失败返回 1。实验命令只在所选任务全部成功交付时返回 0，单次运行的输出包含编号和状态。实验元数据中的 `code_version` 是生成代码和提示模板的内容指纹，`data_version` 按文件记录本地工作簿、规划资料和地图指纹。未找到的文件记为 null。并发尝试由启动顺序决定查询目录的最新记录，历史正文仍在对应运行目录。

### 重新评分与离线重判

查询换序、改名后，请指定原比较清单。清单引用原报告的绝对路径，需保留原报告和同目录的运行记录。以下命令将调用评委，保留原比较编号并创建新批次。多案例试评仍须提供原问题清单 `--problems-file problems.json`。

```powershell
python -m eval.run_eval --comparison-file "原批次目录/Q001.comparison.json"
```

只调整偏好规则时使用已保存的完整评分 JSON。该命令通过原始响应重新验证提示词和分数，不请求模型。它会在原评分旁新建 `decision-*.json`，记录原判、当前规则判定及来源指纹。统计入口忽略此类文件，避免重复计算。提示词、量表或报告已改变时不能复用原判据。

```powershell
python -m eval.run_eval --recompute-policy "原批次目录/Q001_OPTION_A_workflow_full_VS_OPTION_B_baseline_single_llm.json"
```

内容核验发现证据混淆时停止判胜，保留原始响应和排除原因供人工复核。该检查基于可区分关键词，不能保证识别所有语义错配。多案例覆盖不足时在拒绝文件的 `report_coverage` 中检查缺失侧与问题。统计时选择具体评分批次，同一对样本的八维分数来自同一批次。`included` 记录分差、批次和版本，`exclusions` 保留拒绝原因。全部排除时只返回零样本和原因，不计算一致性。
