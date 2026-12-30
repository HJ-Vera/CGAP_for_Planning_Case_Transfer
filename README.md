# CGAP · 城市规划案例迁移

**Contextual Gap Analysis for Planning（CGAP）** 是一个基于 LangGraph 的多智能体规划分析系统。它从香港的规划问题出发，检索其他城市的案例，分析这些做法依赖哪些条件，再根据本地差异提出调整建议。

[观看演示](https://www.bilibili.com/video/BV1Pg546HEGz/) · [阅读深水埗报告](https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/Sham%20Shui%20Po/index.html) · [快速开始](#快速开始) · [实验与评估](#实验与评估) · [研究结果](#研究结果)

## 从深水埗的一道规划题开始

> 如果居民只能在重建方案成形后发表意见，把咨询平台搬到线上，能让他们更早参与决策吗？

在[深水埗城市更新报告](https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/Sham%20Shui%20Po/index.html#cases)中，广州的社区更新案例展示了社区规划师如何协助居民及早参与。南非伊丽莎白港的案例则提醒我们，听证会开得多，参与者也可能集中在少数组织中。

回到深水埗，CGAP 将两地经验转化为三个需要核对的条件。居民能否在方案构思阶段加入讨论？独居长者和新移民能否表达意见？谁来说明建议是否获采纳？

示例报告建议在分区论坛中为新移民和独居长者预留席位，提供多语言和线下参与渠道，并在 30 日内书面回应意见。这些[规划建议](https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/Sham%20Shui%20Po/index.html#adaptation)仍需核实制度依据、资源需求和执行责任。

**案例迁移的关键，是解释本地条件如何改变原来的做法。**

<details>
<summary>观看演示与浏览四份中英文示例报告</summary>

[![CGAP 视频演示封面，点击前往哔哩哔哩](images/CGAP-封面.jpg)](https://www.bilibili.com/video/BV1Pg546HEGz/)

| 规划场景 | 中文报告 | English |
| --- | --- | --- |
| 深水埗 | [旧区有机更新](https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/Sham%20Shui%20Po/index.html) | [Sham Shui Po](https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/Sham%20Shui%20Po/index_en.html) |
| 葵青 | [地区规划建议](https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/Kwai%20Tsing/kwai_tsing_index.html) | [Kwai Tsing](https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/Kwai%20Tsing/kwai_tsing_index_en.html) |
| 新田 | [科技城发展规划](https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/San%20Tin/san_tin_index.html) | [San Tin](https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/San%20Tin/san_tin_index_en.html) |
| 流浮山 | [地区规划建议](https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/Lau%20Fau%20Shan/query_19_workflow.html) | [Lau Fau Shan](https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/Lau%20Fau%20Shan/query_19_workflow_en.html) |

也可以直接打开仓库 [example_output/](example_output/) 中的 HTML 文件。

</details>

## 工作流

![CGAP 工作流。情境建模后并行检索案例，对照前提差异，评审通过后交付报告，退回后重新检索。](images/CGAP_Workflow.png)

固定工作流将一次查询拆成三个核心问题，分别检索案例。每个阶段把下一步需要的材料写入 [AgentState](state.py)，保留问题与案例的对应关系。

| 推理阶段 | 系统做什么 | 留下哪些可检查的材料 |
| --- | --- | --- |
| 情境建模 | 结合香港区域数据、规划资料和公众意见，识别矛盾并改写检索词 | 本地情境、核心问题、检索词 |
| 案例检索 | 并行搜索中英文网页与学术资料，用 RRF 融合 BM25 和 Sentence-BERT 排名，再筛选案例、补查缺项 | 来源、城市、时间、问题、做法、成效、前提与局限 |
| 前提差异分析 | 逐问题对照外地做法与本地条件，找出需要补足的前提和替代路径 | 分问题的差异分析、综合适配方案 |

**评审决定是否返工。** 内部评审检查问题匹配、信息完整、逻辑连贯和实施可行性。评分格式异常时，只重试评审。方案未通过时，保留本地情境，改写检索词，重新检索并分析。三轮仍未通过的草稿进入 `pending_review`，供人工复核。

**断点记录本轮已完成的工作。** 例如，第 3、1 个问题先完成，第 2 个问题中断。恢复时只补跑第 2 路，并按问题编号合并三路结果。若方案已被退回，下一轮使用改写后的检索词。

## 快速开始

只想看成果，可以先打开[示例报告](example_output/)。要运行代码，请从仓库根目录执行以下命令。这里以 Windows PowerShell 为例。

### 1. 准备环境

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

在仓库根目录新建本地 `.env` 文件。默认工作流使用 DeepSeek 调用语言模型，使用 Serper 搜索网页。

```dotenv
DEEPSEEK_API_KEY=替换为你的密钥
SERPER_API_KEY=替换为你的密钥
```

仓库已包含[香港区域数据、规划资料和地图](data/)。首次使用混合检索需要加载 Sentence-BERT，可先运行 `python download.py` 下载到 `models/`。完整分析和模型评估会访问外部服务，可能产生费用。

### 2. 运行一次分析

```powershell
python main.py --query "深水埗城市更新案例研究"
```

命令行会打印本次运行的 `Run ID`。正常完成后，在 `output/` 查看 `final_report_*.md` 和案例附录。中断后，先用 `python main.py --list-runs` 查看记录，再用 `python main.py --resume <run_id>` 指定要继续的任务。

也可以运行 `python server.py`，在本机打开 [http://localhost:8000](http://localhost:8000)。网页和命令行共用固定工作流。同名问题有多个未完成任务时，网页会列出运行编号供选择。

### 3. 离线检查

安装项目依赖后，可以直接运行测试，无需先生成报告或配置付费模型密钥。提交 `4cec764` 在 Python 3.14 环境下通过了 156 项测试，运行时有 3 条依赖警告。

```powershell
python -m pip install pytest
python -m pytest -q
```

## 实验与评估

回到深水埗的例子，找到居民参与旧区更新的先例后，还要回答一个本地问题。怎样才能让独居长者和新移民在方案成形前就参与讨论？

研究由此追问，**当模型都能查阅外地案例时，逐项对照案例的实施前提与香港的本地条件，能否带来更有用的建议？**

### 如何比较三种方法？

针对同一个香港规划问题，研究将 CGAP 生成的报告分别与两种方法的报告配对。

| 方法 | 如何形成规划建议 |
| --- | --- |
| 单模型直接生成 | 模型只接收原始问题，依据已有知识直接撰写报告。 |
| Plan-and-Execute | 智能体自主拆解任务、调用工具并按需调整计划。可用的检索工具和信息来源与 CGAP 相同。 |
| CGAP | 先梳理本地约束，再检索外地案例、还原其实施前提，逐项对照差异后提出调整建议。 |

第一组比较考察引入外部证据和结构化分析的整体效果。第二组比较中，双方能使用相同的工具，区别在于如何组织和使用证据。研究还设计了三组消融实验，每次移除一个核心环节，观察报告质量如何变化。

### 如何判断一个案例值得借鉴？

研究从香港政府部门及立法文件记载的 **21 个真实规划案例**中提取核心争议、政策约束、审批决定及其理由，据此建立八维量表。

| 评估问题 | 评分维度 | 判断依据 |
| --- | --- | --- |
| 案例是否可比？ | D1 检索精准度、D2 空间相似性 | 两地面对的规划问题是否相近？开发密度、用地和地形是否可比？ |
| 证据是否可靠？ | D3 来源可靠性、D4 时效性 | 做法和成效有何出处？当时的政策条件今天是否仍然成立？ |
| 是否适合香港？ | D5 法规兼容性、D6 本地情境契合度 | 现行制度允许怎样调整？方案是否回应了本地特有的约束？ |
| 有何实践价值？ | D7 实施可行性、D8 启发价值 | 土地权属、审批和基建时序能否配合？案例有何新意？ |

模型评委同时阅读原始问题、背景资料和两份匿名报告，按同一量表逐维评分并说明理由。具有城市规划背景的研究者独立评分。研究逐维计算 CGAP 与对照方法的分差，用分差的正负判断双方是否选中同一份报告，再看双方对差距大小的判断是否一致。

## 研究结果

### 两组对照中，CGAP 的优势体现在哪里？

在两组配对评估中，CGAP 的八项平均分均高于对应的对照方法。**与直接生成相比，差距最大的是本地情境契合度（D6）**，CGAP 得到 4.7 分，直接生成得到 1.8 分。直接生成的报告常能提出方向合理的建议，却较少说明香港的土地制度、法定规划程序或基建时序会怎样改变这些做法。

**与 Plan-and-Execute 相比，差距最大的是启发价值（D8）**，两者分别得到 4.1 分和 2.7 分。双方都能查阅外部资料，CGAP 进一步梳理外地做法依赖的条件，因而更容易指出哪些机制值得引入香港、哪些环节需要调整。

![两组配对评估的八维平均分。左图对比 CGAP 与直接生成，右图对比 CGAP 与 Plan-and-Execute。](images/pre_result.png)

### 哪些环节影响本地适配？

三组消融实验中，**本地情境契合度（D6）都是降幅最大的一项**。其中，省略情境建模的影响最明显，连检索到的案例也更容易偏离原问题。

| 相对完整流程的改动 | D6 平均分变化 | 其他受影响的维度 |
| --- | --- | --- |
| 省略情境建模，直接用原始问题检索 | 下降 **1.1** 分 | 检索精准度下降 0.4 分 |
| 将混合检索替换为 BM25 关键词检索 | 下降 **0.8** 分 | 启发价值下降 0.7 分 |
| 省略前提差异分析 | 下降 **0.8** 分 | 法规兼容性下降 0.6 分，来源可靠性下降 0.3 分 |

情境建模决定要寻找什么样的先例，混合检索拓宽可供比较的案例来源，前提差异分析则解释这些做法在香港需要怎样调整。即使找到了来源可靠的案例，仍要判断支撑它的制度和实施条件能否在本地成立。

### 模型和人工能否选出同一份报告？

研究者和模型分别对 **40 组报告**的 8 个维度打分。在这 320 次配对判断中，模型与人工的偏好方向一致率为 **74.4%**。双方对分差的排序呈中等相关（Spearman ρ = 0.424）。

![人机评分的一致性。表中列出分差的秩相关、偏好方向一致率、组内相关系数及其 95% 置信区间。](images/Aggregate%20Agreement%20between%20LLM%20and%20Human%20Evaluation.jpg)

以来源可靠性（D3）为例，双方对分差的排序较为一致（ρ = 0.783）。到了本地情境契合度（D6），双方有 **85.71%** 的判断倾向同一份报告，分差排序的相关性却很弱（ρ = 0.133）。因此，模型评分适合用来初筛报告。至于一项建议在多大程度上回应了本地约束，仍需规划专业人员结合具体情境判断。

## 源码导航

| 入口 | 用途 |
| --- | --- |
| [main.py](main.py) · [workflow.py](workflow.py) · [pipeline.py](pipeline.py) | 固定工作流、并行节点与反馈路由 |
| [main_pe.py](main_pe.py) · [plan_execute/](plan_execute/) | Plan-and-Execute 对照方法，使用独立的 `PlanExecuteState` |
| [agents/](agents/) · [prompts/](prompts/) | 规划推理阶段与提示模板 |
| [services/](services/) · [tools/](tools/) | 模型调用、搜索、网页抓取、混合检索与数据分析 |
| [experiments/](experiments/) · [eval/](eval/) | 实验运行、成对评估、偏好规则与人机统计 |
| [tests/](tests/) | 离线回归测试 |

[MIT License](LICENSE)
