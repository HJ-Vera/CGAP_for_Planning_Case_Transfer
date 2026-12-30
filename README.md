# CGAP · 城市规划案例迁移

**Contextual Gap Analysis for Planning（CGAP）** 是一个基于 LangGraph 的多智能体规划分析系统。它从香港的规划问题出发，检索其他城市的案例，分析这些做法依赖哪些条件，再根据本地差异提出调整建议。

[观看演示](https://www.bilibili.com/video/BV1Pg546HEGz/) · [阅读深水埗报告](https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/Sham%20Shui%20Po/index.html) · [快速开始](#快速开始) · [实验与评估](#实验与评估) · [研究结果](#研究结果)

<br>

## 从深水埗的一道规划题开始

> 如果居民只能在重建方案成形后发表意见，把咨询平台搬到线上，能让他们更早参与决策吗？

在[深水埗城市更新报告](https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/Sham%20Shui%20Po/index.html#cases)中，广州的社区更新案例展示了社区规划师如何协助居民及早参与。南非伊丽莎白港的案例则提醒我们，听证会开得多，参与者也可能集中在少数组织中。

回到深水埗，CGAP 将两地经验转化为三个需要核对的条件。居民能否在方案构思阶段加入讨论？独居长者和新移民能否表达意见？谁来说明建议是否获采纳？

示例报告建议在分区论坛中为新移民和独居长者预留席位，提供多语言和线下参与渠道，并在 30 日内书面回应意见。这些[规划建议](https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/Sham%20Shui%20Po/index.html#adaptation)仍需核实制度依据、资源需求和执行责任。

**案例迁移的关键，是解释本地条件如何改变原来的做法。**

<br>

## 产品演示与示例报告
---

<p align="center">
  <a href="https://www.bilibili.com/video/BV1Pg546HEGz/"><img src="images/cgap-demo.webp" width="75%" alt="CGAP 新田规划实录节选，情景解构、案例检索、差异分析、评估与报告生成"></a>
</p>

<p align="center">
  <a href="https://www.bilibili.com/video/BV1Pg546HEGz/"><strong>▶ Watch Full Demo</strong></a> &nbsp;·&nbsp; Bilibili
</p>

<br>

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <a href="https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/Sham%20Shui%20Po/index.html"><img src="images/sham-shui-po.jpg" alt="深水埗规划报告预览，点击阅读中文版" width="100%"></a><br>
      <strong>深水埗 · 旧区更新与公众参与</strong><br>
      <a href="https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/Sham%20Shui%20Po/index.html">中文版</a> &nbsp;·&nbsp; <a href="https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/Sham%20Shui%20Po/index_en.html">English</a>
    </td>
    <td width="50%" align="center" valign="top">
      <a href="https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/Kwai%20Tsing/kwai_tsing_index.html"><img src="images/kwai-tsing.jpg" alt="葵青规划报告预览，点击阅读中文版" width="100%"></a><br>
      <strong>葵青 · 适老生活与社区经济</strong><br>
      <a href="https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/Kwai%20Tsing/kwai_tsing_index.html">中文版</a> &nbsp;·&nbsp; <a href="https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/Kwai%20Tsing/kwai_tsing_index_en.html">English</a>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <a href="https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/San%20Tin/san_tin_index.html"><img src="images/san-tin.jpg" alt="新田规划报告预览，点击阅读中文版" width="100%"></a><br>
      <strong>新田 · 湿地保护与科技发展</strong><br>
      <a href="https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/San%20Tin/san_tin_index.html">中文版</a> &nbsp;·&nbsp; <a href="https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/San%20Tin/san_tin_index_en.html">English</a>
    </td>
    <td width="50%" align="center" valign="top">
      <a href="https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/Lau%20Fau%20Shan/query_19_workflow.html"><img src="images/lau-fau-shan.jpg" alt="流浮山规划报告预览，点击阅读中文版" width="100%"></a><br>
      <strong>流浮山 · 创科产业与职住平衡</strong><br>
      <a href="https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/Lau%20Fau%20Shan/query_19_workflow.html">中文版</a> &nbsp;·&nbsp; <a href="https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/Lau%20Fau%20Shan/query_19_workflow_en.html">English</a>
    </td>
  </tr>
</table>

<p align="center"><a href="example_output/">浏览报告源文件</a></p>


<p align="center">
  <a href="https://www.bilibili.com/video/BV1Pg546HEGz/">
    <img src="images/CGAP-封面.jpg" width="720" alt="CGAP 运行界面，左侧显示分析进度，右侧展示元朗新田规划报告">
  </a>
  <br>
  <a href="https://www.bilibili.com/video/BV1Pg546HEGz/"><strong>▶ 观看 CGAP 操作演示（哔哩哔哩）</strong></a>
</p>

<br>

四份报告均可在线阅读，无需安装。建议从深水埗读起，看看如何把外地经验转化为让居民更早参与旧区更新的具体建议。

| 地区 | 规划问题 | 完整报告 |
| --- | --- | --- |
| **深水埗** | 旧区重建方案定稿前，居民怎样参与决策？ | [中文](https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/Sham%20Shui%20Po/index.html) · [English](https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/Sham%20Shui%20Po/index_en.html) |
| **葵青** | 老旧公屋更新时，如何兼顾长者生活和社区就业？ | [中文](https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/Kwai%20Tsing/kwai_tsing_index.html) · [English](https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/Kwai%20Tsing/kwai_tsing_index_en.html) |
| **新田** | 湿地的生态承载力如何影响科技城的开发规模？ | [中文](https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/San%20Tin/san_tin_index.html) · [English](https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/San%20Tin/san_tin_index_en.html) |
| **流浮山** | 铁路尚未通车，科技园区如何应对通勤压力？ | [中文](https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/Lau%20Fau%20Shan/query_19_workflow.html) · [English](https://hj-vera.github.io/CGAP_for_Planning_Case_Transfer/example_output/Lau%20Fau%20Shan/query_19_workflow_en.html) |

下载仓库后，也可以在 [example_output/](example_output/) 中打开对应的 HTML 文件。


<br>

## 工作流

![CGAP 工作流。情境建模后并行检索案例，对照前提差异，评审通过后交付报告，退回后重新检索。](images/CGAP_Workflow.png)

<br>

固定工作流将一次查询拆成三个核心问题，分别检索案例。每个阶段把下一步需要的材料写入 [AgentState](state.py)，保留问题与案例的对应关系。

| 推理阶段 | 系统做什么 | 留下哪些可检查的材料 |
| --- | --- | --- |
| 情境建模 | 结合香港区域数据、规划资料和公众意见，识别矛盾并改写检索词 | 本地情境、核心问题、检索词 |
| 案例检索 | 并行搜索中英文网页与学术资料，用 RRF 融合 BM25 和 Sentence-BERT 排名，再筛选案例、补查缺项 | 来源、城市、时间、问题、做法、成效、前提与局限 |
| 前提差异分析 | 逐问题对照外地做法与本地条件，找出需要补足的前提和替代路径 | 分问题的差异分析、综合适配方案 |

**评审决定是否返工。** 内部评审检查问题匹配、信息完整、逻辑连贯和实施可行性。评分格式异常时，只重试评审。方案未通过时，保留本地情境，改写检索词，重新检索并分析。三轮仍未通过的草稿进入 `pending_review`，供人工复核。

**断点记录本轮已完成的工作。** 例如，第 3、1 个问题先完成，第 2 个问题中断。恢复时只补跑第 2 路，并按问题编号合并三路结果。若方案已被退回，下一轮使用改写后的检索词。

<br>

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

<br>

## 实验与评估

回到深水埗的例子，找到居民参与旧区更新的先例后，还要回答一个本地问题。怎样才能让独居长者和新移民在方案成形前就参与讨论？

研究由此追问，**当模型都能查阅外地案例时，逐项对照案例的实施前提与香港的本地条件，能否带来更有用的建议？**

<br>

### 如何比较三种方法？

针对同一个香港规划问题，研究将 CGAP 生成的报告分别与两种方法的报告配对。

| 方法 | 如何形成规划建议 |
| --- | --- |
| 单模型直接生成 | 模型只接收原始问题，依据已有知识直接撰写报告。 |
| Plan-and-Execute | 智能体自主拆解任务、调用工具并按需调整计划。可用的检索工具和信息来源与 CGAP 相同。 |
| CGAP | 先梳理本地约束，再检索外地案例、还原其实施前提，逐项对照差异后提出调整建议。 |

第一组比较考察引入外部证据和结构化分析的整体效果。第二组比较中，双方能使用相同的工具，区别在于如何组织和使用证据。研究还设计了三组消融实验，每次移除一个核心环节，观察报告质量如何变化。

<br>

### 如何判断一个案例值得借鉴？

研究从香港政府部门及立法文件记载的 **21 个真实规划案例**中提取核心争议、政策约束、审批决定及其理由，据此建立八维量表。

| 评估问题 | 评分维度 | 判断依据 |
| --- | --- | --- |
| 案例是否可比？ | D1 检索精准度、D2 空间相似性 | 两地面对的规划问题是否相近？开发密度、用地和地形是否可比？ |
| 证据是否可靠？ | D3 来源可靠性、D4 时效性 | 做法和成效有何出处？当时的政策条件今天是否仍然成立？ |
| 是否适合香港？ | D5 法规兼容性、D6 本地情境契合度 | 现行制度允许怎样调整？方案是否回应了本地特有的约束？ |
| 有何实践价值？ | D7 实施可行性、D8 启发价值 | 土地权属、审批和基建时序能否配合？案例有何新意？ |

模型评委同时阅读原始问题、背景资料和两份匿名报告，按同一量表逐维评分并说明理由。具有城市规划背景的研究者独立评分。研究逐维计算 CGAP 与对照方法的分差，用分差的正负判断双方是否选中同一份报告，再看双方对差距大小的判断是否一致。

<br>

## 研究结果

### 1. 信息的组织方式影响模型的推理表现

在香港规划案例迁移任务中，CGAP 在八个维度上的平均得分均高于单模型直接生成和 Plan-and-Execute。其中，**CGAP 和 Plan-and-Execute 可以使用相同的检索工具和信息来源**。在这组对照中，两者的本地情境契合度分别为 4.1 分和 3.1 分，启发价值分别为 4.1 分和 2.7 分。

Plan-and-Execute 依赖初始计划来安排后续调查。如果一开始遗漏了关键的本地约束，后续执行往往难以及时纠正。CGAP 则先明确本地约束，用它们指导案例筛选，再逐项核对外地做法的实施前提。这组结果支持了研究假设，模型能否提出适合本地的建议，与它在推理过程中如何组织和使用证据有关。

![两组配对评估的八维平均分。左图对比 CGAP 与直接生成，右图对比 CGAP 与 Plan-and-Execute。](images/pre_result.png)

<br>

### 2. 情境建模、混合检索与前提差异分析模块相互依赖

**三组消融实验中，每次移除一个环节，八个维度的平均得分都随之下降。** 其中，本地情境契合度在三组实验中的降幅均为八项之首。

| 消融实验 | 相对完整流程的得分变化 |
| --- | --- |
| 省略情境建模，直接用原始问题检索 | 检索精准度下降 0.4 分，本地情境契合度下降 1.1 分 |
| 用 BM25 关键词检索替代混合检索 | 法规兼容性下降 0.6 分，本地情境契合度下降 0.8 分 |
| 省略前提差异分析 | 本地情境契合度下降 0.8 分，启发价值下降 0.7 分 |

这些结果表明，**上游的信息缺失可能沿着推理过程向下游传递**。如果对本地问题的理解不够具体，检索就容易偏离重点。选取的案例一旦缺少关键证据，后续分析也更难判断哪些做法符合香港的制度要求、哪些需要调整。

<br>

### 3. 结构化中间表示可能提高有效信息密度

CGAP 在每个阶段都将材料整理成下一步可以直接使用的信息。以深水埗旧区更新为例，同一个关于居民参与的问题会逐步细化。

| 中间表示 | 在深水埗案例中关注什么 |
| --- | --- |
| 本地情境画像（Context Profiles） | 哪些居民难以在方案成形前表达意见？ |
| 重构后的案例摘要（Reconstructed Case Summaries） | 广州的社区规划师如何帮助居民提早参与？这种做法依赖哪些条件？ |
| 前提差异矩阵（Prerequisite Gap Matrices） | 深水埗有哪些渠道能接触到独居长者和新移民？还缺少哪些支持？ |
| 适配策略（Adaptation Strategies） | 如何安排线下参与、多语言沟通和意见反馈，让这些居民能影响方案？ |

在相同的上下文容量下，经过筛选的材料中，与当前判断直接相关的证据可能占更大比重，无关信息的干扰也随之减少。论文用这一机制解释两种工作流的表现差异。

<br>

### 4. 工作流的效果还取决于模型整合证据的能力

研究过程中，不同模型在后续分析中使用检索证据的方式有所不同。

| 模型 | 探索性观察 |
| --- | --- |
| Qwen Max 3.6 | 有时更依赖已有知识，生成的内容偏离了检索到的案例。 |
| DeepSeek V4 Pro | 能较稳定地将检索到的案例用于后续分析和本地适配。 |
| DeepSeek V4 Flash | 较容易简化案例条件与本地约束之间的复杂关系，建议也更笼统。 |

这些观察提示，结构化工作流可以让模型更容易获取相关证据。最终建议能否回应本地问题，还取决于模型在生成过程中能否持续依据这些证据推理。

<br>

### 5. 模型和人工能否选出同一份报告？

研究者和模型分别对 **40 组报告**的 8 个维度打分。在这 320 次配对判断中，模型与人工的偏好方向一致率为 **74.4%**。双方对分差的排序呈中等相关（Spearman ρ = 0.424）。

<p align="center">
  <img src="images/Aggregate%20Agreement%20between%20LLM%20and%20Human%20Evaluation.jpg"
       alt="人机评分的一致性"
       width="65%">
</p>

<p align="center">
  <img src="images/Dimension-Level%20Agreement.jpg"
       alt="各评估维度下模型与人工评分的一致性"
       width="65%">
</p>

以来源可靠性（D3）为例，双方对分差的排序较为一致（ρ = 0.783）。到了本地情境契合度（D6），双方有 **85.71%** 的判断倾向同一份报告，分差排序的相关性却很弱（ρ = 0.133）。因此，模型评分适合用来初筛报告。至于一项建议在多大程度上回应了本地约束，仍需规划专业人员结合具体情境判断。

<br>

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
