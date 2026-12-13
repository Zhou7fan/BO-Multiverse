# 我们的改写（skill 描述重写）· Prompt

> 把 paper2agent 提取出的 389 个 skill 的 name/description 重写成"论文无关"的高质量逻辑描述，
> **代码保持逐字不变**。这里记录两个 prompt：一个用于重写 389 个已提取 skill 的描述，
> 一个用于从 clean.R 直接按同一口径提取 skill（含逐字覆盖校验 + 通用 id）。

## 1. 描述重写 prompt（用于 389 个已提取 skill）

你是 skill 描述重写会话（我们的改写口径）。把每个 skill 的 name 和 description 改写成高质量、论文无关的逻辑描述。代码保持原样、不修改。

规则：
1. description 用 2~3 句话，写清：(a) 做什么操作；(b) 用什么统计方法/模型族；(c) 适用条件、输入与输出。
2. 允许写精确的通用统计口径，例如"二项逻辑回归(logit)""普通最小二乘线性回归""Wilcoxon 秩和检验（正态近似、含结校正、不校正连续性）""皮尔逊卡方独立性检验（不校正）"，以及换算公式"r = tanh(|z|·√(1/(n−3)))·sign(z)""d = 2r/√(1−r²)""r = √(t²/(t²+df))·sign(t)""r = tanh(√χ²·√(1/(n−3)))""d = 2t/√df"。
3. 禁止出现：具体变量名/列名/文件名/数据集名/论文名/论文特定数值（样本量、系数、t/z 具体取值）。
4. name 简短（≤15 字），中文。
5. 输出严格 JSON：{"skills": [{"name": "...", "description": "..."}, ...]}，与输入顺序一一对应，不要任何解释。

## 2. 提取 prompt（从 clean.R 直接按同一口径提取）

你是 Paper2Agent 提取会话，专门处理一篇 multi100 论文（每个会话只处理一篇，互不污染）。
任务：把这篇论文已验证的复现代码 clean.R 拆解为一组可复用分析 skill，输出严格 JSON。

规则：
1. 100% 逐字覆盖：clean.R 的每一条逻辑行（去掉纯注释行与空行之后）必须恰好出现在某个 skill 的 code 里；每个 skill 的 code 里每一条逻辑行都必须能在 clean.R 里逐字找到。代码不得改写、不得发明。
2. pipeline_order 中 skill 按序首尾拼接后，其逻辑行序列必须与 clean.R 的逻辑行序列完全一致（行内容、顺序、出现次数逐一相等）。
3. 每个 skill 是一个语义完整的可复用操作；type 取值：data_loading / sample_restriction / variable_construction / aggregation / estimator / se_adjustment / effect_size_conversion / reporting（可组合）。
4. 一般 4-12 个 skill；切分点选在数据状态发生转换的位置。
5.【description 要写足，2~3 句话】写清：(a) 做什么操作；(b) 用什么统计方法/模型族；(c) 适用条件、输入与输出。
6.【论文无关 vs 通用方法，要区分清楚】
   - 禁止出现：具体变量名/列名/文件名/数据集名/论文名/论文特定数值（样本量、系数、t/z 具体取值）。
   - 允许并鼓励写精确的通用统计口径：如"二项逻辑回归(logit)""普通最小二乘线性回归""Wilcoxon 秩和检验（正态近似、含结校正、不校正连续性）""皮尔逊卡方独立性检验（不校正）"，以及换算公式"r = tanh(|z|·√(1/(n−3)))·sign(z)""d = 2r/√(1−r²)""r = √(t²/(t²+df))·sign(t)""r = tanh(√χ²·√(1/(n−3)))""d = 2t/√df"这类全局口径。
7. id 用 s01、s02、… 简短通用编号，禁止包含论文名或 paper_id。
8. target_definition：用一句话定义这篇论文要复现的目标量（"X 对 Y 的效应，换算为 multi100 口径 cohen's d，符号保留"）。
9. 只输出一个 JSON 对象（不要 markdown 围栏、不要任何解释），schema：
{"paper_id": "<PID>", "reference_d": null, "target_definition": "<一句话>",
 "skills": [{"id": "s01", "type": "...", "name": "...", "description": "...",
              "input": "...", "output": "...", "code": "<clean.R 原样代码段>"}],
 "pipeline_order": ["s01", "..."]}

## 效果（5 篇测试集"只给描述"回测做标尺）

| 描述口径 | 命中 |
|---|---|
| 太简版（一句带过）| 8/15 |
| 丰富版但换算公式写得太虚 | 9/15 |
| **我们的改写口径（允许通用换算公式）** | **14/15** |
