# BO-Multiverse · 完整管线（70 篇真复现论文）

多论文复现（multi100）+ skill 提取 + skill 改写 + 贝叶斯优化的完整管线快照。

## 目录

| 目录 | 内容 |
|---|---|
| `papers/` | **70 篇真复现论文**。每篇含 `clean.R`（复现代码）+ `manifest.json`（目标 d、原始统计量、数据文件清单）+ `codebook.json`（数据集全部列 + 每列解释）|
| `skills/` | paper2agent 思路从 60 篇提取集的 clean.R **逐字**切出的 **389 个 skill**（原始版，带具体变量名）|
| `skills_rewrite/` | 用**我们的改写**口径重写的 **389 个 skill**（论文无关、id 为 s01，代码完全不变）|
| `paper2agent/` | Paper2Agent 架构摘要 + 论文 PDF + 官方仓库完整 prompt（`repo_skills/`）|
| `our_rewrite/` | 我们的改写 prompt（描述重写 prompt + 提取 prompt）|
| `code/` | 流水线脚本（评估器、回测、skill 提取/改写、codebook 生成等）|

## 复现口径

- 命中 = `|d̂ − target_d| ≤ 0.05`
- `target_d` = multi100 官方 `original_cohens_d`（见 `manifest.json`）

## 关于"70 篇"的说明

79 个论文目录里：

- **70 篇**：clean.R 真的读数据、从数据算 d（真复现）→ 收录
- **5 篇**硬编码官方统计量（不算复现）：Baccara、Christensen、Huijts、Wilde、Wlezien → 未收录
- **4 篇**无 clean.R：ANN_SLOCUM、Beaman、Waller、Yang → 未收录

## skill 与论文集的关系

`skills/` 与 `skills_rewrite/` 是从 60 篇**提取集**切/改的（389 个）；其中 Baccara、Huijts、Wlezien 属于那 5 篇硬编码论文，其对应 skill 仍保留在 skill 集里（作为提取产物），但论文本体未进 `papers/`。
