# BO-Multiverse · 完整管线

多论文复现（multi100）+ skill 提取 + skill 改写 + 贝叶斯优化的完整管线快照。

## 目录

| 目录 | 内容 |
|---|---|
| `papers/` | **70 篇真复现论文**。每篇含 `clean.R`（复现代码）+ `manifest.json`（目标 d、原始统计量、数据文件清单）+ `codebook.json`（数据集全部列 + 每列解释）+ `effect_description.txt`（目标效应一句话描述）|
| `skills/` | paper2agent 思路从 clean.R **逐字**切出的 **389 个 skill**（原始版，带具体变量名）|
| `skills_rewrite/` | 用**我们的改写**口径重写的 **389 个 skill**（论文无关、id 为 s01，代码完全不变）|
| `paper2agent/` | Paper2Agent 架构摘要 + 论文 PDF + 官方仓库完整 prompt（`repo_skills/`）|
| `our_rewrite/` | 我们的改写 prompt（描述重写 prompt + 提取 prompt）|
| `code/` | 流水线脚本（评估器、回测、skill 提取/改写、codebook 生成等）|

## 复现口径

- 命中 = `|d̂ − target_d| ≤ 0.05`
- `target_d` = multi100 官方 `original_cohens_d`（见 `manifest.json`）
