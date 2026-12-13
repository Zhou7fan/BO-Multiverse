# code/ · 流水线脚本说明

| 文件 | 作用 |
|---|---|
| `pipeline_common.py` | 公共基础：LLM 客户端（DeepSeek）、在服务器跑 R 脚本、读数据文件、读目标效应 / target_d |
| `extract_skills.py` | 从一篇论文的 `clean.R` 逐字切成 4~12 个 skill，做逐字覆盖校验（389 个 skill 的来源）|
| `rewrite_skill_descriptions.py` | 把 skill 的 name/description 改写成"我们的改写"口径（论文无关、可写通用公式、不带变量名/论文名）|
| `generate_codebook.py` | 生成"数据集全部列 + 解释"的 codebook（检测 clean.R 读的数据文件 → 列列 → 每列写含义）|
| `generate_codebook_fallback.py` | codebook 兜底：clean.R 的读数据方式没识别到时，用预置数据文件清单补 |
| `curate_effect_description.py` | 给每篇论文写一句话的目标效应描述（概念层面，不出现变量名/数值）|
| `evaluator.py` | 评估器：给 LLM 参考片段 + 研究问题 + codebook，让它写 R 脚本、执行、提取 d̂ |
| `run_menu_backtest.py` | 跑整菜单回测（我们自己合并的菜单），每组合 3 遍，汇总命中 |

## 复现口径

命中 = `|d̂ − target_d| ≤ 0.05`，`target_d` = multi100 官方 `original_cohens_d`（manifest.json）。
