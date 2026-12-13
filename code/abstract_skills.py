# -*- coding: utf-8 -*-
"""Abstract skill descriptions: rewrite name + description to be paper-agnostic
(logic only — no variable/file/dataset names, no numbers, no formulas). The code
stays verbatim. Applies to the 5 test papers' skills and the 389 extract skills.

Usage:
  python3 abstract_skills.py             # all skills (test + extract)
  python3 abstract_skills.py --test      # only the 5 test papers
"""
import json
import sys
from pathlib import Path

import common10 as c
from common10 import flash, extract_json, log

TEST_DIR = Path("/home/zhouqifan/exp10/selfskills")
EXTRACT_DIR = Path("/home/zhouqifan/solid1/skills")
TEST = ["Wright_JournConflictRes_2016_W0GN", "Zunick_JournExpSocPsych_2017_zlw",
        "Altmann_JournLabEco_2012_WLkV", "Hurst_EvoHumanBehavior_2017_yypJ",
        "Alves_PsychologSci_2018_AvOr"]

SYS = """你是 skill 描述抽象化会话。把每个 skill 的 name 和 description 改写成"论文无关的逻辑描述"。
规则：
1. 只描述这段代码做的操作/逻辑（读入数据 / 构造变量 / 拟合模型 / 提取统计量 / 换算效应量 / 输出结果）。
2. 禁止出现具体变量名、列名、文件名、数据集名、具体数值、具体公式（如 cow5yrwi、mixed、data.csv、tanh(...) 都不得出现）。
3. 允许写模型族（二项逻辑回归 / 线性回归 / Wilcoxon 检验 / 卡方检验等）和通用操作（"提取交互项系数的检验统计量""把检验统计量换算成 Cohen's d，保留符号"）。
4. name 简短（≤15 字）、description 一句（≤45 字），都用中文。
5. 输出严格 JSON：{"skills": [{"id": "...", "name": "...", "description": "..."}]}，id 与输入逐条对应、顺序一致，不要任何解释。"""


def abstract_batch(items):
    user_lines = []
    for it in items:
        code = (it.get("code") or "").strip()
        if len(code) > 1500:
            code = code[:1500] + "\n# [截断]"
        user_lines.append(
            "id=%s | type=%s | 原名=%s\n原描述=%s\ncode:\n```r\n%s\n```"
            % (it["id"], it.get("type", ""), it.get("name", ""),
               it.get("description", ""), code))
    user = ("请把下面 %d 个 skill 的 name 和 description 抽象化，输出 JSON：\n\n"
            % len(items) + "\n\n".join(user_lines))
    reply = flash([{"role": "system", "content": SYS},
                   {"role": "user", "content": user}], max_tokens=8000)
    obj = extract_json(reply)
    return obj["skills"]


def process_file(path, batch=15):
    data = json.loads(path.read_text(encoding="utf-8"))
    skills = data["skills"]
    out_map = {}
    for i in range(0, len(skills), batch):
        chunk = skills[i:i + batch]
        try:
            abs_list = abstract_batch(chunk)
            for a in abs_list:
                out_map[a["id"]] = a
        except Exception as e:
            log("abstract batch fail at %s:%d: %r" % (path.name, i, e))
        log("abstracted %d/%d in %s" % (min(i + batch, len(skills)), len(skills), path.name))
    for s in skills:
        if s["id"] in out_map:
            s["name"] = out_map[s["id"]].get("name", s["name"])
            s["description"] = out_map[s["id"]].get("description", s["description"])
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return len(skills)


def main():
    only_test = "--test" in sys.argv
    total = 0
    # 5 test papers (selfskills working copies)
    for pid in TEST:
        p = TEST_DIR / pid / "skills.json"
        if p.exists():
            n = process_file(p)
            total += n
            log("test %s: %d skills abstracted" % (pid, n))
    if not only_test:
        # 389 extract skills (solid1)
        for sub in sorted(EXTRACT_DIR.iterdir()):
            p = sub / "skills.json"
            if p.exists():
                try:
                    n = process_file(p)
                    total += n
                except Exception as e:
                    log("skip %s: %r" % (sub.name, e))
    print(json.dumps({"total_abstracted": total}, ensure_ascii=False))


if __name__ == "__main__":
    main()
