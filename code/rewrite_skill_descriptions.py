# -*- coding: utf-8 -*-
"""Rewrite the 389 extract-set skills to v3 quality:
- name + description rewritten (rich, generic formulas allowed, no variable/file/
  paper names, no paper-specific numbers)
- id regenerated to s01, s02, ... (no paper name)
- code + type kept verbatim (untouched)
- pipeline_order updated to the new generic ids

Input: ~/solid1/skills/<pid>/skills.json  (60 papers)
"""
import json
import sys
from pathlib import Path

import pipeline_common as c
from pipeline_common import flash, extract_json, log

SKILLS_DIR = Path("/home/zhouqifan/solid1/skills")

SYS = """你是 skill 描述重写会话（v3 口径）。把每个 skill 的 name 和 description 改写成高质量、论文无关的逻辑描述。代码保持原样、不修改。

规则：
1. description 用 2~3 句话，写清：(a) 做什么操作；(b) 用什么统计方法/模型族；(c) 适用条件、输入与输出。
2. 允许写精确的通用统计口径，例如"二项逻辑回归(logit)""普通最小二乘线性回归""Wilcoxon 秩和检验（正态近似、含结校正、不校正连续性）""皮尔逊卡方独立性检验（不校正）"，以及换算公式"r = tanh(|z|·√(1/(n−3)))·sign(z)""d = 2r/√(1−r²)""r = √(t²/(t²+df))·sign(t)""r = tanh(√χ²·√(1/(n−3)))""d = 2t/√df"。
3. 禁止出现：具体变量名/列名/文件名/数据集名/论文名/论文特定数值（样本量、系数、t/z 具体取值）。
4. name 简短（≤15 字），中文。
5. 输出严格 JSON：{"skills": [{"name": "...", "description": "..."}, ...]}，与输入顺序一一对应，不要任何解释。"""


def rewrite_batch(items):
    lines = []
    for i, it in enumerate(items):
        code = (it.get("code") or "").strip()
        if len(code) > 1500:
            code = code[:1500] + "\n# [截断]"
        lines.append("skill %d | type=%s\ncode:\n```r\n%s\n```\n原name=%s\n原description=%s"
                     % (i, it.get("type", ""), code, it.get("name", ""), it.get("description", "")))
    user = ("请把下面 %d 个 skill 的 name 和 description 改写成 v3 口径，输出 JSON：\n\n"
            % len(items) + "\n\n".join(lines))
    reply = flash([{"role": "system", "content": SYS},
                   {"role": "user", "content": user}], max_tokens=8000)
    return extract_json(reply)["skills"]


def process_paper(skills_path):
    data = json.loads(skills_path.read_text(encoding="utf-8"))
    skills = data["skills"]
    batch = 15
    out = []
    for i in range(0, len(skills), batch):
        chunk = skills[i:i + batch]
        try:
            abs_list = rewrite_batch(chunk)
        except Exception as e:
            log("batch fail %s @%d: %r" % (skills_path.parent.name, i, e))
            abs_list = []
        # pad if short
        while len(abs_list) < len(chunk):
            abs_list.append({"name": chunk[len(abs_list)].get("name", ""),
                             "description": chunk[len(abs_list)].get("description", "")})
        for j, s in enumerate(chunk):
            s["name"] = abs_list[j].get("name", s.get("name", ""))
            s["description"] = abs_list[j].get("description", s.get("description", ""))
        log("rewrote %d/%d in %s" % (min(i + batch, len(skills)), len(skills), skills_path.parent.name))
    # regenerate generic ids + pipeline_order
    new_ids = []
    for k, s in enumerate(skills):
        nid = "s%02d" % (k + 1)
        s["id"] = nid
        new_ids.append(nid)
    data["pipeline_order"] = new_ids
    skills_path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return len(skills)


def main():
    total = 0
    for sub in sorted(SKILLS_DIR.iterdir()):
        p = sub / "skills.json"
        if p.exists():
            try:
                total += process_paper(p)
            except Exception as e:
                log("skip %s: %r" % (sub.name, e))
    print(json.dumps({"total_rewritten": total}, ensure_ascii=False))


if __name__ == "__main__":
    main()
