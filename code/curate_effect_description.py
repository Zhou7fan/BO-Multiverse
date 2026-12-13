# -*- coding: utf-8 -*-
"""Curate coarse semantic effect descriptions for all 75 exp9 papers.

Each description: one sentence, concept-level (NO column names, NO numbers,
NO effect direction claims beyond what the claim says). The backtest sessions
get this description instead of "第几行第几列的效应量".
"""
import json
import sys
from pathlib import Path

import common9 as common
from common9 import flash, papers_meta, paper_rel, split, pmap, log

HERE = Path("/home/zhouqifan/exp9")

SYS = """你是复现实验的描述撰写者。给一篇论文写"目标效应"的一句话语义描述，供一位
只拿到数据集（有 codebook）的统计分析师使用。规则：
1. 只描述概念层面的效应：谁（自变量/干预，概念名）对谁（因变量/结果，概念名）的效应；
   不要出现任何变量列名、文件名、表格位置、样本量、统计量数值。
2. 不写效应方向（正/负），除非论文主张本身包含了方向。
3. 一句话，中文，30–60 字，结尾加"效应量换算为 Cohen's d"。
4. 只输出这句话本身，不要任何解释、引号或前缀。"""


def ask_desc(pid):
    meta = papers_meta().get(pid, {})
    rel = paper_rel(pid)
    claim = (meta.get("claim") or "")[:1500]
    instr = rel.get("instructions_given", "") or ""
    if instr:
        instr = instr[:800]
    parts = ["论文主张：%s" % claim]
    if instr:
        parts.append("multi100 给分析师的指令：%s" % instr)
    return flash([{"role": "system", "content": SYS},
                  {"role": "user", "content": "\n\n".join(parts)}])


def main():
    papers = sorted(set(split()["extract"] + split()["heldout"]))
    out = HERE / "descs.json"
    existing = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    todo = [p for p in papers if not existing.get(p)]
    log("curate descs: %d papers, %d todo" % (len(papers), len(todo)))

    def run(p):
        d = ask_desc(p).strip()
        return d

    results = common.pmap(run, todo, workers=8)
    for (ok, val), p in zip(results, todo):
        if ok and isinstance(val, str) and len(val) > 5:
            existing[p] = val
            log("desc %s: %s" % (p, val))
        else:
            log("desc FAIL %s: %r" % (p, val))
    out.write_text(json.dumps(existing, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved %d descs" % len(existing))


if __name__ == "__main__":
    main()
