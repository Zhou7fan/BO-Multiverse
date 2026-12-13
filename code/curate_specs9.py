# -*- coding: utf-8 -*-
"""Exp9 T3 prep: blind specs for the 5 BO papers. Coarse effect statement = descs.json."""
import json

import common9 as common
from common9 import (log, Session, extract_json, papers_meta, paper_rel,
                     data_files, r_inspect, descs, split, SPECS_DIR, PAPERS)

CURATE_SYSTEM = """你是盲测规格编制会话（curator）。你为 BO 评估编制一篇论文的"盲测档"规格。
你可以看到论文的一切（代码、数据、统计结果），但规格本身必须完全盲测：
只允许包含"研究问题（概念层面，含方向）+ 变量定义 codebook + 要计算的效应（语义描述）+ 数据文件清单"。

硬约束（规格里绝对禁止出现）：
- 控制变量清单、模型族名称（logit/probit/lm/feols/OLS/logistic 等任何估计方法）、样本筛选规则；
- 任何数值（系数/z/t/b/SE/p 值/n/target_d/Cohen's d 数值）；
- 论文原文统计结果文本、clean.R 内容、ground_truth.json 内容；
- 交互项的构造方式（只能说"X 与 Y 的交互对 B 的效应"，不展开如何构造）；
- effect_statement 里不得出现变量列名——只写概念（谁对谁的效应）。

输出严格 JSON：
{"paper_id": "<PID>",
 "research_question": "<概念层面 claim，含效应方向，一句中文或英文>",
 "codebook": [{"var": "<变量名>", "meaning": "<类型；编码；含义；中性描述，不说它是不是控制变量>"}],
 "effect_statement": "<概念层面：估计 <A概念> 对 <B概念> 的效应，换算为 Cohen's d>",
 "data_files": ["<数据文件名>"]}
codebook 覆盖数据里与效应相关的变量（至多 15 个），变量名必须与数据真实列名一致。
只输出 JSON 对象本身。"""


def curate_one(pid):
    meta = papers_meta()[pid]
    rel = paper_rel(pid)
    dd = PAPERS / pid
    clean = (dd / "clean.R").read_text(encoding="utf-8", errors="replace")
    insp = r_inspect(pid)
    parts = [
        "论文：%s" % meta.get("title", pid),
        "论文 claim：%s" % (meta.get("claim") or ""),
        "论文原文统计结果文本（供你确定 A/B 与方向，但不得写入规格）：%s"
        % (rel.get("in_text_original_statistical_result") or "")[:1500],
        "数据文件：%s" % ", ".join(f for f, _ in data_files(pid)),
        "数据 codebook 素材（列名/标签）：\n%s" % insp[:6000],
        "clean.R（供你确定 A/B 与方向，不得写入规格）：\n```r\n%s\n```" % clean[:20000],
        "请输出盲测规格 JSON。",
    ]
    sess = Session(CURATE_SYSTEM, label="curate:" + pid)
    user = "\n\n".join(parts)
    reply = sess.ask(user, max_tokens=8000)
    try:
        spec = extract_json(reply)
    except Exception:
        reply = sess.ask("你的输出无法解析为 JSON。请严格只输出一个 JSON 对象本身。", max_tokens=8000)
        spec = extract_json(reply)
    spec["paper_id"] = pid
    spec["target_d"] = common.target_d_of(pid)  # runner-side only
    spec["title"] = meta.get("title")
    spec["data_files"] = [f for f, _ in data_files(pid)]
    spec["effect_statement"] = descs().get(pid, spec.get("effect_statement", ""))
    return spec


def main():
    test = split()["test3_bo_subsets"]
    results = common.pmap(curate_one, test, workers=5)
    for (ok, spec), pid in zip(results, test):
        if not ok or not isinstance(spec, dict):
            log("curate FAILED %s: %s" % (pid, spec))
            continue
        p = SPECS_DIR / ("blind_%s.json" % pid)
        p.write_text(json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf-8")
        log("curate %s -> %s" % (pid, p.name))
    print("done", len(test))


if __name__ == "__main__":
    main()
