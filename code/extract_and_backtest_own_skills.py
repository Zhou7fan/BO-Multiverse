# -*- coding: utf-8 -*-
"""Self-skills backtest (exp10 round): for each test paper, cut its own clean.R
into skills (verbatim coverage of clean.R), then backtest the paper using its
OWN skills as "参考分析片段" — same protocol as evaluator.py (no "skill"
word in the backtest prompt, full-column codebook via ctx-spec).

Outputs (under ~/exp10/selfskills/):
  <pid>/skills.json   extracted skills (id/type/name/description/code)
  <pid>/r1..r3.json   backtest runs (evaluator.run_eval result)
  summary.json        per-paper d/y/pass
  prompt.json         {system, examples:{pid: user_msg}} for prompt HTML
"""
import json
import re
import collections
from pathlib import Path

import pipeline_common as c
import evaluator as ev
from pipeline_common import flash, extract_json, log, data_files, DATA

TEST = ["Wright_JournConflictRes_2016_W0GN", "Zunick_JournExpSocPsych_2017_zlw",
        "Altmann_JournLabEco_2012_WLkV", "Hurst_EvoHumanBehavior_2017_yypJ",
        "Alves_PsychologSci_2018_AvOr"]

OUT = Path("/home/zhouqifan/exp10/selfskills")
OUT.mkdir(parents=True, exist_ok=True)

EXTRACT_SYSTEM = """你是 Paper2Agent 提取会话，专门处理一篇 multi100 论文（每个会话只处理一篇论文，互不污染）。
任务：把这篇论文已验证的复现代码 clean.R 拆解为一组可复用分析 skill，输出严格 JSON。

规则：
1. 100% 逐字覆盖：clean.R 的每一条逻辑行（去掉纯注释行与空行之后）必须恰好出现在某个 skill 的 code 里；且每个 skill 的 code 里每一条逻辑行都必须能在 clean.R 里逐字找到。代码内容不得改写、不得发明。
2. pipeline_order 中 skill 按序首尾拼接后，其逻辑行序列必须与 clean.R 的逻辑行序列完全一致（行内容、顺序、出现次数逐一相等）。
3. 每个 skill 是一个语义完整的可复用操作；type 取值：data_loading / sample_restriction / variable_construction / aggregation / estimator / se_adjustment / effect_size_conversion / reporting（可组合）。
4. 一般 4-12 个 skill；切分点选在数据状态发生转换的位置（读入后 / 构造新变量后 / 筛选后 / 估计前 / 推断后）。
5. 每个 skill 的 description 写清"做什么、什么条件下适用、输入输出"。
6. target_definition：用一句话定义这篇论文要复现的目标量（例如"X 对 Y 的效应，换算为 multi100 口径 cohen's d，符号保留"）。
7. 只输出一个 JSON 对象（不要 markdown 围栏、不要任何解释文字），schema：
{"paper_id": "<PID>", "reference_d": null, "target_definition": "<一句话>",
 "skills": [{"id": "<PID>_s01", "type": "...", "name": "...", "description": "...",
              "input": "...", "output": "...", "code": "<clean.R 原样代码段，多行>"}],
 "pipeline_order": ["<PID>_s01", "..."]}"""


def norm_line(s):
    s = s.strip()
    if not s or s.startswith("#"):
        return None
    return re.sub(r"\s+", " ", s)


def norm_code(code):
    return [n for ln in code.splitlines() if (n := norm_line(ln))]


def coverage_diff(skills_code_list, reference_code):
    ref = norm_code(reference_code)
    got = []
    for code in skills_code_list:
        got.extend(norm_code(code))
    cref = collections.Counter(ref)
    cgot = collections.Counter(got)
    missing = []
    for k, v in cref.items():
        missing.extend([k] * max(0, v - cgot.get(k, 0)))
    extra = []
    for k, v in cgot.items():
        extra.extend([k] * max(0, v - cref.get(k, 0)))
    n = min(len(ref), len(got))
    first_mismatch = None
    for i in range(n):
        if ref[i] != got[i]:
            first_mismatch = i
            break
    if first_mismatch is None and len(ref) != len(got):
        first_mismatch = n
    return {"missing_lines": missing, "extra_lines": extra,
            "sequence_equal": first_mismatch is None and len(ref) == len(got)}


def extract_skills(pid):
    meta = c.papers_meta().get(pid, {})
    dd = DATA / pid
    rep_code = (dd / "clean.R").read_text(encoding="utf-8", errors="replace")
    title = meta.get("title", pid)
    claim = (meta.get("claim") or "")[:1500]
    fl = data_files(pid)
    user = (
        "论文：%s\n" % title +
        "论文主张/研究问题（用于给 skill 写语义说明）：%s\n" % claim +
        "数据文件（位于 %s 下）：%s\n" % (dd, ", ".join(f for f, _ in fl) or "(无)") +
        "复现代码 clean.R（权威依据，逐行读；脚本在该论文目录内运行，末尾打印 COHENS_D）：\n"
        "```r\n%s\n```\n" % rep_code +
        "请输出严格 JSON（仅 JSON 对象本身）。"
    )
    cov = None
    for attempt in range(1, 8):
        if attempt == 1:
            reply = flash([{"role": "system", "content": EXTRACT_SYSTEM},
                           {"role": "user", "content": user}], max_tokens=30000)
        else:
            miss = "\n".join("  MISS: %s" % l for l in cov["missing_lines"][:25])
            extra = "\n".join("  EXTRA: %s" % l for l in cov["extra_lines"][:25])
            fb = ("你的 skills.json 未通过逐字覆盖校验。差异如下：\n缺失行（clean.R 有、skill 没有）：\n%s\n"
                  "多出行（skill 有、clean.R 没有）：\n%s\n请修正切分边界/补齐遗漏/删除自创行，"
                  "只输出修正后的完整 JSON 对象。" % (miss or "(无)", extra or "(无)"))
            reply = flash([{"role": "system", "content": EXTRACT_SYSTEM},
                           {"role": "user", "content": user + "\n\n【上一版未通过校验】\n" + fb}],
                          max_tokens=30000)
        obj = extract_json(reply)
        skills = obj["skills"]
        order = obj["pipeline_order"]
        smap = {s["id"]: s for s in skills}
        skills_ordered = [smap[i] for i in order]
        codes = [s["code"] for s in skills_ordered]
        cov = coverage_diff(codes, rep_code)
        if cov["sequence_equal"] and not cov["missing_lines"] and not cov["extra_lines"]:
            log("%s extract OK: %d skills (attempt %d)" % (pid, len(skills_ordered), attempt))
            return skills_ordered
        log("%s extract attempt %d failed: miss=%d extra=%d"
            % (pid, attempt, len(cov["missing_lines"]), len(cov["extra_lines"])))
    raise RuntimeError("extraction failed for %s" % pid)


def main():
    summary = {}
    prompt_dump = {"system": ev.SYSTEM, "examples": {}}
    for pid in TEST:
        skills = extract_skills(pid)
        frags = [{"id": s["id"], "type": s.get("type", ""), "name": s.get("name", ""),
                  "description": s.get("description", ""), "code": s["code"]}
                 for s in skills]
        (OUT / pid).mkdir(parents=True, exist_ok=True)
        (OUT / pid / "skills.json").write_text(
            json.dumps({"paper_id": pid, "skills": skills}, ensure_ascii=False, indent=1),
            encoding="utf-8")
        ctx = json.loads(Path("specs9/blindA_%s.json" % pid).read_text(encoding="utf-8"))
        prompt_dump["examples"][pid] = ev.user_msg(pid, frags, ctx)
        runs = []
        for rep in range(1, 4):
            out = OUT / pid / ("r%d.json" % rep)
            res = ev.run_eval(pid, frags, out, max_repairs=5, tag="self",
                              retry_wrong=True, ctx_spec=ctx)
            runs.append({"rep": rep, "d": res["d_hat"], "y": res["y"],
                         "pass": res["y"] <= c.TOL, "repairs": res["repairs"],
                         "target_d": res["target_d"]})
            log("%s self-skills rep=%d d=%s y=%.4f %s"
                % (pid, rep, res["d_hat"], res["y"],
                   "PASS" if res["y"] <= c.TOL else "fail"))
        summary[pid] = {"paper": pid, "n_skills": len(frags), "runs": runs,
                        "hits": sum(1 for r in runs if r["pass"])}
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "prompt.json").write_text(
        json.dumps(prompt_dump, ensure_ascii=False, indent=1), encoding="utf-8")
    total = sum(v["hits"] for v in summary.values())
    print(json.dumps({"total_hits": total, "n": len(TEST) * 3,
                      "per_paper": {p: v["hits"] for p, v in summary.items()}},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
