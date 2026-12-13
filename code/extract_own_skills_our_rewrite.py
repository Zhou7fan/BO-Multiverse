# -*- coding: utf-8 -*-
"""Round-3 extraction (v3): like v2, but effect-size conversion / standard
statistical formulas are ALLOWED in the description (they are global conventions,
not paper-specific), while variable/file/paper names and paper-specific numbers
stay banned. Then description-only backtest.

Outputs under ~/exp10/selfskills_v3/.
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

OUT = Path("/home/zhouqifan/exp10/selfskills_v3")
OUT.mkdir(parents=True, exist_ok=True)

EXTRACT_SYSTEM_V3 = """你是 Paper2Agent 提取会话，专门处理一篇 multi100 论文（每个会话只处理一篇，互不污染）。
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
 "pipeline_order": ["s01", "..."]}"""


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


def extract_v3(pid):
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
        "复现代码 clean.R（权威依据，逐行读；末尾打印 COHENS_D）：\n```r\n%s\n```\n" % rep_code +
        "请输出严格 JSON（仅 JSON 对象本身）。"
    )
    last_fb = ""
    for attempt in range(1, 9):
        if attempt == 1:
            reply = flash([{"role": "system", "content": EXTRACT_SYSTEM_V3},
                           {"role": "user", "content": user}], max_tokens=30000)
        else:
            reply = flash([{"role": "system", "content": EXTRACT_SYSTEM_V3},
                           {"role": "user", "content": user + "\n\n【上一版未通过校验】\n" + last_fb}],
                          max_tokens=30000)
        try:
            obj = extract_json(reply)
            skills = obj["skills"]
            order = obj["pipeline_order"]
            if not isinstance(skills, list) or not skills or not isinstance(order, list):
                raise ValueError("skills 或 pipeline_order 不是非空列表")
            smap = {s["id"]: s for s in skills}
            skills_ordered = [smap[i] for i in order]
            for s in skills_ordered:
                if not isinstance(s.get("code"), str) or not s["code"].strip():
                    raise ValueError("skill %s 缺少 code 字段" % s.get("id"))
            codes = [s["code"] for s in skills_ordered]
            cov = coverage_diff(codes, rep_code)
            if cov["sequence_equal"] and not cov["missing_lines"] and not cov["extra_lines"]:
                log("%s v3 extract OK: %d skills (attempt %d)" % (pid, len(skills_ordered), attempt))
                return skills_ordered
            miss = "\n".join("  MISS: %s" % l for l in cov["missing_lines"][:25])
            extra = "\n".join("  EXTRA: %s" % l for l in cov["extra_lines"][:25])
            last_fb = ("你的 skills.json 未通过逐字覆盖校验。缺失行：\n%s\n多出行：\n%s\n"
                       "请修正切分边界/补齐遗漏/删除自创行，只输出修正后的完整 JSON 对象。"
                       % (miss or "(无)", extra or "(无)"))
            log("%s v3 extract attempt %d failed: miss=%d extra=%d"
                % (pid, attempt, len(cov["missing_lines"]), len(cov["extra_lines"])))
        except Exception as e:
            last_fb = ("你的输出无法解析或不符合 schema（%s）。请严格只输出一个 JSON 对象，"
                       "且每个 skill 必须含 id/type/name/description/code 字段。" % e)
            log("%s v3 extract attempt %d error: %r" % (pid, attempt, e))
    raise RuntimeError("extraction failed for %s" % pid)


def user_msg_nodesc(pid, fragments, ctx_spec=None):
    fl = data_files(pid)
    parts = ["【任务】写一份可运行 R 脚本，复现这篇论文报告的效应量（cohen's d）。"]
    if ctx_spec:
        parts.append("【论文信息（盲测）】")
        rq = ctx_spec.get("research_question")
        if rq:
            parts.append("研究问题：%s" % rq)
        cb = ctx_spec.get("codebook")
        if cb:
            parts.append("变量定义（codebook）：")
            for v in cb:
                parts.append("  %s : %s" % (v.get("var", ""), v.get("meaning", "")))
    parts += [
        "【论文数据目录】/home/zhouqifan/solid1/papers/%s/（脚本将放在该目录内运行）" % pid,
        "【数据文件】%s" % (", ".join(f for f, _ in fl) or "(无)"),
        "【要计算的效应】%s" % c.descs().get(pid, "复现该论文报告的目标效应量，换算为 cohen's d"),
        "【参考分析片段】（共 %d 段，只给语义描述、不给代码，供你参考）" % len(fragments),
    ]
    for f in fragments:
        parts.append("### 片段 %s（%s）%s\n%s"
                     % (f["id"], f.get("type", ""), f.get("name", ""), f.get("description", "")))
    parts.append("【输出】完整 R 脚本（```r 围栏），末尾打印 COHENS_D。")
    return "\n\n".join(parts)


def main():
    ev.user_msg = user_msg_nodesc
    summary = {}
    prompt_dump = {"system": ev.SYSTEM, "examples": {}}
    for pid in TEST:
        skills = extract_v3(pid)
        frags = [{"id": s["id"], "type": s.get("type", ""), "name": s.get("name", ""),
                  "description": s.get("description", "")} for s in skills]
        (OUT / pid).mkdir(parents=True, exist_ok=True)
        (OUT / pid / "skills.json").write_text(
            json.dumps({"paper_id": pid, "skills": skills}, ensure_ascii=False, indent=1),
            encoding="utf-8")
        ctx = json.loads(Path("specs9/blindA_%s.json" % pid).read_text(encoding="utf-8"))
        prompt_dump["examples"][pid] = user_msg_nodesc(pid, frags, ctx)
        runs = []
        for rep in range(1, 4):
            out = OUT / pid / ("r%d.json" % rep)
            res = ev.run_eval(pid, frags, out, max_repairs=5, tag="nodesc",
                              retry_wrong=True, ctx_spec=ctx)
            runs.append({"rep": rep, "d": res["d_hat"], "y": res["y"],
                         "pass": res["y"] <= c.TOL, "repairs": res["repairs"],
                         "target_d": res["target_d"]})
            log("%s v3-no-code rep=%d d=%s y=%.4f %s"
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
