# -*- coding: utf-8 -*-
"""Experiment-9 stage 1: per-paper skill extraction from clean.R + numeric-only
backtest (two context modes S/L). No verbatim/similarity gate on backtest.

Per paper:
  1. reference run of clean.R -> COHENS_D
  2. extraction session (fresh flash) -> skills.json (verbatim coverage of clean.R)
  3. backtest session (fresh flash) per mode:
       S = strict  : five context blocks + hard rule "only use given skills"
       L = loose   : same blocks minus the prohibition; model may use own knowledge
     composed script runs in the paper dir; PASS = |d_hat - target_d| <= 0.05
  4. failure -> runtime diagnostics fed back (repair), fresh backtest; max_repairs

Usage:
  python3 stage1_extract.py --papers-file papers.txt --workers 8 --mode both
  python3 stage1_extract.py --paper PID --workers 1 --mode S
"""
import argparse
import json
import time
from pathlib import Path

import common9 as common
from common9 import (log, papers_meta, paper_rel, run_clean, data_files, r_inspect,
                     coverage_diff, Session, strip_fence, extract_json, descs,
                     target_d_of, SKILLS_DIR, BACKTESTS, PAPERS, MAX_REPAIRS, TOL)

EXTRACT_SYSTEM = """你是 Paper2Agent 提取会话，专门处理一篇 multi100 论文（每个会话只处理一篇论文，互不污染）。
任务：把这篇论文已验证的复现代码 clean.R 拆解为一组可复用分析 skill，输出严格 JSON。

规则：
1. 100% 逐字覆盖：clean.R 的每一条逻辑行（去掉纯注释行与空行之后）必须恰好出现在某个 skill 的 code 里；且每个 skill 的 code 里每一条逻辑行都必须能在 clean.R 里逐字找到。代码内容不得改写、不得发明。
2. pipeline_order 中 skill 按序首尾拼接后，其逻辑行序列必须与 clean.R 的逻辑行序列完全一致（行内容、顺序、出现次数逐一相等）。
3. 每个 skill 是一个语义完整的可复用操作；type 取值：data_loading / sample_restriction / variable_construction / aggregation / estimator / se_adjustment / effect_size_conversion / reporting（可组合，如 "estimator+se_adjustment"）。
4. 一般 4-12 个 skill；切分点选在数据状态发生转换的位置（读入后 / 构造新变量后 / 筛选后 / 估计前 / 推断后）。
5. 每个 skill 的 description 写清"做什么、什么条件下适用、输入输出"，供后续"只拿到 skill 清单的 LLM"复现分析使用。
6. target_definition：用一句话定义这篇论文要复现的目标量（例如"X 对 Y 的效应，换算为 multi100 口径 cohen's d，符号保留"）。
7. 只输出一个 JSON 对象（不要 markdown 围栏、不要任何解释文字），schema：
{"paper_id": "<PID>", "reference_d": <数值或 null>, "target_definition": "<一句话>",
 "skills": [{"id": "<PID>_s01", "type": "...", "name": "...", "description": "...",
             "input": "...", "output": "...", "code": "<clean.R 原样代码段，多行>"}],
 "pipeline_order": ["<PID>_s01", "..."]}"""


def extract_user_msg(pid):
    meta = papers_meta()[pid]
    rel = paper_rel(pid)
    dd = PAPERS / pid
    rep = (dd / "clean.R").read_text(encoding="utf-8", errors="replace")
    if len(rep) > 60000:
        rep = rep[:60000] + "\n# [truncated by runner]\n"
    parts = [
        "论文：%s" % meta.get("title", pid),
        "论文主张/研究问题（用于给 skill 写语义说明）：%s" % (meta.get("claim") or ""),
    ]
    if rel.get("in_text_original_statistical_result"):
        parts.append("论文原文统计结果文本：%s" % rel["in_text_original_statistical_result"][:1500])
    parts.append("数据文件（位于 /home/zhouqifan/exp9/papers/%s/ 下，相对路径已在代码里）：%s"
                 % (pid, ", ".join(f for f, _ in data_files(pid)) or "(无数据文件)"))
    parts.append("复现代码 clean.R（权威依据，逐行读；脚本在该论文目录内运行，末尾打印 COHENS_D）：\n```r\n%s\n```" % rep)
    parts.append("请输出严格 JSON（仅 JSON 对象本身）。")
    return "\n\n".join(parts)


def repair_user_msg(coverage):
    miss = coverage["missing_lines"]
    extra = coverage["extra_lines"]
    lines = ["你的 skills.json 未通过逐字覆盖校验，差异如下："]
    if miss:
        lines.append("- 缺失行（clean.R 有、但 skill 代码里没有，共 %d 条）：" % len(miss))
        for ln in miss[:25]:
            lines.append("    MISS: %s" % ln)
    if extra:
        lines.append("- 多出行（skill 代码里有、clean.R 里没有，共 %d 条）：" % len(extra))
        for ln in extra[:25]:
            lines.append("    EXTRA: %s" % ln)
    if coverage["first_mismatch_idx"] is not None:
        lines.append("- 顺序差异：第一个不匹配位置在第 %d 条逻辑行附近。" % (coverage["first_mismatch_idx"] + 1))
    lines.append("请修正 skills.json（调整切分边界/补齐遗漏/删除自创行），只输出修正后的完整 JSON 对象。")
    return "\n".join(lines)


BACKTEST_SYSTEM_S = """你是独立回测会话（与提取会话隔离）。你只拿到：skill 清单（id/type/name/description/code）、
目标量定义、数据集位置与 codebook。任务：只用给定的 skill 写一份完整可运行的 R 脚本，复现目标量（cohen's d），
脚本末尾输出 cat("COHENS_D", <数值>) 一行。

硬约束：
1. 只允许使用给定 skill 的 code 里出现的代码；禁止发明新的统计逻辑、禁止调用 skill 之外的统计函数。
2. 每个 skill 的 code 必须完整用上（逐字拼接，不得改写），skill 之间的先后顺序由你根据语义与数据流决定。
3. 输出只包含 R 代码（用 ```r 围栏包住），不要任何解释文字。"""

BACKTEST_SYSTEM_L = """你是独立回测会话（与提取会话隔离）。你只拿到：skill 清单（id/type/name/description/code）、
目标量定义、数据集位置与 codebook。任务：写一份完整可运行的 R 脚本，复现目标量（cohen's d），
脚本末尾输出 cat("COHENS_D", <数值>) 一行。

规则：
1. 给定的 skill 是参考材料：你可以按需使用它们，也可以使用你自己的统计知识自由编写代码；
   不禁止使用 skill 之外的统计函数，也不强制用完所有 skill。
2. 目标是让脚本在给定数据上跑出最合理的目标量；数据读取路径与列名以 codebook 为准。
3. 输出只包含 R 代码（用 ```r 围栏包住），不要任何解释文字。"""


def backtest_user_msg(pid, skills_obj):
    dd = PAPERS / pid
    fl = data_files(pid)
    insp = r_inspect(pid)
    if len(insp) > 8000:
        insp = insp[:8000] + "\n[codebook truncated]"
    d = descs().get(pid) or skills_obj.get("target_definition", "")
    parts = [
        "论文目录：/home/zhouqifan/exp9/papers/%s/（脚本将放在该目录内运行）" % pid,
        "数据文件：%s" % (", ".join(f for f, _ in fl) or "(无)"),
        "数据 codebook（列名/标签，供你核对变量）：\n%s" % insp,
        "目标量定义：%s" % d,
        "skill 清单：",
    ]
    for i, s in enumerate(skills_obj["skills"]):
        parts.append(
            "### skill %s (%s) %s\n"
            "description: %s\n"
            "code:\n```r\n%s\n```" % (s["id"], s.get("type", ""), s.get("name", ""),
                                       s.get("description", ""), s["code"]))
    parts.append("请输出完整 R 脚本（```r 围栏），末尾打印 COHENS_D。")
    return "\n\n".join(parts)


def backtest_fail_feedback(pid, d_hat, exit_code, run_out):
    lines = ["回测失败诊断（运行输出反馈给你，用于修复 skill 的描述或代码）："]
    if exit_code != 0:
        lines.append("- 拼接脚本运行失败 exit=%s，输出尾部：\n%s" % (exit_code, run_out[-800:]))
    else:
        lines.append("- 拼接脚本能运行但未达标：d_hat=%s（校验由 runner 完成）。" % d_hat)
    lines.append("请修正 skills.json（重点：切分是否导致拼错顺序/漏行；description 是否误导），"
                 "只输出修正后的完整 JSON 对象。")
    return "\n".join(lines)


def validate_skills(pid, obj, rep_code):
    if not isinstance(obj, dict):
        return False, None, "not a dict"
    for key in ("skills", "pipeline_order"):
        if key not in obj:
            return False, None, "missing key %s" % key
    skills = obj["skills"]
    if not isinstance(skills, list) or not skills:
        return False, None, "skills empty"
    order = obj["pipeline_order"]
    if not isinstance(order, list):
        return False, None, "pipeline_order not list"
    ids = [s.get("id") for s in skills if isinstance(s, dict)]
    if len(set(ids)) != len(ids) or set(ids) != set(order):
        return False, None, "skill ids vs pipeline_order mismatch"
    codes = []
    for s in skills:
        if not isinstance(s.get("code"), str) or not s["code"].strip():
            return False, None, "skill %s code empty" % s.get("id")
        codes.append(s["code"])
    cov = coverage_diff(codes, rep_code)
    ok = cov["sequence_equal"] and not cov["missing_lines"] and not cov["extra_lines"]
    if not ok:
        return False, cov, "coverage check failed"
    return True, cov, None


def run_composed(pid, code):
    out, code_ = common.r_run(code, PAPERS / pid, timeout=900)
    return common.extract_d(out), code_, out


def process_paper(pid, max_repairs, modes, force=False):
    rec_path = BACKTESTS / pid / "record.json"
    if rec_path.exists() and not force:
        try:
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
            if rec.get("status") in ("PASS", "FAIL", "SKIP"):
                return rec
        except Exception:
            pass

    target_d = target_d_of(pid)
    rec = {"paper_id": pid, "target_d": target_d, "status": "RUNNING",
           "extract_repairs": 0, "n_skills": 0, "reference_d": None,
           "backtests": {m: {"d": None, "abs_error": None, "pass": False,
                             "attempts": 0, "exit": None} for m in modes},
           "diagnostics": "", "wall_seconds": None}
    t0 = time.time()
    dd = PAPERS / pid
    rep_code = (dd / "clean.R").read_text(encoding="utf-8", errors="replace")

    def save_rec():
        rec["wall_seconds"] = round(time.time() - t0, 1)
        p = BACKTESTS / pid
        p.mkdir(parents=True, exist_ok=True)
        (p / "record.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1),
                                       encoding="utf-8")

    try:
        ref_d, ref_exit, ref_out = run_clean(pid)
        rec["reference_d"] = ref_d
        log("%s ref run d=%s exit=%s" % (pid, ref_d, ref_exit))

        # extraction + repair (verbatim coverage of clean.R — the mature part)
        # pre-authored shortcut: skills.json with "source":"human" that already
        # covers clean.R verbatim skips the LLM extraction loop.
        sess = None
        obj = common.load_skills(pid)
        cov = None
        if obj is not None and obj.get("source") == "human":
            ok, cov, err = validate_skills(pid, obj, rep_code)
            if ok:
                log("%s using pre-authored skills" % pid)
            else:
                log("%s pre-authored skills invalid (%s); falling back to LLM" % (pid, err))
                obj = None
        else:
            obj = None
        if obj is None:
            sess = Session(EXTRACT_SYSTEM, label="extract:" + pid)
            for attempt in range(1, max_repairs + 2):
                if attempt == 1:
                    reply = sess.ask(extract_user_msg(pid), max_tokens=30000)
                else:
                    reply = sess.ask(repair_user_msg(cov), max_tokens=30000)
                try:
                    obj = extract_json(reply)
                    ok, cov, err = validate_skills(pid, obj, rep_code)
                    if not ok:
                        rec["extract_repairs"] = attempt - 1
                        log("%s extract attempt %d failed: %s" % (pid, attempt, err))
                        if attempt > max_repairs:
                            raise RuntimeError("extraction coverage never OK: %s" % err)
                        continue
                    rec["extract_repairs"] = attempt - 1
                    break
                except Exception as e:
                    log("%s extract attempt %d parse/validate error: %s" % (pid, attempt, repr(e)))
                    cov = None
                    if attempt > max_repairs:
                        raise RuntimeError("extraction failed: %s" % repr(e))
                    sess.ask("你的输出无法解析为要求的 JSON 或校验失败：%s。请严格只输出 JSON 对象本身。"
                             % repr(e), max_tokens=30000)

        obj["paper_id"] = pid
        obj["reference_d"] = ref_d
        obj["target_d"] = target_d
        obj["coverage"] = {"sequence_equal": True, "checked_by": "runner"}
        rec["n_skills"] = len(obj["skills"])
        common.save_skills(pid, obj)
        log("%s extraction OK: %d skills, repairs=%d" % (pid, len(obj["skills"]), rec["extract_repairs"]))

        # backtest per mode (numeric-only gate)
        for mode in modes:
            bt_system = BACKTEST_SYSTEM_S if mode == "S" else BACKTEST_SYSTEM_L
            for attempt in range(1, max_repairs + 1):
                bt = Session(bt_system, label="backtest:%s:%s" % (pid, mode))
                reply = bt.ask(backtest_user_msg(pid, obj), max_tokens=30000)
                composed = strip_fence(reply)
                d_hat, exit_code, run_out = run_composed(pid, composed)
                err = abs(d_hat - target_d) if d_hat is not None else None
                rec["backtests"][mode].update(
                    {"d": d_hat, "abs_error": err,
                     "pass": (err is not None and err <= TOL),
                     "attempts": attempt, "exit": exit_code})
                (BACKTESTS / pid).mkdir(parents=True, exist_ok=True)
                (BACKTESTS / pid / ("backtest_%s.R" % mode)).write_text(composed, encoding="utf-8")
                (BACKTESTS / pid / ("backtest_%s_out.txt" % mode)).write_text(run_out, encoding="utf-8")
                save_rec()
                if rec["backtests"][mode]["pass"]:
                    log("%s backtest %s PASS d=%s err=%s (attempt %d)"
                        % (pid, mode, d_hat, err, attempt))
                    break
                log("%s backtest %s attempt %d fail: d=%s exit=%s"
                    % (pid, mode, attempt, d_hat, exit_code))
                if rec["extract_repairs"] >= max_repairs or sess is None:
                    break
                reply = sess.ask(backtest_fail_feedback(pid, d_hat, exit_code, run_out),
                                 max_tokens=30000)
                try:
                    obj2 = extract_json(reply)
                    ok, cov, err = validate_skills(pid, obj2, rep_code)
                    if not ok:
                        rec["extract_repairs"] += 1
                        continue
                    obj = obj2
                    obj["paper_id"] = pid
                    obj["reference_d"] = ref_d
                    obj["target_d"] = target_d
                    obj["coverage"] = {"sequence_equal": True, "checked_by": "runner"}
                    rec["extract_repairs"] += 1
                    rec["n_skills"] = len(obj["skills"])
                    common.save_skills(pid, obj)
                    log("%s re-extracted OK (repair %d)" % (pid, rec["extract_repairs"]))
                except Exception as e:
                    rec["extract_repairs"] += 1
                    log("%s re-extract parse error: %s" % (pid, repr(e)))

        passes = [m for m in modes if rec["backtests"][m]["pass"]]
        rec["status"] = "PASS" if passes else "FAIL"
        rec["pass_modes"] = passes
        rec["diagnostics"] = ""
        save_rec()
        log("%s FINAL %s modes_pass=%s" % (pid, rec["status"], passes))
        return rec
    except Exception as e:
        rec["status"] = "FAIL"
        rec["diagnostics"] = "exception: %s" % repr(e)
        save_rec()
        log("%s EXCEPTION %s" % (pid, repr(e)))
        return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", default=None)
    ap.add_argument("--papers-file", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-repairs", type=int, default=MAX_REPAIRS)
    ap.add_argument("--mode", default="both", choices=["S", "L", "both"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    modes = ["S", "L"] if a.mode == "both" else [a.mode]

    if a.paper:
        papers = [a.paper]
        workers = 1
    elif a.papers_file:
        papers = [ln.strip() for ln in open(a.papers_file, encoding="utf-8") if ln.strip()]
        workers = a.workers
    else:
        papers = common.eligible_papers()
        workers = a.workers
    log("stage1 exp9 start: %d papers, workers=%d, modes=%s" % (len(papers), workers, modes))

    def run(p):
        return process_paper(p, a.max_repairs, modes, force=a.force)

    results = common.pmap(run, papers, workers=workers)
    n_pass = sum(1 for ok, r in results if ok and isinstance(r, dict) and r.get("status") == "PASS")
    n_fail = sum(1 for ok, r in results if ok and isinstance(r, dict) and r.get("status") == "FAIL")
    log("stage1 exp9 done: PASS=%d FAIL=%d" % (n_pass, n_fail))
    for ok, r in results:
        if isinstance(r, dict) and r.get("status") != "PASS":
            log("  NONPASS %s: %s %s" % (r["paper_id"], r["status"], r["diagnostics"][:200]))
    summary = {"n_papers": len(papers), "pass": n_pass, "fail": n_fail,
               "modes": modes, "by_mode": {
                   m: sum(1 for ok, r in results if ok and isinstance(r, dict)
                          and r.get("backtests", {}).get(m, {}).get("pass"))
                   for m in modes}}
    (BACKTESTS / "stage1_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                                   encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
