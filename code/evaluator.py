# -*- coding: utf-8 -*-
"""exp10 evaluator: give the LLM a set of REFERENCE FRAGMENTS (never the word
"skill"), NO usage restrictions, coarse effect description, codebook, data.

CLI:
  python3 evaluator.py --menu M1 --paper PID --subset f1,f2 --out path/result.json [--max-repairs 5]
  python3 evaluator.py --menu M1 --paper PID --all --out path/result.json   (backtest: all fragments)
"""
import argparse
import json
import re
import time
from pathlib import Path

import pipeline_common as c
from pipeline_common import log, flash, strip_fence, r_run, extract_d, data_files, r_inspect, descs

SYSTEM = """你是统计分析师。任务：为给定论文的数据写一份完整可运行的 R 脚本，
复现该论文报告的效应量（cohen's d）。

【参考材料】下面会给出若干从多篇论文复现代码中提取出来的独立分析片段。
你可以参考、逐字照搬、改写或完全忽略它们；也完全可以自由使用你自己的统计知识。
没有任何使用限制，不需要覆盖所有片段。

【要求】
1. 脚本在论文数据目录内运行，数据文件名以【数据文件】为准。
2. 脚本末尾必须打印一行 cat(sprintf("COHENS_D %.6f", <值>))。
3. 输出只包含 R 代码（用 ```r 围栏包住），不要任何解释文字。"""


def user_msg(pid, fragments, ctx_spec=None):
    fl = data_files(pid)
    parts = [
        "【任务】写一份可运行 R 脚本，复现这篇论文报告的效应量（cohen's d）。",
    ]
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
        else:
            insp = r_inspect(pid)
            if len(insp) > 9000:
                insp = insp[:9000] + "\n[codebook truncated]"
            parts.append("【变量定义（codebook）】\n%s" % insp)
    else:
        insp = r_inspect(pid)
        if len(insp) > 9000:
            insp = insp[:9000] + "\n[codebook truncated]"
        parts.append("【变量定义（codebook）】\n%s" % insp)
    parts += [
        "【论文数据目录】/home/zhouqifan/solid1/papers/%s/（脚本将放在该目录内运行）" % pid,
        "【数据文件】%s" % (", ".join(f for f, _ in fl) or "(无)"),
        "【要计算的效应】%s" % descs().get(pid, "复现该论文报告的目标效应量，换算为 cohen's d"),
        "【参考分析片段】（共 %d 段，从多篇论文复现代码中提取，供你参考）" % len(fragments),
    ]
    for f in fragments:
        code = f.get("code", "")
        if len(code) > 2000:
            code = code[:2000] + "\n# [片段被 runner 截断]"
        parts.append("### 片段 %s（%s）%s\n%s\ncode:\n```r\n%s\n```"
                     % (f["id"], f.get("type", ""), f.get("name", ""),
                        f.get("description", ""), code))
    parts.append("【输出】完整 R 脚本（```r 围栏），末尾打印 COHENS_D。")
    return "\n\n".join(parts)


def feedback_msg(run_out, exit_code, d_wrong=None):
    lines = ["脚本未通过，问题如下："]
    if d_wrong is not None:
        lines.append("- 脚本能运行（d̂=%.4f），但 runner 判定未达标。请检查：统计口径（用的模型/样本/"
                     "换算）是否与目标效应描述一致，数据列选择是否正确。请调整分析规格后重试。"
                     % d_wrong)
    elif exit_code != 0:
        lines.append("- 运行失败 exit=%s，输出尾部：\n%s" % (exit_code, run_out[-600:]))
    else:
        lines.append("- 脚本运行了但没有打印 COHENS_D。输出尾部：\n%s" % run_out[-400:])
    lines.append("请修复后重新输出完整 R 脚本（```r 围栏）。")
    return "\n".join(lines)


def run_eval(pid, fragments, out_path, max_repairs, tag="eval", retry_wrong=False,
             ctx_spec=None):
    t0 = time.time()
    res = {"paper_id": pid, "fragment_ids": [f["id"] for f in fragments],
           "n_fragments": len(fragments), "d_hat": None, "run_exit": None,
           "repairs": 0, "wall_seconds": None, "y": c.PENALTY,
           "diagnostics": "", "target_d": c.target_d_of(pid)}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        for attempt in range(1, max_repairs + 2):
            if attempt == 1:
                reply = flash([{"role": "system", "content": SYSTEM},
                               {"role": "user", "content": user_msg(pid, fragments, ctx_spec)}],
                              max_tokens=16000)
            else:
                fb = feedback_msg(run_out, exit_code,
                                  d_wrong=(d if (d is not None and retry_wrong) else None))
                reply = flash([{"role": "system", "content": SYSTEM},
                               {"role": "user", "content": user_msg(pid, fragments, ctx_spec)},
                               {"role": "assistant", "content": "```r\n%s\n```" % code},
                               {"role": "user", "content": fb}],
                              max_tokens=16000)
            code = strip_fence(reply)
            (out_path.parent / ("composed_%s.R" % tag)).write_text(code, encoding="utf-8")
            run_out, exit_code = r_run(code, c.DATA / pid, timeout=600)
            d = extract_d(run_out)
            res["run_exit"] = exit_code
            res["repairs"] = attempt - 1
            (out_path.parent / ("run_out_%s.txt" % tag)).write_text(run_out, encoding="utf-8")
            if d is not None:
                res["d_hat"] = d
                res["y"] = abs(d - res["target_d"])
                res["diagnostics"] = ""
                if (not retry_wrong) or res["y"] <= c.TOL:
                    break
            if attempt > max_repairs:
                res["diagnostics"] = "max repairs"
                break
        else:
            res["diagnostics"] = "max repairs or no d"
        if res["d_hat"] is None:
            res["y"] = c.PENALTY
    except Exception as e:
        res["diagnostics"] = "exception: %s" % repr(e)
        res["y"] = c.PENALTY
    res["wall_seconds"] = round(time.time() - t0, 1)
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--menu", required=True)
    ap.add_argument("--paper", required=True)
    ap.add_argument("--subset", default="")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-repairs", type=int, default=c.MAX_REPAIRS)
    ap.add_argument("--retry-wrong", action="store_true")
    ap.add_argument("--ctx-spec", default="")
    a = ap.parse_args()
    menu = json.loads((c.MENUS / (a.menu + ".json")).read_text(encoding="utf-8"))
    frags = menu["fragments"]
    if not a.all:
        ids = set(x for x in a.subset.split(",") if x.strip())
        frags = [f for f in frags if f["id"] in ids]
    ctx_spec = None
    if a.ctx_spec:
        ctx_spec = json.loads(Path(a.ctx_spec).read_text(encoding="utf-8"))
    res = run_eval(a.paper, frags, Path(a.out), a.max_repairs,
                   tag=("all" if a.all else "sub"), retry_wrong=a.retry_wrong,
                   ctx_spec=ctx_spec)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
