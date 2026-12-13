# -*- coding: utf-8 -*-
"""Regenerate blindA codebook so it covers ALL columns of each test paper's
analysis data (the file(s) clean.R reads). Existing meanings are preserved;
only the newly-added columns get LLM-written meanings.
"""
import json
import sys
from pathlib import Path

import pipeline_common as c
from pipeline_common import flash, extract_json, r_run, DATA

TEST = {
    "Wright_JournConflictRes_2016_W0GN": ["Wright_Diehl_2014_JCR_1816-2001.tab"],
    "Zunick_JournExpSocPsych_2017_zlw": ["data.sav"],
    "Altmann_JournLabEco_2012_WLkV": ["Data_complete_JOLE_110527.dta"],
    "Hurst_EvoHumanBehavior_2017_yypJ": ["data.csv"],
    "Alves_PsychologSci_2018_AvOr": ["Exp1.csv", "Exp2.csv", "Exp3.csv"],
}

_READERS = {
    ".sav": "haven::read_sav", ".dta": "haven::read_dta", ".csv": "read.csv",
    ".xlsx": "readxl::read_excel", ".xls": "readxl::read_excel", ".rds": "readRDS",
    ".rdata": "function(f){e<-new.env();load(f,envir=e);get(ls(e)[1],e)}",
    ".rda": "function(f){e<-new.env();load(f,envir=e);get(ls(e)[1],e)}",
    ".tab": "read.delim", ".tsv": "read.delim", ".dat": "read.table",
    ".txt": "read.delim", ".por": "haven::read_por",
}

SPECS = Path("/home/zhouqifan/exp10/specs9")

SYS = """你是盲测规格编制会话（curator）。为论文数据集的【新增列】写"变量定义 codebook"。
规则：
1. 只为列出的列写 meaning，一列都不能漏，变量名必须与数据真实列名逐字一致。
2. 每个 meaning 一句：类型（分类/连续/计数/标识/二值）；编码或取值范围（若已知）；含义。
   中性描述——不要写它是不是控制变量/自变量/因变量，不要写模型名称，不要写任何数值统计量。
3. 对成套量表题项（如 DSM5_01..DSM5_23、MiniK_01..MiniK_20、comp1..comp20、bis1..bis30），
   每列单独一条，用简洁统一的模式写，例如"DSM-5 精神病理学症状量表第 N 题；分数越高症状越重"。
4. 参考既有 codebook 的文风，保持一致。
5. 只输出一个 JSON 对象：{"codebook": [{"var": "...", "meaning": "..."}, ...]}，不要任何解释。"""


def columns_of(pid, files):
    """Return ordered union of column names and a {col: label_text} dict."""
    order = []
    seen = set()
    labels = {}
    for fname in files:
        ext = "." + fname.rsplit(".", 1)[-1].lower()
        rd = _READERS.get(ext)
        if rd is None:
            continue
        fq = str(DATA / pid / fname).replace("'", "\\'")
        code = (
            "suppressMessages({library(haven);library(readr);library(readxl)});\n"
            "d <- tryCatch(%s('%s'), error=function(e) NULL);\n"
            "if (is.null(d)) { cat('READ_FAIL\\n'); quit(status=0); }\n"
            "if (!is.data.frame(d)) { cat('NONTAB\\n'); quit(status=0); }\n"
            "cat('COLS ', paste(names(d), collapse='|'), '\\n', sep='');\n"
            "for (nm in names(d)) { x <- d[[nm]]; lab <- attr(x,'labels'); "
            "if (!is.null(lab) && length(lab)>0) { "
            "cat('LABELS ', nm, ' :: ', paste(names(lab), unname(lab), sep='=', collapse=' ; '), '\\n', sep=''); } }\n"
        ) % (rd, fq)
        out, rc = r_run(code, DATA / pid, timeout=180)
        if rc != 0 or "READ_FAIL" in out or "NONTAB" in out or "COLS " not in out:
            continue
        for line in out.splitlines():
            if line.startswith("COLS "):
                for nm in line[5:].split("|"):
                    nm = nm.strip()
                    if nm and nm not in seen:
                        seen.add(nm)
                        order.append(nm)
            elif line.startswith("LABELS "):
                # "LABELS nm :: k=v ; k=v"
                body = line[len("LABELS "):]
                nm, _, labtxt = body.partition(" :: ")
                labels[nm.strip()] = labtxt.strip()
    return order, labels


def curate(pid):
    spec = json.loads((SPECS / ("blindA_%s.json" % pid)).read_text(encoding="utf-8"))
    existing = {v["var"]: v["meaning"] for v in spec.get("codebook", [])}
    cols, labels = columns_of(pid, TEST[pid])
    todo = [nm for nm in cols if nm not in existing]
    print("[%s] total=%d existing=%d todo=%d" % (pid, len(cols), len(existing), len(todo)),
          flush=True)
    if todo:
        lablines = "\n".join("  %s" % nm + ("  [标签: %s]" % labels[nm] if nm in labels else "")
                             for nm in todo)
        user = (
            "论文：%s\n" % spec.get("title", pid) +
            "研究问题（供你理解领域，注意 codebook 本身要中性）：%s\n" % spec.get("research_question", "") +
            "既有 codebook（保持文风一致）：\n" +
            "\n".join("  %s : %s" % (k, v) for k, v in existing.items()) +
            "\n\n需要补充描述的新增列（逐列写 meaning）：\n%s\n" % lablines +
            "\n请输出 JSON：{\"codebook\":[{\"var\":\"...\",\"meaning\":\"...\"}, ...]}，覆盖上面全部新增列。"
        )
        reply = flash([{"role": "system", "content": SYS},
                       {"role": "user", "content": user}], max_tokens=16000)
        try:
            new_cb = extract_json(reply)["codebook"]
        except Exception as e:
            print("[%s] parse fail: %r" % (pid, e), flush=True)
            new_cb = []
        new_map = {v["var"]: v["meaning"] for v in new_cb}
        missing = [nm for nm in todo if nm not in new_map]
        if missing:
            print("[%s] LLM missed %d cols, filling fallback" % (pid, len(missing)), flush=True)
            for nm in missing:
                new_map[nm] = ("数值/分类变量；列名 %s（量表/题目类列，含义待补全）" % nm)
        for nm in todo:
            existing[nm] = new_map.get(nm, "数值/分类变量；列名 %s" % nm)
    # rebuild codebook in data column order
    spec["codebook"] = [{"var": nm, "meaning": existing[nm]} for nm in cols]
    # also keep any columns that existed in spec but not in data? drop them (they're not in data)
    (SPECS / ("blindA_%s.json" % pid)).write_text(
        json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[%s] wrote codebook with %d entries" % (pid, len(spec["codebook"])), flush=True)


def main():
    pids = sys.argv[1:] or list(TEST.keys())
    for pid in pids:
        curate(pid)
    print("done")


if __name__ == "__main__":
    main()
