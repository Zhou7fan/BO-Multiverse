# -*- coding: utf-8 -*-
"""Generate a full-column codebook (every column + a meaning) for EVERY paper in
~/solid1/papers. Detects the data file(s) read by clean.R, enumerates columns and
value labels, then LLM-writes a one-line meaning per column. Saves to
~/solid1/codebooks/<pid>.json (idempotent: skips already-done papers).
"""
import json
import re
from pathlib import Path

import pipeline_common as c
from pipeline_common import flash, extract_json, log, r_run, DATA

PAPERS = Path("/home/zhouqifan/solid1/papers")
OUT = Path("/home/zhouqifan/solid1/codebooks")
OUT.mkdir(parents=True, exist_ok=True)

_READERS = {
    ".sav": "haven::read_sav", ".dta": "haven::read_dta", ".csv": "read.csv",
    ".xlsx": "readxl::read_excel", ".xls": "readxl::read_excel", ".rds": "readRDS",
    ".rdata": "function(f){e<-new.env();load(f,envir=e);get(ls(e)[1],e)}",
    ".rda": "function(f){e<-new.env();load(f,envir=e);get(ls(e)[1],e)}",
    ".tab": "read.delim", ".tsv": "read.delim", ".dat": "read.table",
    ".txt": "read.delim", ".por": "haven::read_por",
}
_EXT = set(_READERS)

SYS = """你是数据 codebook 编制会话。给论文数据集的【每一列】写一句"变量定义"。
规则：
1. 每一列一条，变量名必须与数据真实列名逐字一致，一列都不能漏。
2. meaning 写一句：类型（分类/连续/计数/标识/二值）+ 编码或取值范围（若已知，如 0/1、1-7 分）+ 中性含义。
3. 只描述这一列本身代表什么，不写模型、不写论文结论、不写"这是控制变量/因变量"。
4. 对成套量表题项（如 DSM5_01..DSM5_23、MiniK_01..MiniK_20），用简洁统一模式，例如"DSM-5 精神病理学症状量表第 N 题；分数越高症状越重"。
5. 只输出 JSON 对象：{"codebook": [{"var": "...", "meaning": "..."}, ...]}，顺序与输入一致，不要任何解释。"""


def find_data_files(pid):
    clean = (PAPERS / pid / "clean.R").read_text(encoding="utf-8", errors="replace")
    pat = re.compile(
        r'(?:read[._]?[a-zA-Z0-9_]*|fread|load|readRDS)\s*\(\s*["\']([^"\']+)["\']')
    found = pat.findall(clean)
    seen = set()
    out = []
    for f in found:
        f = f.strip()
        if f and f not in seen and (PAPERS / pid / f).exists():
            seen.add(f)
            out.append(f)
    return out


def columns_of(pid, files):
    order = []
    seen = set()
    labels = {}
    for fname in files:
        ext = "." + fname.rsplit(".", 1)[-1].lower()
        rd = _READERS.get(ext)
        if rd is None:
            continue
        fq = str(PAPERS / pid / fname).replace("'", "\\'")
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
        out, rc = r_run(code, PAPERS / pid, timeout=180)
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
                body = line[len("LABELS "):]
                nm, _, labtxt = body.partition(" :: ")
                labels[nm.strip()] = labtxt.strip()
    return order, labels


def gen_meanings(cols, labels, batch=25):
    out_map = {}
    for i in range(0, len(cols), batch):
        chunk = cols[i:i + batch]
        lines = []
        for nm in chunk:
            lab = ("  [标签: %s]" % labels[nm]) if nm in labels else ""
            lines.append("  %s%s" % (nm, lab))
        user = ("请为下面 %d 列各写一句变量定义，输出 JSON：\n%s\n"
                % (len(chunk), "\n".join(lines)))
        try:
            reply = flash([{"role": "system", "content": SYS},
                           {"role": "user", "content": user}], max_tokens=8000)
            cb = extract_json(reply)["codebook"]
        except Exception as e:
            log("codebook batch fail @%d: %r" % (i, e))
            cb = []
        for v in cb:
            if isinstance(v, dict) and v.get("var"):
                out_map[v["var"]] = v.get("meaning", "")
    return out_map


def main():
    pids = sorted(d.name for d in PAPERS.iterdir() if (d / "clean.R").exists())
    done = 0
    for pid in pids:
        op = OUT / (pid + ".json")
        if op.exists():
            continue
        files = find_data_files(pid)
        if not files:
            log("no data files: %s" % pid)
            continue
        cols, labels = columns_of(pid, files)
        if not cols:
            log("no columns: %s" % pid)
            continue
        meanings = gen_meanings(cols, labels)
        codebook = [{"var": nm, "meaning": meanings.get(nm, "（列 %s）" % nm)}
                    for nm in cols]
        op.write_text(json.dumps({"paper_id": pid, "data_files": files,
                                  "codebook": codebook},
                                 ensure_ascii=False, indent=1), encoding="utf-8")
        done += 1
        log("codebook %s: %d cols (%d files)" % (pid, len(cols), len(files)))
    print(json.dumps({"done": done, "total": len(pids)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
