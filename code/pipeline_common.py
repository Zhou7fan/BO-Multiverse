# -*- coding: utf-8 -*-
"""exp10 / solid1-round-2 common infra. Data lives in ~/solid1/papers.

New protocol (user directive):
- prompts must NOT use the word "skill"; fragments are "参考分析片段".
- LLM is NEVER restricted to given functions.
"""
import json
import math
import os
import re
import subprocess
import time
import threading
from pathlib import Path

import requests

HERE = Path("/home/zhouqifan/exp10")
DATA = Path("/home/zhouqifan/solid1/papers")
MULBO = Path("/home/zhouqifan/mulbo")
CFG = json.loads((MULBO / "config.json").read_text(encoding="utf-8"))
API_URL = CFG["base_url"].rstrip("/") + "/chat/completions"
HEADERS = {"Authorization": "Bearer %s" % CFG["api_key"],
           "Content-Type": "application/json"}
RSCRIPT = "/home/zhouqifan/miniconda3/envs/r/bin/Rscript"
MENUS = HERE / "menus"
BACKTESTS = HERE / "backtests"
BO = HERE / "bo"
SPECS = HERE / "specs"
LOGS = HERE / "logs"
for d in (MENUS, BACKTESTS, BO, SPECS, LOGS):
    d.mkdir(parents=True, exist_ok=True)

TOL = 0.05
PENALTY = 10.0
MAX_REPAIRS = 5

_lock = threading.Lock()


def log(msg):
    line = "[%s] %s" % (time.strftime("%m-%d %H:%M:%S"), msg)
    with _lock:
        with open(LOGS / "pipeline.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")
    print(line, flush=True)


# --------------------------------------------------------------------- #
# metadata
# --------------------------------------------------------------------- #
_split = None
_descs = None
_papers_meta = None


def split():
    global _split
    if _split is None:
        _split = json.loads((HERE / "split10.json").read_text(encoding="utf-8"))
    return _split


def descs():
    global _descs
    if _descs is None:
        _descs = json.loads((HERE / "descs.json").read_text(encoding="utf-8"))
    return _descs


def papers_meta():
    global _papers_meta
    if _papers_meta is None:
        _papers_meta = {}
        for line in (MULBO / "corpus" / "papers.jsonl").read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            _papers_meta[d["paper_id"]] = d
    return _papers_meta


def target_d_of(pid):
    man = DATA / pid / "manifest.json"
    if man.exists():
        return json.loads(man.read_text(encoding="utf-8-sig")).get("target_d")
    return papers_meta().get(pid, {}).get("target_d")


# --------------------------------------------------------------------- #
# flash client
# --------------------------------------------------------------------- #
def flash(messages, max_tokens=None, temperature=None, model=None):
    payload = {
        "model": model or CFG["model"],
        "messages": messages,
        "temperature": CFG.get("temperature", 0.2) if temperature is None else temperature,
        "max_tokens": max_tokens or CFG.get("max_tokens", 8000),
        "stream": False,
    }
    if CFG.get("reasoning_effort") is not None:
        payload["reasoning_effort"] = CFG["reasoning_effort"]
    last = None
    for attempt in range(1, CFG.get("max_retries", 4) + 1):
        try:
            r = requests.post(API_URL, headers=HEADERS, json=payload,
                              timeout=CFG.get("timeout", 600))
            if r.status_code != 200:
                raise RuntimeError("HTTP %d: %s" % (r.status_code, r.text[:300]))
            j = r.json()
            return j["choices"][0]["message"]["content"]
        except Exception as e:
            last = e
            if attempt < CFG.get("max_retries", 4):
                time.sleep(min(2 ** attempt, 30))
    raise RuntimeError("flash failed: %r" % last)


def strip_fence(text):
    t = text.strip()
    t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
    t = re.sub(r"\s*```\s*$", "", t)
    return t.strip()


def extract_json(text):
    t = text.strip()
    s, e = t.find("{"), t.rfind("}")
    if s < 0 or e < s:
        raise ValueError("no JSON object found")
    return json.loads(t[s:e + 1])


# --------------------------------------------------------------------- #
# R helpers
# --------------------------------------------------------------------- #
_READERS = {
    ".sav": "haven::read_sav", ".dta": "haven::read_dta", ".csv": "read.csv",
    ".xlsx": "readxl::read_excel", ".xls": "readxl::read_excel", ".rds": "readRDS",
    ".rdata": "function(f){e<-new.env();load(f,envir=e);get(ls(e)[1],e)}",
    ".rda": "function(f){e<-new.env();load(f,envir=e);get(ls(e)[1],e)}",
    ".tab": "read.delim", ".tsv": "read.delim", ".dat": "read.table",
}
_DATA_EXT = {".sav", ".dta", ".csv", ".xlsx", ".xls", ".rds", ".rdata", ".rda",
             ".tsv", ".txt", ".dat", ".por", ".tab"}


def data_files(pid):
    out = []
    for f in sorted(os.listdir(DATA / pid)):
        p = DATA / pid / f
        if p.is_file() and Path(f).suffix.lower() in _DATA_EXT:
            try:
                out.append((f, p.stat().st_size))
            except OSError:
                out.append((f, 0))
    return out


def r_run(code, workdir, timeout=600, env=None):
    import uuid
    script = Path(workdir) / ("flash_run_%s.R" % uuid.uuid4().hex[:10])
    Path(workdir).mkdir(parents=True, exist_ok=True)
    full = ('options(error = function() { cat("\\nERROR_RUNTIME\\n"); q(status = 1) })\n'
            'tryCatch({\n%s\n}, error = function(e) { '
            'cat("\\nERROR_RUNTIME ", conditionMessage(e), "\\n", sep=""); q(status = 1) })\n' % code)
    script.write_text(full, encoding="utf-8")
    try:
        e = dict(os.environ)
        if env:
            e.update(env)
        p = subprocess.run([RSCRIPT, "--vanilla", str(script)],
                           capture_output=True, text=True, timeout=timeout, cwd=str(workdir), env=e)
        return (p.stdout + "\n" + p.stderr), p.returncode
    except subprocess.TimeoutExpired:
        return "TIMEOUT", -1
    except Exception as ex:
        return "ERR %s" % ex, -1
    finally:
        try:
            script.unlink()
        except OSError:
            pass


_COHENS_RE = re.compile(r"COHENS_D\s+(-?[0-9.eE]+)")


def extract_d(out):
    m = _COHENS_RE.search(out)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def r_inspect(pid, max_files=6, max_out=6000):
    parts = []
    for fname, _ in data_files(pid)[:max_files]:
        ext = Path(fname).suffix.lower()
        rd = _READERS.get(ext)
        if rd is None:
            continue
        fq = str(DATA / pid / fname).replace("'", "\\'")
        code = (
            "suppressMessages({library(haven);library(readr);library(readxl)});\n"
            "d <- %s('%s');\n"
            "cat('FILE', '%s', 'DIM', nrow(d), ncol(d), '\\n');\n"
            "cat(paste(names(d), collapse='|'), '\\n');\n"
            "for (nm in names(d)) { x <- d[[nm]]; "
            "if (inherits(x,'haven_labelled')) { lab <- attr(x,'labels'); "
            "cat('LABELS', nm, ':', paste(names(lab), unname(lab), sep='=', collapse='; '), '\\n'); } }\n"
        ) % (rd, fq, fname)
        out, _ = r_run(code, DATA / pid, timeout=240)
        parts.append(out[:max_out])
    return "\n".join(parts)


def pmap(fn, items, workers=8):
    results = [None] * len(items)
    import concurrent.futures as cf

    def _run(idx_item):
        i, it = idx_item
        try:
            return i, True, fn(it)
        except Exception as e:
            return i, False, repr(e)

    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for i, ok, val in ex.map(_run, enumerate(items)):
            results[i] = (ok, val)
    return results
