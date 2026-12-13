# -*- coding: utf-8 -*-
"""exp10 backtest: feed the ENTIRE menu (or nothing = baseline) to the LLM,
unrestricted, no "skill" word, and score reproduction on the 5 test papers.

Round-2 (context fix): passes --ctx-spec specs9/blindA_<PID>.json so the LLM
sees the research question + full-column codebook instead of raw r_inspect.
"""
import json
import sys
from pathlib import Path

import pipeline_common as c
from pipeline_common import log

TEST = ["Wright_JournConflictRes_2016_W0GN", "Zunick_JournExpSocPsych_2017_zlw",
        "Altmann_JournLabEco_2012_WLkV", "Hurst_EvoHumanBehavior_2017_yypJ",
        "Alves_PsychologSci_2018_AvOr"]
MENUS = [a for a in sys.argv[1:] if not a.startswith("--")] or ["F1", "F2", "F3"]


def main():
    force = "--force" in sys.argv
    reps = 3
    for menu in MENUS:
        for pid in TEST:
            menu_path = c.MENUS / (menu + ".json")
            frags = (json.loads(menu_path.read_text(encoding="utf-8"))["fragments"]
                     if menu != "M0" else [])
            for rep in range(1, reps + 1):
                out = c.BACKTESTS / menu / ("%s__r%d.json" % (pid, rep))
                if out.exists() and not force:
                    continue
                log("backtest %s %s rep=%d (fragments=%d)" % (menu, pid, rep, len(frags)))
                cmd = ["/home/zhouqifan/miniconda3/bin/python", "evaluator.py",
                       "--menu", menu, "--paper", pid,
                       "--out", str(out), "--all", "--retry-wrong",
                       "--ctx-spec", "specs9/blindA_%s.json" % pid]
                import subprocess
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600,
                                   cwd="/home/zhouqifan/exp10")
                if out.exists():
                    res = json.loads(out.read_text(encoding="utf-8"))
                    log("  -> d=%s y=%.4f repairs=%s %s"
                        % (res["d_hat"], res["y"], res["repairs"],
                           "PASS" if res["y"] <= c.TOL else "fail"))
                else:
                    log("  -> FAILED: %s" % (r.stdout + r.stderr)[-200:])
    summary = {}
    for menu in MENUS:
        rows = []
        for pid in TEST:
            reps_res = []
            for rep in range(1, reps + 1):
                p = c.BACKTESTS / menu / ("%s__r%d.json" % (pid, rep))
                if p.exists():
                    r = json.loads(p.read_text(encoding="utf-8"))
                    reps_res.append({"rep": rep, "d": r["d_hat"], "y": r["y"],
                                     "pass": r["y"] <= c.TOL, "repairs": r["repairs"]})
            rows.append({"paper": pid, "runs": reps_res,
                         "hits": sum(1 for x in reps_res if x["pass"])})
        summary[menu] = rows
    (c.BACKTESTS / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                               encoding="utf-8")
    print(json.dumps({m: {"papers_with_hit": sum(1 for r in rs if r["hits"] > 0),
                          "total_hits": sum(r["hits"] for r in rs), "n": len(rs)}
                      for m, rs in summary.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
