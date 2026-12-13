# -*- coding: utf-8 -*-
"""Fallback codebook for papers whose clean.R read pattern wasn't auto-detected.
Hardcodes the primary data file per paper (verified from the directory listing),
reuses generate_codebook's column enumeration + LLM meaning generation.
Papers with no tabular data (hardcoded statistic / empty clean.R) get a note.
"""
import json
from pathlib import Path

import generate_codebook as cb
from pipeline_common import log

OUT = Path("/home/zhouqifan/solid1/codebooks")

FALLBACK = {
    "Baccara_AmEcoJourn_2014_RqVE": ["case_data_all.dta"],
    "Brough_JournConsRes_2016_9ey": ["Study 2 Data September 2015.csv"],
    "Christensen_EurJournPersonality_2018_8R9d": ["All samples merged and totaled_shared.sav"],
    "Desmond_Demography_2015_qQ9Z": ["MARS_Data.csv"],
    "Huijts_EurSocioRev_2013_OY3B": ["data.dta"],
    "Ku_JournEnvPsych_2014_YpZZ": ["study 1 revision_1.sav"],
    "Kuo_Demography_2016_JWzJ": ["Estimation Data - Kuo (JWzJ).csv"],
    "Ohtsubo_EvoHumanBehavior_2014_zlm2": ["Ohtsubo_et_al2014Study2a_sheet3.csv"],
    "Pastötter_Cognition_2013_EQxa": ["Data_Exp1.csv"],
}
SKIP = ["Bingham_Powell_CompPolitStu_2009_0PZl", "Clark_JournPoliEco_2009_e5rW",
        "Wilde_AmSocioRev_2010_4XLv", "Wlezien_CompPolitStu_2017_ByBk"]


def main():
    for pid, files in FALLBACK.items():
        op = OUT / (pid + ".json")
        if op.exists():
            continue
        cols, labels = cb.columns_of(pid, files)
        if not cols:
            log("fallback no cols: %s" % pid)
            continue
        meanings = cb.gen_meanings(cols, labels)
        codebook = [{"var": nm, "meaning": meanings.get(nm, "（列 %s）" % nm)}
                    for nm in cols]
        op.write_text(json.dumps({"paper_id": pid, "data_files": files,
                                  "codebook": codebook},
                                 ensure_ascii=False, indent=1), encoding="utf-8")
        log("fallback codebook %s: %d cols (%s)" % (pid, len(cols), files[0]))
    for pid in SKIP:
        op = OUT / (pid + ".json")
        if op.exists():
            continue
        op.write_text(json.dumps(
            {"paper_id": pid, "data_files": [], "codebook": [],
             "note": "无表格数据文件（clean.R 硬编码统计量或为空）"},
            ensure_ascii=False, indent=1), encoding="utf-8")
        log("skip (no tabular data): %s" % pid)
    print("done")


if __name__ == "__main__":
    main()
