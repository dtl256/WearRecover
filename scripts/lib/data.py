"""Load processed NHANES 2011-2014 minute arrays and participant covariates."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .repro import p

AGE_GROUPS = [(20, 39), (40, 59), (60, 200)]


def load_arrays(cfg: dict, unknown_as_wear: bool | None = None, wear_source: str = "predm",
                steps_source: str = "scssl") -> dict:
    z = np.load(p(cfg["paths"]["processed"]) / "arrays_2011_2014.npz")
    d = {k: z[k] for k in z.files}
    if unknown_as_wear is False or wear_source != "predm":
        if wear_source == "troiano":
            obs = d["troiano"] & ~d["flag"]
        else:
            codes = [1, 2] if unknown_as_wear is False else cfg["wear"]["observed_codes"]
            obs = np.isin(d["predm"], codes) & ~d["flag"]
        obs &= d["present"][:, :, None]
        d["obs"] = obs
    if steps_source == "vsrev":
        d["steps"] = d["vsrev"]
    return d


def load_covariates(cfg: dict) -> pd.DataFrame:
    cov = pd.read_csv(p(cfg["paths"]["processed"]) / "covariates_2011_2014.tsv", sep="\t")
    cov = cov.rename(columns={"age_in_years_at_screening": "age", "data_release_cycle": "cycle_pn",
                              "full_sample_2_year_mec_exam_weight": "wt_mec2"})
    cov["female"] = (cov.RIAGENDR == 2).astype(int)
    cov["age_group"] = pd.cut(cov.age, [19, 39, 59, 200], labels=["20-39", "40-59", "60+"]).astype(str)
    lo, hi = cfg["pir_groups"]
    cov["pir_group"] = np.select([cov.INDFMPIR <= lo, cov.INDFMPIR >= hi, cov.INDFMPIR.notna()],
                                 ["<=1.3", ">=3.5", "1.3-3.5"], default="missing")
    edu = {1: "<HS", 2: "<HS", 3: "HS", 4: "Some college", 5: "College+"}
    cov["education"] = cov.DMDEDUC2.map(edu).fillna("missing")
    race = {1: "Mexican American", 2: "Other Hispanic", 3: "NH White", 4: "NH Black", 6: "NH Asian",
            7: "Other/multiracial"}
    cov["race"] = cov.RIDRETH3.map(race).fillna("missing")
    cov["bmi_group"] = pd.cut(cov.BMXBMI, [0, 25, 30, 100], labels=["<25", "25-30", ">=30"]).astype(str)
    cov.loc[cov.BMXBMI.isna(), "bmi_group"] = "missing"
    srh = {1: "Excellent/very good", 2: "Excellent/very good", 3: "Good", 4: "Fair/poor", 5: "Fair/poor"}
    cov["health"] = cov.HSD010.map(srh).fillna("missing")
    cov["wt_mec4"] = cov.wt_mec2 / 2.0
    cov["stratum"] = cov.masked_variance_pseudo_stratum
    cov["psu"] = cov.masked_variance_pseudo_psu
    return cov


def truth_steps(x: np.ndarray) -> np.ndarray:
    """Mean daily steps over the 7 analysed days. x: (B,7,1440)."""
    return x.sum((1, 2)) / x.shape[1]


def peak30(x: np.ndarray) -> np.ndarray:
    """Mean over days of the mean of the 30 highest minutes (steps/min). x: (B,7,1440)."""
    top = np.partition(x, -30, axis=2)[:, :, -30:]
    return top.mean(2).mean(1)
