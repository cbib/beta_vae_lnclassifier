"""Numbers quoted in the paper, computed from the interpretability CSVs of one release.

build(exp_dir, release) -> (numbers dict, input paths); write(...) saves paper_numbers.json.
Every number reuses the loaders of the figure modules, so text and figures cannot disagree.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import ablations, frechet, interpretability_main as im, latent_probing as lp, patching


def _r(x, nd=6):
    return None if x is None or pd.isna(x) else round(float(x), nd)


def _top(series, n, high=True):
    """[(display name, value)] of the n largest (or smallest) entries of a subgroup-indexed series."""
    s = series.sort_values(ascending=not high).head(n)
    return [[im.display_name(k), _r(v)] for k, v in s.items()]


def _ablation(exp_dir):
    paths = ablations.ablation_paths(exp_dir)
    sub = ablations.load_drops(paths["subgroup"], ["token_zero", "feature_zero"])
    res = ablations.load_drops(paths["residual"], ["residual_zero"])
    ablations.check_same([("subgroup ablation", sub), ("residual ablation", res)])
    out, inputs = {}, [paths["subgroup"], paths["residual"]]
    for mode, n in (("token_zero", 3), ("feature_zero", 4), ("residual_zero", 3)):
        m = ablations.summarize(pd.concat([sub, res]))
        m = m[m["mode"] == mode].set_index("subgroup")["mean"]
        out[mode] = {"top": _top(m, n), "max": _r(m.max()), "median": _r(m.median())}
    test = ablations.paired_test(sub[sub["mode"] == "feature_zero"], res)
    out["residual_vs_feature"] = {"n_q05": int((test["q_value_bh"] < 0.05).sum()),
                                  "min_q": _r(test["q_value_bh"].min())}
    if paths["input"].exists():
        inp = ablations.load_drops(paths["input"], ["zero", "mean", "permute"])
        m = ablations.summarize(inp)
        out["input"] = {mode: {"top": _top(g.set_index("subgroup")["mean"], 2), "median": _r(g["mean"].median())}
                        for mode, g in m.groupby("mode")}
        inputs.append(paths["input"])
    return out, inputs


def _probing(exp_dir):
    p = lp.probing_paths(exp_dir)
    probe = lp.read(p["probing"], ["confound", "mean_r2", "std_r2"]).set_index("confound")
    red = lp.read(p["redundancy"], ["subgroup", "mean_r2"])
    raw = lp.read(p["raw"], ["subgroup", "mean_align"]).set_index("subgroup")["mean_align"]
    res = lp.read(p["residual"], ["subgroup", "mean_align"]).set_index("subgroup")["mean_align"].reindex(raw.index)
    st = lp.read(p["stats"], ["subgroup", "q_value_bh"])
    probing = {k: {"mean": _r(r.mean_r2), "sd": _r(r.std_r2)} for k, r in probe.iterrows()}
    redundancy = {"top": _top(red.set_index("subgroup")["mean_r2"], 2), "n_q05": len(lp.starred(red))}
    align = {"raw_mean": _r(raw.mean()), "residual_mean": _r(res.mean()), "n_subgroups": int(len(raw)),
             "n_rise_signed": int((res > raw).sum()), "n_rise_abs": int((res.abs() > raw.abs()).sum()),
             "n_q05": int((st["q_value_bh"] < 0.05).sum()), "min_q": _r(st["q_value_bh"].min())}
    return probing, redundancy, align, list(p.values())


def _frechet_block(paths):
    df = frechet.load(paths["frechet"], paths["pattern_raw"])
    flag = df[frechet.flagged(df)]
    return {"n_subgroups": int(len(df)), "top": [[im.display_name(r.subgroup), _r(r.frechet_dist)]
                                                  for r in df.head(3).itertuples()],
            "flagged": [im.display_name(s) for s in flag["subgroup"]]}


def _main_patching(pat):
    s = pat.set_index("subgroup")
    return {"iia_top": _top(s["iia_overall"], 2), "symmetry_top": _top(s["symmetry_score"], 2)}


def _scopes(exp_dir):
    p = patching.patching_paths(exp_dir)
    m, c = patching.load_scopes(p["matched"]), patching.load_scopes(p["controls"])
    out = {"block_iia": {r.patch_scope: _r(r.iia) for r in m[m["patch_mode"] == "block"].itertuples()},
           "all_iia": _r(m.loc[m["patch_mode"] == "all", "iia"].max()), "controls": {}}
    for mode, g in c.groupby("patch_mode"):
        out["controls"][mode] = {"max_iia": _r(g["iia"].max()), "max_sym": _r(g["sym"].max())}
    out["single_max_iia"] = _r(m.loc[m["patch_mode"] == "single", "iia"].max())
    inputs = [p["matched"], p["controls"]]
    if p["joint"].exists():
        joint, sizes = patching.load_joint(p["joint"])
        out["joint_controls"] = {k: {int(n): _r(mean[n]) for n in sizes} for k, (mean, _) in joint.items()}
        inputs.append(p["joint"])
    return out, inputs


def _joint(greedy):
    held = "iia_joint_heldout" in greedy.columns
    cols = {"joint": "iia_joint_heldout" if held else "iia_joint",
            "null": "iia_additive_expected_heldout" if held else "iia_additive_expected"}
    if "iia_logit_additive_heldout" in greedy.columns:
        cols["logit"] = "iia_logit_additive_heldout"
    s = greedy.groupby("step")[list(cols.values())].mean().rename(columns={v: k for k, v in cols.items()})
    ref = "logit" if "logit" in s else "null"
    n_folds = int(greedy["fold"].nunique())
    picks = {}
    for st in (1, 2):
        vc = greedy.loc[greedy["step"] == st, "added_subgroup"].value_counts()
        picks[str(st)] = {"subgroup": im.display_name(vc.index[0]), "folds": int(vc.iloc[0])}
    return {"n_folds": n_folds, "reference": ref, "heldout": held,
            "by_step": {int(k): {c: _r(v) for c, v in r.items()} for k, r in s.iterrows()},
            "last_step": int(s.index.max()), "last_gap": _r(s["joint"].iloc[-1] - s[ref].iloc[-1]),
            "selected": picks}


def build(exp_dir, release):
    """(numbers, inputs): all quoted numbers of one release; a missing input stops the run."""
    paths = im.input_paths(exp_dir)
    df, pat, greedy = im.load_inputs(paths)
    abl, abl_in = _ablation(exp_dir)
    probing, redundancy, align, lp_in = _probing(exp_dir)
    scopes, sc_in = _scopes(exp_dir)
    numbers = {"release": int(release), "n_subgroups": int(len(df)), "ablation": abl, "probing": probing,
               "redundancy": redundancy, "alignment": align, "frechet": _frechet_block(paths),
               "patching": {**_main_patching(pat), **scopes}, "joint": _joint(greedy)}
    return numbers, [*paths.values(), *abl_in, *lp_in, *sc_in]


def write(numbers, out_dir):
    """Save numbers as out_dir/paper_numbers.json; return the path."""
    path = Path(out_dir) / "paper_numbers.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(numbers, indent=2) + "\n")
    return path