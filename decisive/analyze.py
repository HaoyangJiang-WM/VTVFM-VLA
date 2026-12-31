#!/usr/bin/env python3
"""Pre-registered analysis. Gives no p-values or verdict until every planned episode is present."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decisive.protocol import PROTOCOL as P, head_seed_for, protocol_hash


def load(out):
    rows = [json.loads(x) for f in sorted((Path(out) / "episodes").glob("*.jsonl")) for x in f.read_text().splitlines()]
    table = {}
    for r in rows:
        k = (r["arm"], r["suite"], r["task"], r["init"])
        if k in table:
            raise ValueError(f"duplicate episode {k}")
        if r["head_seed"] != head_seed_for(r["task"], r["init"]):
            raise ValueError(f"wrong head seed in {k}")
        table[k] = r
    if len({r["protocol"] for r in rows}) > 1 or any(r["protocol"] != protocol_hash() for r in rows):
        raise ValueError("episodes do not match the current protocol")
    return table


def arrays(table, field):
    """arm -> [suite, task, init]"""
    return {a: np.array([[[table[a, s, t, i][field] for i in range(P["n_init"])] for t in range(P["n_tasks"])]
                         for s in P["suites"]], dtype=float) for a in P["arms"]}


def bootstrap(d, fn=np.mean):
    """Resample init states within each suite x task cell, keeping arms paired."""
    rng = np.random.default_rng(P["analysis"]["bootstrap_seed"])
    vals = []
    for _ in range(P["analysis"]["bootstrap"]):
        idx = rng.integers(0, d.shape[2], d.shape)
        vals.append(fn(np.take_along_axis(d, idx, axis=2)))
    return [float(x) for x in np.quantile(vals, [0.025, 0.975])]


def compare(y, a, b):
    d = y[a] - y[b]
    wins, losses = int((d > 0).sum()), int((d < 0).sum())
    seeds = np.array([[head_seed_for(t, i) for i in range(d.shape[2])] for t in range(d.shape[1])])
    return {"diff_pp": 100 * d.mean(), "ci95_pp": [100 * x for x in bootstrap(d)], "wins": wins, "losses": losses,
            "p_mcnemar_two_sided": binomtest(wins, wins + losses).pvalue if wins + losses else 1.0,
            "per_suite_pp": {s: 100 * d[i].mean() for i, s in enumerate(P["suites"])},
            "per_head_seed_pp": {str(s): 100 * d[:, seeds == s].mean() for s in P["train_seeds"]}}


def analyze(table):
    planned = len(P["arms"]) * len(P["suites"]) * P["n_tasks"] * P["n_init"]
    if len(table) != planned:
        return {"verdict": "INCOMPLETE", "episodes": len(table), "planned": planned}
    y, A = arrays(table, "success"), P["analysis"]
    primary = {c: compare(y, A["treatment"], c) for c in A["co_primary"]}
    ok = {c: bool(r["p_mcnemar_two_sided"] < A["alpha"] and r["ci95_pp"][0] > 0) for c, r in primary.items()}
    inter = y["eb2_guide"] - y["eb2"] - y["seqguide"] + y["euler"]
    d2 = arrays(table, "d2")
    ref = d2["euler"].mean((1, 2))
    return {
        "verdict": "SUPPORTED" if all(ok.values()) else "NOT SUPPORTED",
        "episodes": planned, "protocol": protocol_hash(),
        "success_pct": {a: {"pooled": 100 * v.mean(), **{s: 100 * v[i].mean() for i, s in enumerate(P["suites"])}} for a, v in y.items()},
        "co_primary": primary, "co_primary_pass": ok,
        "secondary_uncorrected": {
            "synergy_pp": {"diff_pp": 100 * inter.mean(), "ci95_pp": [100 * x for x in bootstrap(inter)]},
            "seqguide_vs_euler": compare(y, "seqguide", "euler"), "eb2_vs_euler": compare(y, "eb2", "euler"),
            "eb2_vs_readout": compare(y, "eb2", "readout"),
            "d2_change_vs_euler_pct": {a: {s: 100 * (v[i].mean() / ref[i] - 1) for i, s in enumerate(P["suites"])} for a, v in d2.items()}},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results" / "decisive"))
    out = ap.parse_args().out
    report = analyze(load(out))
    text = json.dumps(report, indent=2)
    print(text)
    if report["verdict"] != "INCOMPLETE":
        (Path(out) / "report.json").write_text(text)


if __name__ == "__main__":
    main()
