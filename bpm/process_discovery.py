"""Q2 - Process discovery with the alpha, heuristics and inductive miners (pm4py).

Each miner is run on two versions of the log:
  * ``raw``      the log as given (events without a timestamp are dropped,
                 truncated timestamps are used as they are)
  * ``repaired`` the log after the timestamp repair of Q5
and the resulting Petri nets are scored with token-based replay.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pm4py

from .data_loader import ROOT, to_pm4py

FIGURES_DIR = ROOT / "results" / "figures"

MINERS = {
    "alpha": pm4py.discover_petri_net_alpha,
    "heuristics": pm4py.discover_petri_net_heuristics,
    "inductive": pm4py.discover_petri_net_inductive,
}


@dataclass
class MinedModel:
    miner: str
    log_name: str
    net: object
    im: object
    fm: object
    metrics: dict
    image: Path | None = None


def variants_table(log: pd.DataFrame) -> pd.DataFrame:
    variants = pm4py.get_variants(log)
    rows = [{"variant": " -> ".join(v), "cases": n if isinstance(n, int) else len(n)}
            for v, n in variants.items()]
    return pd.DataFrame(rows).sort_values("cases", ascending=False).reset_index(drop=True)


def evaluate_model(log: pd.DataFrame, net, im, fm) -> dict:
    fit = pm4py.fitness_token_based_replay(log, net, im, fm)
    prec = pm4py.precision_token_based_replay(log, net, im, fm)
    from pm4py.algo.evaluation.generalization import algorithm as gen_eval
    from pm4py.algo.evaluation.simplicity import algorithm as simp_eval

    return {
        "fitness": round(fit["log_fitness"], 4),
        "perc_fit_traces": round(fit["perc_fit_traces"], 2),
        "precision": round(prec, 4),
        "generalization": round(gen_eval.apply(log, net, im, fm), 4),
        "simplicity": round(simp_eval.apply(net), 4),
        "places": len(net.places),
        "transitions": len(net.transitions),
        "arcs": len(net.arcs),
        "sound": bool(pm4py.check_soundness(net, im, fm)[0]),
    }


def mine(df: pd.DataFrame, log_name: str, ts_column: str = "ts",
         save_images: bool = True) -> list[MinedModel]:
    log = to_pm4py(df, ts_column)
    models = []
    for name, miner in MINERS.items():
        net, im, fm = miner(log)
        model = MinedModel(name, log_name, net, im, fm, evaluate_model(log, net, im, fm))
        if save_images:
            FIGURES_DIR.mkdir(parents=True, exist_ok=True)
            path = FIGURES_DIR / f"petri_{name}_{log_name}.png"
            pm4py.save_vis_petri_net(net, im, fm, str(path), rankdir="LR")
            model.image = path
        models.append(model)
    return models


def save_dfg(df: pd.DataFrame, log_name: str, ts_column: str = "ts") -> Path:
    log = to_pm4py(df, ts_column)
    dfg, start, end = pm4py.discover_dfg(log)
    path = FIGURES_DIR / f"dfg_{log_name}.png"
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    pm4py.save_vis_dfg(dfg, start, end, str(path), rankdir="LR")
    return path


def metrics_table(models: list[MinedModel]) -> pd.DataFrame:
    return pd.DataFrame([{"log": m.log_name, "miner": m.miner, **m.metrics} for m in models])
