"""Adapter to the historical, read-only E3 schema and its independent estimator."""
from functools import lru_cache
import importlib.util
import os
from pathlib import Path
import sys


@lru_cache(maxsize=1)
def analysis():
    path = Path(os.environ["G"]) / "w/pilot/e3/analysis.py"
    spec = importlib.util.spec_from_file_location("dwm_historical_e3", path)
    result = importlib.util.module_from_spec(spec)
    old = sys.path.copy()
    prior = sys.modules.pop("schema", None)
    try:
        spec.loader.exec_module(result)
    finally:
        sys.path[:] = old
        sys.modules.pop("schema", None)
        if prior is not None:
            sys.modules["schema"] = prior
    return result


def convert(row):
    """E3 expects game_index//2. Encode seed twice with the orientation bit.
    Keep the canonical DWM ID and scientific arm in the provenance mapping.
    The surrogate labels are only used by E3's schema and never for selection.
    """
    s = row["seed"]
    arm = {"A": "a_own" if row["own"] else "a", "A0": "d", "Es": "e_real", "Xp": "b_exact_persist",
           "Xq": "b_exact_q"}.get(row["arm"], "c")
    source = dict(arm=row["arm"], pair_id=row["pair_id"], design_D=row["design_D"],
                  rival_id=row["rival_id"], rev=row["code_rev"], wall_known="wall_s" in row)
    data = dict(run_id=row["pair_group"], cell_id=row["cell_id"], game_index=2*s+int(row["orientation"]=="BA"),
                pair_id=s, phase="sanity", arm=arm, delay_D=row["delay_D"], delay_form="observation",
                own=bool(row["own"]), K=None, k_rule=None, a_spec=row["a"], b_spec=row["b"],
                a_char=row["a_char"], b_char=row["b_char"], a_port=row["bot_port"],
                b_native_delay=row["rival_delay"], stage=row["stage"], seed=s, ucf=row["ucf"],
                score=row["score"], stocks_a=row["stocks_bot"], stocks_b=row["stocks_rival"],
                percent_a=row["pct_bot"], percent_b=row["pct_rival"], stock_margin=row["stock_margin"],
                frames=row["frames"], timeout=row["timeout"], backend="sim", block=row["block"],
                ereal_mismatch_frames=row["es_mismatch_frames"] if arm == "e_real" else None,
                ckpt_id=row["ckpt_id"], deadline_ms=None, missed_pct=None, p99_latency_ms=None,
                fallback_counts=dict(wm_fail=row["wm_fail"], frames=row["fallback_frames"]),
                weights=row["module_sha"], code=source, status=row["status"], wall_s=row.get("wall_s", 0.),
                host=row["env"])
    errors = analysis().S.validate_row(data)
    if errors:
        raise ValueError(errors)
    return data


def group(rows, metric):
    views = []
    for row in rows:
        item = convert(row)
        item.update(design_D=row["design_D"], rival_id=row["rival_id"], dwm_id=row["pair_id"],
                    port_group=0 if row["block_mode"] == "B96p" else row["bot_port"])
        views.append(item)
    return analysis().Group(views, metric, ("design_D", "rival_id", "stage", "port_group"),
                            block_key="dwm_id", block_scope=())
