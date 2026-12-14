"""Convert validated game results to dwm-row/1, always from the bot's view."""
from copy import deepcopy
import math
import re

from farm.run import stage_of
from dwm.farm.integrity import cell_id

META = """exp_id label pair_group campaign_seed arm base_arm consumer encoder opponent_model selector
training_seed world_seed ckpt_sha module_sha ckpt_id delay_D design_D rival_delay rival_id rival_sha
own block block_mode orientation exec_mode code_rev adapter_rev sim_rev data_sha env workers lanes ucf""".split()
RAW = """stage seed a_port frames timeout logical_frames physical_frames status attempt_id
fallback_frames fallback_action wm_fail rng_sig es_mismatch_frames traj_hash""".split()
DIGEST = re.compile(r"[a-f0-9]{64}")


def orient_telemetry(data, reverse):
    """a/b and player suffixes are raw sides. self/opp already refer to the predictor."""
    if not isinstance(data, dict):
        raise ValueError("telemetry must be a mapping")
    out = {}
    for key, value in data.items():
        name = key
        if reverse:
            for a, b in (("a", "b"), ("b", "a")):
                if key == a:
                    name = b
                elif key.startswith(a + "_"):
                    name = b + key[1:]
                elif key.endswith("_" + a):
                    name = key[:-1] + b
        if name in out:
            raise ValueError("ambiguous telemetry field")
        out[name] = deepcopy(value)
    return out


def metadata(cell):
    values = {k: cell[k] for k in META}
    left, right = ("a", "b") if cell["orientation"] == "AB" else ("b", "a")
    values.update(a=cell[left], b=cell[right], a_char=cell[left + "_char"], b_char=cell[right + "_char"],
                  a_sha=cell["ckpt_sha"], b_sha=cell["rival_sha"])
    return values


def validate(row, cell):
    if row["schema"] != "dwm-row/1" or any(row[k] != v for k, v in metadata(cell).items()):
        raise ValueError("row does not match the cell contract")
    i = row["seed"] - cell["seed0"]
    if (type(row["seed"]) is not int or not 0 <= i < cell["games"] or
            row["stage"] != stage_of(i, cell["stages"]) or row["a_port"] != 1 + i % 2 or
            row["bot_port"] != (row["a_port"] if cell["orientation"] == "AB" else 3-row["a_port"]) or
            row["pair_id"] != f'{cell["pair_group"]}:{cell["block"]}:{row["seed"]}'):
        raise ValueError("wrong pairing key")
    if row["status"] != "ok" or type(row["score"]) not in (int, float) or row["score"] not in (0, .5, 1):
        raise ValueError("invalid completed result")
    for field in ("jobs_concurrent", "attempt_id", "frames", "physical_frames"):
        if type(row[field]) is not int or row[field] <= 0:
            raise ValueError("invalid " + field)
    for field in ("stocks_bot", "stocks_rival", "logical_frames", "wm_fail", "fallback_frames"):
        if type(row[field]) is not int or row[field] < 0:
            raise ValueError("invalid " + field)
    if row["wm_fail"] and not row["fallback_frames"] or row["fallback_frames"] > row["physical_frames"]:
        raise ValueError("inconsistent fallback accounting")
    if (row["stock_margin"] != row["stocks_bot"] - row["stocks_rival"] or
            not all(math.isfinite(row[k]) and row[k] >= 0 for k in ("pct_bot", "pct_rival")) or
            type(row["timeout"]) is not bool or not isinstance(row["telemetry"], dict) or
            row["es_mismatch_frames"] or not isinstance(row["fallback_action"], str) or
            not DIGEST.fullmatch(row["traj_hash"]) or not row["rng_sig"]):
        raise ValueError("invalid outcome or trace metadata")
    return row


def normalize(row, manifest):
    cell = manifest["cell"]
    if cell_id(cell) != manifest["cell_id"] or manifest["attempt_id"] != row["attempt_id"]:
        raise ValueError("wrong attempt or cell")
    if any(row[k] != cell[k] for k in ("a", "b", "a_char", "b_char", "exec_mode", "rival_delay", "ucf")):
        raise ValueError("raw roles disagree with contract")
    ba = cell["orientation"] == "BA"
    bot, rival = ("b", "a") if ba else ("a", "b")
    result = dict(schema="dwm-row/1", cell_id=manifest["cell_id"], **metadata(cell),
                  **{k: row[k] for k in RAW}, jobs_concurrent=manifest["jobs"],
                  pair_id=f'{cell["pair_group"]}:{cell["block"]}:{row["seed"]}',
                  bot_port=3-row["a_port"] if ba else row["a_port"], score=1-row["score"] if ba else row["score"],
                  telemetry=orient_telemetry(row["telemetry"], ba))
    for role, name in ((bot, "bot"), (rival, "rival")):
        for field in ("stocks_", "pct_"):
            result[field + name] = row[field + role]
    result["stock_margin"] = result["stocks_bot"] - result["stocks_rival"]
    if "wall_s" in row:
        if not math.isfinite(row["wall_s"]) or row["wall_s"] <= 0:
            raise ValueError("invalid wall duration")
        result["wall_s"] = row["wall_s"]
    return validate(result, cell)


def complete_rows(rows, contract):
    seen = set()
    attempts = {}
    for row in rows:
        key = row["cell_id"]
        cell = contract["cells"][key]
        validate(row, cell)
        if ((key, row["seed"]) in seen or
                attempts.setdefault(key, row["attempt_id"]) != row["attempt_id"]):
            raise ValueError("duplicates or mixed attempts")
        seen.add((key, row["seed"]))
    if len(seen) != sum(cell["games"] for cell in contract["cells"].values()):
        raise ValueError("incomplete campaign")
    return rows
