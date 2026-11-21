"""Actualiza solo la procedencia de la tarjeta combinada E0+E1.

Valida que los SHA-1 aceptados de cada manifiesto coincidan con su índice
parseado, que E0 y la descarga nueva sean disjuntos y que su unión tenga el
número de partidas ya publicado en la tarjeta. No recalcula ninguna métrica.

Uso:
  python -X utf8 pilot/e1/update_dataset_card_sources.py
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))


def _digest(values: set[str]) -> str:
    return hashlib.sha256("\n".join(sorted(values)).encode()).hexdigest()


def _component(role, summary, accepted, summary_path, manifest_path, index_path):
    return {
        "role": role,
        "stream_summary": summary_path,
        "stream_manifest": manifest_path,
        "parsed_index": index_path,
        "accepted_games": len(accepted),
        "accepted_sha1_sha256": _digest(accepted),
        "tarballs": summary["tarballs"],
        "bytes_streamed_total": summary["bytes_streamed_total"],
        "saved_bytes": summary["saved_bytes"],
        "stop_reason": summary["stop_reason"],
        "stream_reason_counts": summary["reason_counts"],
    }


def with_combined_source(card, e0_summary, e1_summary, accepted_sets, paths):
    """Devuelve una copia de ``card`` cambiando exclusivamente ``source``."""
    if (e0_summary["repo"], e0_summary["revision"]) != (e1_summary["repo"], e1_summary["revision"]):
        raise ValueError("E0 y E1 no apuntan al mismo dataset/revisión")
    e0_sha, e1_sha = accepted_sets
    overlap = e0_sha & e1_sha
    if overlap:
        raise ValueError(f"SHA-1 solapados entre E0 y E1: {sorted(overlap)[:3]}")
    if len(e0_sha) != e0_summary["accepted"] or len(e1_sha) != e1_summary["accepted"]:
        raise ValueError("accepted del resumen no coincide con los manifiestos")
    if len(e0_sha | e1_sha) != card["n_games"]:
        raise ValueError("la unión E0+E1 no coincide con n_games de la tarjeta")

    e0_summary_path, e0_manifest_path, e0_index_path, e1_summary_path, e1_manifest_path, e1_index_path = paths
    reasons = Counter(e0_summary["reason_counts"])
    reasons.update(e1_summary["reason_counts"])
    source = {
        "dataset": e0_summary["repo"],
        "revision": e0_summary["revision"],
        "corpus": "combined_E0_plus_E1",
        "administrative_access_log": "evidence/E1/administrative_access.jsonl",
        "accepted_games_total": len(e0_sha) + len(e1_sha),
        "accepted_sha1_overlap": 0,
        "components": {
            "originating_e0": _component("inherited_from_E0", e0_summary, e0_sha,
                                         e0_summary_path, e0_manifest_path, e0_index_path),
            "new_e1_download": _component("downloaded_for_E1", e1_summary, e1_sha,
                                           e1_summary_path, e1_manifest_path, e1_index_path),
        },
        "tarballs": e0_summary["tarballs"] + e1_summary["tarballs"],
        "bytes_streamed_total": e0_summary["bytes_streamed_total"] + e1_summary["bytes_streamed_total"],
        "saved_bytes_total": e0_summary["saved_bytes"] + e1_summary["saved_bytes"],
        "stop_reason": "combined_sources; see components",
        "stream_reason_counts": dict(reasons),
    }
    out = copy.deepcopy(card)
    out["source"] = source
    return out


def _load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _accepted_manifest(path):
    out = set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if row.get("reason") is None:
                out.add(row["sha1"])
    return out


def _parsed_ok(path):
    out = set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if row.get("ok"):
                out.add(row["sha1"])
    return out


def _rel(path):
    return os.path.relpath(os.path.abspath(path), REPO).replace(os.sep, "/")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", default=os.path.join(REPO, "evidence", "E1", "dataset_card.json"))
    ap.add_argument("--e0-summary", default=os.path.join(REPO, "evidence", "E0", "stream_summary.json"))
    ap.add_argument("--e0-manifest", default=os.path.join(REPO, "evidence", "E0", "stream_manifest.jsonl"))
    ap.add_argument("--e0-index", default=os.path.join(REPO, "evidence", "E0", "parsed_index.jsonl"))
    ap.add_argument("--e1-summary", default=os.path.join(REPO, "evidence", "E1", "stream_summary.json"))
    ap.add_argument("--e1-manifest", default=os.path.join(REPO, "evidence", "E1", "stream_manifest.jsonl"))
    ap.add_argument("--e1-index", default=os.path.join(REPO, "evidence", "E1", "parsed_index.jsonl"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    e0_manifest = _accepted_manifest(a.e0_manifest)
    e1_manifest = _accepted_manifest(a.e1_manifest)
    if e0_manifest != _parsed_ok(a.e0_index):
        raise ValueError("manifiesto e índice parseado de E0 no coinciden")
    if e1_manifest != _parsed_ok(a.e1_index):
        raise ValueError("manifiesto e índice parseado de E1 no coinciden")
    paths = tuple(map(_rel, (a.e0_summary, a.e0_manifest, a.e0_index,
                             a.e1_summary, a.e1_manifest, a.e1_index)))
    card = with_combined_source(_load_json(a.card), _load_json(a.e0_summary), _load_json(a.e1_summary),
                                (e0_manifest, e1_manifest), paths)
    out = a.out or a.card
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(card, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    print(json.dumps({"out": _rel(out), "n_games": card["n_games"],
                      "components": {k: v["accepted_games"] for k, v in card["source"]["components"].items()},
                      "tarballs": [t["tarball"] for t in card["source"]["tarballs"]]}))
    return card


if __name__ == "__main__":
    main()
