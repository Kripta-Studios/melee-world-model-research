#!/usr/bin/env python3
"""Offline integrity and same-root checks for the v3 ledge receipt."""
import hashlib, json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent; OUT=HERE/"v3_ledge_validated"
result=json.loads((OUT/"result.json").read_text())
assert result["validated"] and result["same_root"]
assert result["catch_state"]["action_id"]==252
assert result["hang_state"]["action_id"]==253
for item in result["checkpoint_files"].values():
    path=OUT/item["file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==item["sha256"]
    array=np.load(path,allow_pickle=False)
    assert not array.dtype.hasobject and array.nbytes>0
ledge=result["branches"]["ledge_exit"];noop=result["branches"]["noop"]
assert ledge["restored_frame_sha256"]==noop["restored_frame_sha256"]
assert ledge["hang_frames_after_root"]==0
assert noop["hang_frames_after_root"]==28
assert ledge["trace"][1]["action_id"] in (262,263)
assert all(row["action_id"]==253 for row in noop["trace"][1:])
print("PASS: v3 LEDGE_EXIT same-root native validation")
