"""Frozen schedule for the 32-game local Dolphin comparison."""
from __future__ import annotations


STAGES = ("BATTLEFIELD", "FINAL_DESTINATION")
CELL_ORDER = (
    ("BATTLEFIELD", 1),
    ("FINAL_DESTINATION", 2),
    ("BATTLEFIELD", 2),
    ("FINAL_DESTINATION", 1),
)


def build_schedule():
    schedule = []
    index = 0
    for repetition in range(1, 9):
        rotation = (repetition - 1) % len(CELL_ORDER)
        cells = CELL_ORDER[rotation:] + CELL_ORDER[:rotation]
        for stage, candidate_port in cells:
            cell = ("bf" if stage == "BATTLEFIELD" else "fd") + f"_p{candidate_port}"
            schedule.append({
                "index": index,
                "id": f"r{repetition:02d}_{cell}",
                "repetition": repetition,
                "stage": stage,
                "candidate_port": candidate_port,
                "slippi_port": 52100 + index,
                "core_set": "8-11" if index % 2 == 0 else "12-15",
            })
            index += 1
    return schedule

