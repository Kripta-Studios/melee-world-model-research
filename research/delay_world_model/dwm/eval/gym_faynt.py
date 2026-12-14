"""Replay alignment for the F1 gym. No file or split argument is accepted.

The gym runner checks the local weights gate and supplies already authorized,
seat-oriented histories. The two distributions are separate diagnostics.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path

import numpy as np

from dwm.registry.records import file_sha


_BATCH = 64
_HISTORY = 16
_ARENA = {
    "model.safetensors": "d3a841e6f18eb86ed86d1e94ad0ffc8decebf8dfbb26cc5e670c0fd68a5409b2",
    "config.json": "e8b97d0ceaf0d6a6f0a6f0b1532ece2fa4d720166407a5662a963867e2b69e81",
}


def _validate(rows, stages, frames):
    if (rows.dtype != np.float32 or rows.ndim != 4 or rows.shape[1:] != (_HISTORY, 2, 61)
            or not len(rows) or not np.isfinite(rows).all()):
        raise ValueError("expected finite float32 NC61 histories [N,16,2,61]")
    if (stages.shape != (len(rows),) or stages.dtype.kind not in "iu"
            or not np.isin(stages, (2, 3, 8, 28, 31, 32)).all()):
        raise ValueError("one external stage ID per history required")
    if frames.dtype != np.int64 or frames.shape != stages.shape or np.any(frames < _HISTORY - 1):
        raise ValueError("expected int64 local endpoints with a complete causal history")
    if not np.array_equal(rows[:, :, 0, 33:], rows[:, :, 1, 33:]):
        raise ValueError("both players must share the same perspective-adjusted projectile sidecar")


def _fingerprints(directory, sources, adapter):
    from dwm.registry.frozen import checked_path

    files = {key: file_sha(checked_path(directory / key)) for key in (*_ARENA, *sources)}
    if any(files[name] != expected for name, expected in _ARENA.items()):
        raise ValueError("unapproved Faynt-10M-Arena weights or configuration")
    return dict(weights_sha256=files["model.safetensors"], config_sha256=files["config.json"],
                sources_sha256={k: files[k] for k in sources}, adapter_sha256=file_sha(Path(adapter.__file__)))


@contextmanager
def _policy(device):
    from dwm.data.leak import e1_module
    from dwm.models.students import SOURCE_FILES, arena_path, new_arena
    from dwm.registry import access

    access.check_phase("F1")
    if not access.done("T-F1-04"):
        raise ValueError("the gym requires the completed F1 matrix")
    vendor = Path(os.environ["MD"]) / "vendor"
    if vendor.resolve(strict=True) != (Path(os.environ["G"]) / "melee-llm/vendor").resolve(strict=True):
        raise ValueError("foreign policy vendor")
    ad = e1_module("adapter_faynt")
    directory = arena_path()
    before = _fingerprints(directory, SOURCE_FILES, ad)
    import melee
    from farm.faynt import NEUTRAL
    from dwm.data.faynt_inputs import controller

    # new_arena is local-only and checks the native autoregressive head order.
    model = new_arena(device).requires_grad_(False).eval()
    yield model, ad, melee, controller(NEUTRAL), before
    if _fingerprints(directory, SOURCE_FILES, ad) != before:
        raise ValueError("Faynt inputs changed during gym inference")


def _stack(records, shape):
    """Same nested arrays as A6Game.game, including 15 ordered item slots."""
    first = records[0]
    if hasattr(first, "_fields"):
        return {key: _stack([getattr(r, key) for r in records], shape) for key in first._fields}
    array = np.asarray(records)
    if array.dtype.hasobject or not np.isfinite(array).all():
        raise ValueError("invalid Faynt input after replay adaptation")
    return array.reshape(shape)


def _games(rows, stages, frames, ad, melee):
    games = []
    fox = int(melee.Character.FOX.value)
    for window, stage, end in zip(rows, stages, frames, strict=True):
        # windows.perspective has already reoriented owners. These identities
        # and slot assignments are local to exactly one window.
        tracker, assigner = ad.CacheItemTracker(), ad.ItemAssigner()
        for offset, row in enumerate(window, 1 - _HISTORY):
            items, _ = ad.items_to_faynt(tracker.step(row[0, 33:].reshape(4, 7)), assigner)
            games.append(ad.game_from_row(
                row[:, :33], characters=(fox, fox), stage_external=int(stage),
                frame_id=int(end) + offset, items=items, randall_fn=melee.randall_position,
                stage_value_fn=lambda name: melee.Stage[name].value))
    result = _stack(games, (len(rows), _HISTORY))
    slots = result["items"]
    result["items"] = {
        key: np.stack([slots[f"item_{i}"][key] for i in range(15)], axis=-1)
        for key in slots["item_0"]
    }
    return result


def _probabilities(logits, n):
    import torch

    if (logits.ndim != 3 or logits.shape[:2] != (n, _HISTORY) or logits.shape[-1] < 2
            or not logits.is_floating_point()):
        raise ValueError("unexpected policy logit shape or dtype")
    p = torch.softmax(logits[:, -1].float(), dim=-1).cpu().numpy()
    if not np.isfinite(p).all() or not np.allclose(p.sum(axis=1), 1., rtol=0., atol=1e-6):
        raise ValueError("nonfinite or unnormalized endpoint probabilities")
    return p


def _read(model, game, neutral, device):
    import torch
    from dwm.data.faynt_inputs import numeric_tree, to_tensors

    shape = game["stage"].shape
    valid = torch.ones(shape, dtype=torch.bool, device=device)
    current = to_tensors(game, device)
    # The constant target only forces the first autoregressive category for
    # the stick head. It is never substituted for the observed controller.
    fixed = to_tensors(numeric_tree(lambda x: np.broadcast_to(x, shape), neutral), device)
    labels = model.codec.encode(fixed).buttons
    if labels.shape != shape or not bool((labels == labels[0, 0]).all()):
        raise ValueError("neutral button conditioning must be identical across all histories")
    output = model(game_state_t=current, controller_t=current["p0"]["controller"],
                   controller_t_plus_1=fixed, padding_mask=valid, valid_position_mask=valid, return_dict=True)
    if set(output.logits) != {"buttons", "main_stick"}:
        raise ValueError("unexpected policy head")
    buttons = _probabilities(output.logits["buttons"], shape[0])
    stick = _probabilities(output.logits["main_stick"], shape[0])
    label = int(labels[0, 0])
    if not 0 <= label < buttons.shape[1]:
        raise ValueError("neutral button label outside the native alphabet")
    return buttons, stick, label


def decisions(rows, stages, frames, device):
    """Return P(buttons), P(main_stick | neutral buttons) and JSON provenance.

    Input order is preserved. Each row is an independent causal sequence
    ending at its own local frame F, including both players in seat perspective.
    """
    rows, stages, frames = map(np.asarray, (rows, stages, frames))
    _validate(rows, stages, frames)
    import torch

    buttons, sticks, labels = [], [], set()
    with _policy(device) as (model, adapter, melee, neutral, files), torch.inference_mode():
        for start in range(0, len(rows), _BATCH):
            span = slice(start, start + _BATCH)
            game = _games(rows[span], stages[span], frames[span], adapter, melee)
            b, s, label = _read(model, game, neutral, device)
            buttons.append(b)
            sticks.append(s)
            labels.add(label)
    if len(labels) != 1:
        raise ValueError("inconsistent native conditioning category")
    identity = dict(
        name="Faynt-10M-Arena", **files, history=_HISTORY, temperature=1, batch_size=_BATCH,
        device=str(device), torch=str(torch.__version__), anchors=len(rows), sampling=False,
        input="NC61 in seat perspective, Fox/Fox, observed p0 controller at each frame",
        output="buttons and main_stick conditioned on the same codec-encoded neutral buttons",
        neutral_button_label=labels.pop(), adapter="adapter_faynt.game_from_row",
        limitations=[
            "Each 16-frame history starts independently without earlier policy memory.",
            "ctrl14 reconstructs processed replay controls approximately. Logical Faynt proposals are unavailable.",
            "Four owned projectiles at most, synthetic identities and slots, item state fixed to zero.",
            "FoD platform heights are zero. Randall uses the local frame as an estimate of the physical frame.",
            "The conditional stick distribution is neither the marginal nor the full joint action distribution.",
        ])
    return np.concatenate(buttons), np.concatenate(sticks), identity
