"""Predictor causal numpy del desplazamiento (dx, dy) de Fox a un frame.

La fila observada f contiene el estado post-frame f. La salida estima
``position[f + 1] - position[f]`` en unidades de coordenadas de Melee por frame.
El predictor sólo consume campos del Fox y dos posiciones pasadas; no consume el
estado ni el mando del agente propio.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


FEATURES = (
    "dx_f", "dy_f", "dx_fm1", "dy_fm1",
    "facing", "airborne", "joy_x", "joy_y",
)


def feature_matrix(values: dict[str, np.ndarray], pos_prev: np.ndarray,
                   pos_prev2: np.ndarray) -> np.ndarray:
    """Construye X sólo con información disponible hasta el frame observado f."""
    pos = np.column_stack((values["pos_x"], values["pos_y"])).astype(np.float64)
    d1 = pos - np.asarray(pos_prev, np.float64)
    d2 = np.asarray(pos_prev, np.float64) - np.asarray(pos_prev2, np.float64)
    return np.column_stack((
        d1, d2,
        values["facing"], values["airborne"],
        np.asarray(values["joy_x"], np.float64) / 80.0,
        np.asarray(values["joy_y"], np.float64) / 80.0,
    ))


class FoxDisplacementPredictor:
    """Inferencia ligera; una instancia admite múltiples carriles mediante stream_id."""

    def __init__(self, weights: str | Path):
        z = np.load(weights, allow_pickle=False)
        self.mean = z["mean"].astype(np.float64)
        self.scale = z["scale"].astype(np.float64)
        self.coef = z["coef"].astype(np.float64)
        self.action_ids = z["action_ids"].astype(np.int64)
        self.action_bias = z["action_bias"].astype(np.float64)
        self.clip = z["clip"].astype(np.float64)
        self.metadata = json.loads(str(z["metadata"]))
        self._action_lookup = {int(a): i for i, a in enumerate(self.action_ids)}
        self._history: dict[object, list[np.ndarray]] = {}

    def reset(self, stream_id=None) -> None:
        if stream_id is None:
            self._history.clear()
        else:
            self._history.pop(stream_id, None)

    def predict_values(self, values: dict[str, float], stream_id=0) -> np.ndarray:
        """Predice y avanza historia. Primeros dos frames: desplazamiento cero."""
        pos = np.array([values["pos_x"], values["pos_y"]], dtype=np.float64)
        hist = self._history.setdefault(stream_id, [])
        if hist and np.any(np.abs(pos - hist[-1]) > 20.0):
            # Respawn/teletransporte: la diferencia no es una velocidad física.
            hist[:] = [pos]
            return np.zeros(2, dtype=np.float32)
        if len(hist) < 2:
            hist.append(pos)
            return np.zeros(2, dtype=np.float32)
        batch = {k: np.asarray([values[k]]) for k in (
            "pos_x", "pos_y", "facing", "airborne", "joy_x", "joy_y")}
        x = feature_matrix(batch, hist[-1][None], hist[-2][None])
        pred = np.r_[1.0, (x[0] - self.mean) / self.scale] @ self.coef
        ai = self._action_lookup.get(int(values["action"]))
        if ai is not None:
            pred += self.action_bias[ai]
        pred = np.clip(pred, -self.clip, self.clip)
        hist[:] = [hist[-1], pos]
        return pred.astype(np.float32)

    def predict_player(self, player, stream_id=0) -> np.ndarray:
        """Adaptador duck-typed para ``libmelee.PlayerState``."""
        cs = player.controller_state
        return self.predict_values({
            "pos_x": player.position.x, "pos_y": player.position.y,
            "vel_air_x_self": player.speed_air_x_self, "vel_y_self": player.speed_y_self,
            "vel_x_attack": player.speed_x_attack, "vel_y_attack": player.speed_y_attack,
            "vel_ground_x_self": player.speed_ground_x_self,
            "action_frame": player.action_frame, "hitlag_left": player.hitlag_left,
            "hitstun_left": player.hitstun_frames_left,
            "facing": 1.0 if player.facing else -1.0,
            "airborne": 0.0 if player.on_ground else 1.0,
            "joy_x": (float(cs.main_stick[0]) - 0.5) * 160.0,
            "joy_y": (float(cs.main_stick[1]) - 0.5) * 160.0,
            "action": player.action.value,
        }, stream_id=stream_id)

    def predict_game_player(self, player, stream_id=0) -> np.ndarray:
        """Adaptador para ``slippi_ai.types.Player`` ya producido por Parser."""
        return self.predict_values({
            "pos_x": player.x, "pos_y": player.y,
            "facing": 1.0 if player.facing else -1.0,
            "airborne": 0.0 if player.on_ground else 1.0,
            "joy_x": (float(player.controller.main_stick.x) - 0.5) * 160.0,
            "joy_y": (float(player.controller.main_stick.y) - 0.5) * 160.0,
            "action": int(player.action),
        }, stream_id=stream_id)

