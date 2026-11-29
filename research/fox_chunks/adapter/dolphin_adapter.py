"""Direct libmelee GameState adapter, layered over the frozen causal core."""
from __future__ import annotations
import numpy as np
import torch
from meleebot import features as fe
from meleebot.model import HEADS
from adapter import CausalChunkController, load_checkpoint


class DolphinPolicyAdapter:
    """Raw Slippi translation, causal RoPE cache and 4/8-frame commitment."""
    def __init__(self, checkpoint, arm, port, opponent_port, device="cpu", threads=2):
        from meleebot.play import Policy as LivePolicy, raw_frames
        torch.set_num_threads(threads)
        self.model, self.metadata = load_checkpoint(checkpoint, device)
        if self.metadata["arm"] != arm: raise ValueError("arm/checkpoint mismatch")
        self.arm, self.device = arm, device
        live = LivePolicy.__new__(LivePolicy)
        live.raw, live.device = raw_frames(), device
        live.model, live.ckpt, live.features = self.model.trunk_model, self.metadata, self.model.config.features
        live.model.out, live.model.given = self.model.out[0], self.model.given[0]
        live.port, live.opp = port, opponent_port
        live.steer = {"delay": 0, "rank": "UNKNOWN", "win": None, "temperature": 1.0}
        live.centers, live.context = self.model.stick_centers.cpu().numpy(), self.model.config.context
        cap = 4 * live.context
        live.feats = (np.zeros((cap, 2 * fe.PLAYER_NUM), np.float32),
                      np.zeros((cap, fe.PAD_NUM), np.float32), np.zeros((cap, fe.PAD_NUM), np.float32),
                      np.zeros((cap, 2), np.int64))
        live.size, live.last_frame, live.cached, live.caches, live.n = 0, None, True, None, 0
        self.live, self.controller = live, CausalChunkController(arm)

    @torch.inference_mode()
    def act(self, game_state):
        live = self.live
        if live.last_frame is not None and game_state.frame < live.last_frame:
            live.size, live.caches, live.n = 0, None, 0
            self.controller = CausalChunkController(self.arm)
        live.last_frame = game_state.frame
        frame = live.raw.frame(game_state.frame, live.port, live.opp)
        live.raw.forget_before(game_state.frame - 2)
        if frame is None or game_state.frame < 0: return None
        live._push(frame)
        if live.caches is None: live.caches, live.n = live.model.new_caches(), 0
        batch = live._batch(game_state, last_only=True)
        hidden = live.model.trunk(batch, torch.as_tensor([live.n], device=self.device), live.caches)[:, -1]
        live.n += 1
        def proposal(): return self.model.greedy_plan_from_hidden(hidden)[0][0].cpu().numpy()
        choice, audit = self.controller.act(frame, proposal)
        self.last_audit = audit
        return live.to_controller({name: int(choice[i]) for i, name in enumerate(HEADS)})
