"""Drop-in live Policy wrapper for the selected causal decoder."""
from __future__ import annotations
import torch

from decoder import decode, decode_contact


class DolphinDecodingPolicy:
    """Reuse upstream raw Slippi encoding/cache; replace only head decoding."""
    def __init__(self, checkpoint, arm, port, opponent_port, seed=0, device="cpu", threads=1):
        if arm not in ("baseline", "top_p", "change_ranked", "contact_buffer"):
            raise ValueError(arm)
        from meleebot.play import Policy
        self.live = Policy(checkpoint, port, opponent_port, delay=0, rank="UNKNOWN",
                           win=None, temperature=1., device=device, threads=threads, seed=seed)
        self.arm, self.seed, self.device = arm, int(seed), device
        self.generator = torch.Generator(device=device).manual_seed(self.seed)
        self.previous = None
        self.press_phase = True
        self.telemetry = {"frames": 0, "interventions": 0, "proposals": 0}

    def _reset_decoder(self):
        self.generator.manual_seed(self.seed); self.previous = None; self.press_phase = True

    @torch.inference_mode()
    def act(self, game_state):
        live = self.live
        rollback = live.last_frame is not None and game_state.frame < live.last_frame
        if rollback: self._reset_decoder()
        live.last_frame = game_state.frame
        frame = live.raw.frame(game_state.frame, live.port, live.opp)
        live.raw.forget_before(game_state.frame - 2)
        if frame is None or game_state.frame < 0: return None
        live._push(frame)
        if not live.cached:
            raise ValueError("adapter requires the causal RoPE checkpoint runtime")
        if live.caches is None: live.caches, live.n = live.model.new_caches(), 0
        batch = live._batch(game_state, last_only=True)
        hidden = live.model.trunk(batch, torch.as_tensor([live.n], device=self.device), live.caches)[:, -1][0]
        live.n += 1
        if self.arm == "contact_buffer":
            dx = float(frame["opp"]["pos"][0] - frame["me"]["pos"][0])
            dy = float(frame["opp"]["pos"][1] - frame["me"]["pos"][1])
            proposal, audit, self.press_phase = decode_contact(
                live.model, hidden, self.generator, self.previous, live.centers, dx, dy, self.press_phase)
        else:
            proposal, audit = decode(live.model, hidden, self.generator, self.arm, self.previous)
        self.previous = proposal.action
        self.telemetry["frames"] += 1
        self.telemetry["proposals"] += audit["proposals"]
        self.telemetry["interventions"] += int(audit["intervened"])
        self.last_audit = audit
        return live.to_controller(proposal.action)
