"""Bounded 32-iteration CPU PPO continuation for OWN Fox."""

from __future__ import annotations
import argparse
import copy
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_


def main():
    p = argparse.ArgumentParser()
    p.add_argument("init", type=Path)
    p.add_argument("opponent", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    sys.path.insert(0, str(a.source.resolve() / "train"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rl"))
    from meleebot.model import HEADS, load, save
    from meleebot.rl.env import STAGE_IDS, SelfPlay, reward, to_inputs
    from meleebot.rl.policy import Actor
    from meleebot.schema import CHARACTERS
    from ppo_cpu_pilot import (
        Value,
        categorical_entropy,
        categorical_kl,
        discounted_advantage,
        logits_for,
        logprob,
        sha256,
        state_sha256,
        window_mask,
    )

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(43001)
    np.random.seed(43001)
    if a.run.exists():
        raise SystemExit("run exists")
    a.run.mkdir(parents=True)
    init_hash, opp_hash = sha256(a.init), sha256(a.opponent)
    model, ck = load(a.init, "cpu")
    ref = copy.deepcopy(model).eval().requires_grad_(False)
    opp, ock = load(a.opponent, "cpu")
    opp.eval().requires_grad_(False)
    value = Value(model.config.width)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-6, weight_decay=0)
    vopt = torch.optim.AdamW(value.parameters(), lr=3e-4)
    fox = CHARACTERS.index("FOX")
    env = SelfPlay(2, lambda rng, i: (rng.choice(STAGE_IDS), fox, fox), seed=43001)
    learner = Actor(
        model,
        ck,
        np.arange(2),
        0,
        delay=0,
        rank="UNKNOWN",
        win=None,
        device="cpu",
        graphs=False,
    )
    rival = Actor(
        opp,
        ock,
        np.arange(2),
        1,
        delay=0,
        rank="UNKNOWN",
        win=None,
        device="cpu",
        graphs=False,
    )
    inputs = np.zeros((2, 2), env.env.raw_action_view.dtype["players"].base)
    frames, fid = env.frames.copy(), env.frame_id.copy()
    last_done = np.zeros(2, bool)
    keys = ("num", "actions", "me_char", "opp_char", "stage", "delay", "rank", "win")
    accepted = rollbacks = attempts = 0
    start_state = state_sha256(model)
    log = open(a.run / "train.jsonl", "w", buffering=1)
    stopped = None
    try:
        for it in range(1, 33):
            rec = {
                k: []
                for k in (*keys, *HEADS, "reward", "terminal", "active", "game", "age")
            }
            length = model.config.context + 2048
            t0 = time.time()
            model.eval()
            for _ in range(length):
                start, active = fid == 0, (fid >= 0) & ~last_done
                tok = learner.tokens(frames[:, 0], start, env.chars, env.stage)
                choice = learner.act(tok, start, active)
                otok = rival.tokens(frames[:, 1], start, env.chars[:, ::-1], env.stage)
                ochoice = rival.act(otok, start, active)
                inputs[:, 0] = to_inputs(
                    choice, learner.centers, np.zeros(2, dtype=inputs.dtype)
                )
                inputs[:, 1] = to_inputs(
                    ochoice, rival.centers, np.zeros(2, dtype=inputs.dtype)
                )
                for k in keys:
                    rec[k].append(tok[k])
                for k in HEADS:
                    rec[k].append(choice[k])
                rec["active"].append(active)
                rec["game"].append(learner.game.cpu().numpy())
                rec["age"].append(learner.age.copy())
                before = frames
                out, done, fresh = env.step(inputs)
                frames = out.copy()
                r = reward(before[:, 0], frames[:, 0], 0.01)
                r[fresh] = 0
                rec["reward"].append(np.where(active, r, 0).astype(np.float32))
                rec["terminal"].append(done)
                last_done, fid = done, env.frame_id.copy()
            d = {k: np.stack(v, 1) for k, v in rec.items()}
            batch = {k: torch.as_tensor(d[k]) for k in (*keys, *HEADS)}
            active = torch.as_tensor(d["active"], dtype=torch.bool)
            mask = window_mask(torch.as_tensor(d["game"]), active)
            pos = torch.as_tensor(d["age"])
            cut = model.config.context
            with torch.no_grad():
                old, h = logits_for(model, batch, mask, pos, HEADS)
                ref_l, _ = logits_for(ref, batch, mask, pos, HEADS)
                oldlp = logprob(old, batch, HEADS)
                vals = value(h).float()
            rewards = torch.as_tensor(d["reward"], dtype=torch.float32)
            terminal = torch.as_tensor(d["terminal"], dtype=torch.bool)
            adv, ret = discounted_advantage(
                rewards, vals, terminal, active, 0.997, 0.95
            )
            m = active[:, cut:-1].float()
            A = adv[:, cut:]
            A = (A - (A * m).sum() / m.sum()) / (
                (((A - (A * m).sum() / m.sum()) ** 2 * m).sum() / m.sum())
                .sqrt()
                .clamp_min(1e-6)
            )
            vp = value(h.detach())[:, cut:-1]
            vf = (((vp - ret[:, cut:]) ** 2) * m).sum() / m.sum()
            vopt.zero_grad()
            vf.backward()
            vopt.step()
            ent0 = (
                categorical_entropy([x[:, cut:-1] for x in old]) * m
            ).sum() / m.sum()
            line = {
                "iter": it,
                "phase": "value_warmup" if it <= 4 else "ppo",
                "reward_sum": float(rewards[:, cut:].sum()),
                "value_loss": float(vf),
                "entropy": float(ent0),
                "active_frames": int(active[:, cut:].sum()),
                "seconds": time.time() - t0,
            }
            if it > 4:
                attempts += 1
                saved = copy.deepcopy(model.state_dict())
                saved_opt = copy.deepcopy(opt.state_dict())
                new, nh = logits_for(model, batch, mask, pos, HEADS)
                seg = [x[:, cut:-1] for x in new]
                lp = logprob(seg, {k: batch[k][:, cut:-1] for k in HEADS}, HEADS)
                ratio = (lp - oldlp[:, cut:-1]).clamp(max=20).exp()
                pg = (
                    -(torch.minimum(ratio * A, ratio.clamp(0.8, 1.2) * A) * m).sum()
                    / m.sum()
                )
                leash = (
                    categorical_kl(seg, [x[:, cut:-1] for x in ref_l]) * m
                ).sum() / m.sum()
                loss = pg + 0.1 * leash
                opt.zero_grad()
                loss.backward()
                gn = clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    post, _ = logits_for(model, batch, mask, pos, HEADS)
                    moved = (
                        categorical_kl(
                            [x[:, cut:-1] for x in old], [x[:, cut:-1] for x in post]
                        )
                        * m
                    ).sum() / m.sum()
                    rk = (
                        categorical_kl(
                            [x[:, cut:-1] for x in post], [x[:, cut:-1] for x in ref_l]
                        )
                        * m
                    ).sum() / m.sum()
                rollback = float(moved) > 0.005 or not torch.isfinite(loss)
                line.update(
                    pg=float(pg),
                    kl_ref=float(rk),
                    kl_step=float(moved),
                    grad_norm=float(gn),
                    rollback=rollback,
                    accepted=not rollback,
                )
                if rollback:
                    model.load_state_dict(saved)
                    opt.load_state_dict(saved_opt)
                    rollbacks += 1
                else:
                    accepted += 1
                if attempts >= 8 and rollbacks > attempts / 2:
                    stopped = "guard_majority"
            line.update(accepted_total=accepted, rollback_total=rollbacks)
            log.write(json.dumps(line) + "\n")
            print(json.dumps(line), flush=True)
            if stopped:
                break
    finally:
        env.close()
        log.close()
    if sha256(a.init) != init_hash or sha256(a.opponent) != opp_hash:
        raise RuntimeError("parent changed")
    out = a.run / "rl_last.pt"
    extra = {k: v for k, v in ck.items() if k not in ("config", "state")}
    save(
        out,
        model,
        dict(
            extra,
            training_stage="own-fox-league-rl",
            rl_parent=a.init.name,
            rl_opponent=a.opponent.name,
            rl_iterations=it,
            rl_accepted=accepted,
            rl_rollbacks=rollbacks,
        ),
    )
    result = {
        "execution_status": "PASS" if accepted else "NO_ACCEPTED_UPDATE",
        "promotion": False,
        "outcome": "pending_paired_evaluation" if accepted else "no_accepted_update",
        "iterations": it,
        "attempts": attempts,
        "accepted": accepted,
        "rollbacks": rollbacks,
        "stop_reason": stopped or "max_iterations",
        "init_sha256": init_hash,
        "opponent_sha256": opp_hash,
        "init_state_sha256": start_state,
        "output_state_sha256": state_sha256(model),
        "output_sha256": sha256(out),
    }
    (a.run / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
