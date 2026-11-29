"""One or two real-simulator PPO updates for an own Fox BC checkpoint.

This is deliberately a pilot, not a strength evaluation.  It uses the existing
``meleebot`` observation/action ABI and ``melee-sim-light`` environment from
melee-llm.  The input checkpoint is never modified; an independent RL
checkpoint and JSONL evidence are written below RUN_DIR.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def state_sha256(model: nn.Module) -> str:
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode())
        a = tensor.detach().cpu().contiguous().numpy()
        h.update(str(a.dtype).encode())
        h.update(np.asarray(a.shape, dtype=np.int64).tobytes())
        h.update(a.tobytes())
    return h.hexdigest()


def logits_for(model, batch, mask, pos, heads):
    """Teacher-forced logits and trunk states, matching meleebot.rl.ppo."""
    hidden = model.trunk(batch, pos, mask=mask)
    logits, x = [], hidden
    for i, name in enumerate(heads):
        logits.append(model.out[i](x).float())
        if i < len(model.given):
            x = x + model.given[i](batch[name])
    return logits, hidden


def logprob(logits, batch, heads):
    return sum(F.log_softmax(x, -1).gather(-1, batch[k][..., None])[..., 0]
               for x, k in zip(logits, heads))


def categorical_kl(p_logits, q_logits):
    total = 0
    for p, q in zip(p_logits, q_logits):
        lp, lq = F.log_softmax(p, -1), F.log_softmax(q, -1)
        total = total + (lp.exp() * (lp - lq)).sum(-1)
    return total


def categorical_entropy(logits):
    return sum(-(F.softmax(x, -1) * F.log_softmax(x, -1)).sum(-1) for x in logits)


def window_mask(game, active):
    t = game.shape[1]
    causal = torch.ones(t, t, dtype=torch.bool, device=game.device).tril()
    same = (game[:, :, None] == game[:, None, :]) & active[:, None, :]
    eye = torch.eye(t, dtype=torch.bool, device=game.device)
    return ((same & causal) | eye)[:, None]


def discounted_advantage(reward, value, terminal, active, gamma, lam):
    """GAE over [B,T], returning T-1 trainable decisions and returns."""
    b, t = reward.shape
    adv = torch.zeros(b, t - 1, dtype=torch.float32)
    nxt = torch.zeros(b, dtype=torch.float32)
    for u in range(t - 2, -1, -1):
        go = (~terminal[:, u]) & active[:, u + 1]
        delta = reward[:, u] + gamma * value[:, u + 1] * go - value[:, u]
        nxt = torch.where(active[:, u], delta + gamma * lam * go * nxt, 0.0)
        adv[:, u] = nxt
    return adv, adv + value[:, :-1]


class Value(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, hidden):
        return self.net(hidden.float())[..., 0]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("init", type=Path, help="own BC checkpoint (meleebot.model.save format)")
    ap.add_argument("run_dir", type=Path, help="must not be the BC directory and must not already exist")
    ap.add_argument("--source", type=Path, required=True, help="melee-llm checkout containing train/meleebot")
    ap.add_argument("--steps", type=int, choices=(1, 2), default=1)
    ap.add_argument("--envs", type=int, default=2)
    ap.add_argument("--unroll", type=int, default=128, help="train frames after one context-length warm-up")
    ap.add_argument("--threads", type=int, choices=(1, 2), default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--value-lr", type=float, default=3e-4)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--kl", type=float, default=0.1, help="KL(pi || frozen BC) leash coefficient")
    ap.add_argument("--guard", type=float, default=0.005, help="rollback if KL(old || new) exceeds this")
    ap.add_argument("--gamma", type=float, default=0.997)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--damage", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=37001)
    ap.add_argument("--delay", type=int, default=0)
    a = ap.parse_args(argv)

    a.init = a.init.resolve()
    a.run_dir = a.run_dir.resolve()
    a.source = a.source.resolve()
    if not a.init.is_file():
        ap.error(f"missing BC checkpoint: {a.init}")
    if a.run_dir.exists():
        ap.error(f"run_dir already exists (refusing overwrite): {a.run_dir}")
    if a.run_dir == a.init.parent or a.run_dir in a.init.parents:
        ap.error("run_dir must be independent of the BC checkpoint")
    train_root = a.source / "train"
    if not (train_root / "meleebot" / "rl" / "env.py").is_file():
        ap.error("--source is not a compatible melee-llm checkout")
    sys.path.insert(0, str(train_root))

    # Imports intentionally prove that the existing simulator and ABI are available.
    from meleebot.model import HEADS, load, save
    from meleebot.rl.env import STAGE_IDS, SelfPlay, reward, to_inputs
    from meleebot.rl.policy import Actor
    from meleebot.schema import CHARACTERS

    os.environ.setdefault("OMP_NUM_THREADS", str(a.threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(a.threads))
    torch.set_num_threads(a.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cpu")

    input_file_hash = sha256(a.init)
    model, ck = load(a.init, device)
    if model.config.pos != "rope" or model.config.features != "v1":
        raise SystemExit("pilot requires the declared own-Fox ABI: pos=rope, features=v1")
    teacher = copy.deepcopy(model).eval().requires_grad_(False)
    opponent = copy.deepcopy(model).eval().requires_grad_(False)
    value = Value(model.config.width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    vopt = torch.optim.AdamW(value.parameters(), lr=a.value_lr)
    before_hash = state_sha256(model)
    before_params = {k: v.detach().clone() for k, v in model.state_dict().items()}

    fox = CHARACTERS.index("FOX")
    def matchup(rng, _i):
        return rng.choice(STAGE_IDS), fox, fox

    env = SelfPlay(a.envs, matchup, seed=a.seed)
    ids = np.arange(a.envs)
    learner = Actor(model, ck, ids, 0, delay=a.delay, device="cpu", graphs=False)
    rival = Actor(opponent, ck, ids, 1, delay=a.delay, device="cpu", graphs=False)
    inputs = np.zeros((a.envs, 2), env.env.raw_action_view.dtype["players"].base)
    frames, frame_id = env.frames.copy(), env.frame_id.copy()
    last_done = np.zeros(a.envs, bool)
    keys = ("num", "actions", "me_char", "opp_char", "stage", "delay", "rank", "win")
    total_frames = 0
    a.run_dir.mkdir(parents=True)
    log_path = a.run_dir / "rl.jsonl"
    public_args = {**vars(a), "init": a.init.name, "run_dir": a.run_dir.name,
                   "source": "pinned melee-llm snapshot; see sources.lock.json"}
    manifest = dict(kind="own-fox-rl-pilot", claim="plumbing-only; no strength claim", args=public_args,
        checkpoint_sha256=input_file_hash, checkpoint_state_sha256=before_hash,
        environment="meleebot.rl.env.SelfPlay / melee-sim-light", opponent="frozen BC Fox clone",
        reward="stock differential + 0.01 * damage differential", device="cpu",
        torch_version=torch.__version__, started_at=time.time())
    (a.run_dir / "run.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")

    try:
        with log_path.open("w", buffering=1) as log:
            for step in range(1, a.steps + 1):
                # A complete context warm-up makes full-window learner scoring match the cached actor.
                length = model.config.context + a.unroll
                rec = {k: [] for k in (*keys, *HEADS, "reward", "terminal", "active", "game", "age")}
                t0 = time.time()
                model.eval()
                for _ in range(length):
                    start = frame_id == 0
                    active = (frame_id >= 0) & ~last_done
                    tok = learner.tokens(frames[:, 0], start, env.chars, env.stage)
                    choice = learner.act(tok, start, active)
                    other_tok = rival.tokens(frames[:, 1], start, env.chars[:, ::-1], env.stage)
                    other_choice = rival.act(other_tok, start, active)
                    to_inputs(choice, learner.centers, inputs[:, 0])
                    to_inputs(other_choice, rival.centers, inputs[:, 1])
                    for k in keys:
                        rec[k].append(tok[k])
                    for k in HEADS:
                        rec[k].append(choice[k])
                    rec["active"].append(active)
                    rec["game"].append(learner.game.cpu().numpy())
                    rec["age"].append(learner.age.copy())
                    previous = frames
                    out, done, fresh = env.step(inputs)
                    frames = out.copy()
                    r = reward(previous[:, 0], frames[:, 0], a.damage)
                    r[fresh] = 0
                    rec["reward"].append(np.where(active, r, 0).astype(np.float32))
                    rec["terminal"].append(done)
                    last_done, frame_id = done, env.frame_id.copy()
                total_frames += length * a.envs
                data = {k: np.stack(v, 1) for k, v in rec.items()}
                batch = {k: torch.as_tensor(data[k], device=device) for k in (*keys, *HEADS)}
                active_t = torch.as_tensor(data["active"], dtype=torch.bool)
                game_t = torch.as_tensor(data["game"])
                pos = torch.as_tensor(data["age"])
                mask = window_mask(game_t, active_t)
                cut = model.config.context

                with torch.no_grad():
                    old_logits, hidden = logits_for(model, batch, mask, pos, HEADS)
                    ref_logits, _ = logits_for(teacher, batch, mask, pos, HEADS)
                    old_lp = logprob(old_logits, batch, HEADS)
                    values = value(hidden).float()
                    ent_before = categorical_entropy([x[:, cut:-1] for x in old_logits])
                rewards = torch.as_tensor(data["reward"], dtype=torch.float32)
                terminals = torch.as_tensor(data["terminal"], dtype=torch.bool)
                adv, returns = discounted_advantage(rewards, values, terminals, active_t, a.gamma, a.lam)
                train = active_t[:, cut:-1]
                if not train.any():
                    raise RuntimeError("no active post-countdown simulator frames; increase --unroll")
                m = train.float()
                A = adv[:, cut:]
                A = (A - (A * m).sum() / m.sum()) / ((((A - (A * m).sum() / m.sum()) ** 2) * m).sum()
                                                          / m.sum()).sqrt().clamp_min(1e-6)

                saved = copy.deepcopy(model.state_dict())
                new_logits, new_hidden = logits_for(model, batch, mask, pos, HEADS)
                segment = [x[:, cut:-1] for x in new_logits]
                lp = logprob(segment, {k: batch[k][:, cut:-1] for k in HEADS}, HEADS)
                old = old_lp[:, cut:-1]
                ratio = (lp - old).clamp(max=20).exp()
                surrogate = torch.minimum(ratio * A, ratio.clamp(1 - a.clip, 1 + a.clip) * A)
                pg = -(surrogate * m).sum() / m.sum()
                leash = (categorical_kl(segment, [x[:, cut:-1] for x in ref_logits]) * m).sum() / m.sum()
                policy_loss = pg + a.kl * leash
                opt.zero_grad(set_to_none=True)
                policy_loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not torch.isfinite(policy_loss) or not torch.isfinite(grad_norm):
                    raise RuntimeError("non-finite policy update")
                opt.step()

                vpred = value(new_hidden.detach())[:, cut:-1]
                vf = (((vpred - returns[:, cut:]) ** 2) * m).sum() / m.sum()
                vopt.zero_grad(set_to_none=True)
                vf.backward()
                vopt.step()

                with torch.no_grad():
                    post_logits, _ = logits_for(model, batch, mask, pos, HEADS)
                    moved = (categorical_kl([x[:, cut:-1] for x in old_logits],
                                            [x[:, cut:-1] for x in post_logits]) * m).sum() / m.sum()
                    ref_kl = (categorical_kl([x[:, cut:-1] for x in post_logits],
                                             [x[:, cut:-1] for x in ref_logits]) * m).sum() / m.sum()
                    ent_after = (categorical_entropy([x[:, cut:-1] for x in post_logits]) * m).sum() / m.sum()
                guarded = float(moved) > a.guard
                if guarded:
                    model.load_state_dict(saved)
                line = dict(step=step, frames=total_frames, rollout_s=round(time.time() - t0, 3),
                            reward_sum=float(rewards[:, cut:].sum()),
                            reward_per_active_frame=float((rewards[:, cut:] * active_t[:, cut:]).sum()
                                                          / active_t[:, cut:].sum().clamp_min(1)),
                            pg=float(pg.detach()), value_loss=float(vf.detach()),
                            kl_ref=float(ref_kl), kl_step=float(moved), guard_threshold=a.guard,
                            guarded=guarded, entropy_before=float((ent_before * m).sum() / m.sum()),
                            entropy_after=float(ent_after), grad_norm=float(grad_norm),
                            active_frames=int(active_t[:, cut:].sum()))
                print(json.dumps(line), flush=True)
                log.write(json.dumps(line) + "\n")
                if guarded:
                    raise RuntimeError("KL guard rolled back the policy update; lower --lr and rerun in a new directory")
    finally:
        env.close()

    after_hash = state_sha256(model)
    max_delta = max(float((model.state_dict()[k] - before_params[k]).abs().max())
                    for k in before_params if model.state_dict()[k].is_floating_point())
    if after_hash == before_hash or max_delta == 0:
        raise RuntimeError("pilot completed without changing policy weights")
    final_input_hash = sha256(a.init)
    if final_input_hash != input_file_hash:
        raise RuntimeError("the BC checkpoint changed during the pilot")
    out = a.run_dir / "rl_last.pt"
    extra = {k: v for k, v in ck.items() if k not in ("config", "state")}
    save(out, model, dict(extra, training_stage="own-fox-rl-pilot", rl_parent=a.init.name,
                          rl_parent_sha256=input_file_hash, rl_steps=a.steps, rl_seed=a.seed,
                          claim="plumbing-only; requires separate frozen evaluation"))
    result = dict(status="PASS", input_checkpoint=a.init.name, input_sha256=input_file_hash,
                  input_state_sha256=before_hash, output_checkpoint=out.name, output_sha256=sha256(out),
                  output_state_sha256=after_hash, max_abs_parameter_delta=max_delta,
                  policy_changed=True, bc_unchanged_sha256=final_input_hash, steps=a.steps, seed=a.seed,
                  evidence=[log_path.name, "run.json"],
                  interpretation="PPO plumbing verified; strength not evaluated")
    (a.run_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
