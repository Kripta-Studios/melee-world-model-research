# Counterfactual KO-support study

## Result before any further Q fitting

Six fresh natural roots were found immediately before strict edge/high-percent
opportunities: three against Faynt-10M-Base and three against
Faynt-10M-Arena. Six candidate continuations were evaluated for 180 and 240
frames from every root.

- No root supported a KO by 180 frames.
- One of six roots (16.7%) supported any KO by 240 frames.
- The only supported root was Base seed `91266302`: shine dealt 4.98 damage,
  took 0 damage through frame 180 and 1.0 through frame 240, and removed the
  stock by frame 240.
- Base support was 1/3 roots; Arena support was 0/3.
- The successful stock loss was hit-confirmed. It is not an unhit opponent
  self-destruct.

This is a support audit, not a learned-policy result. It says the tested macro
repertoire can convert at least one natural Base edge root, but provides no
evidence that these macros can convert an Arena root.

## Root sharing and exactness

The native simulator exposes checkpoint/rollback, but Faynt's recurrent cache
and random generator live outside that checkpoint. Claiming native rollback as
an exact Faynt counterfactual would therefore be false.

`run.py` instead repeats the full natural prefix separately for every branch.
Each copy starts with the same simulator seed, candidate sampling seed, Faynt
seed, empty recurrent caches and frozen weights. Only the candidate action at
the discovered root diverges. A SHA-256 over every pre-root structured frame
and both physical-controller inputs must match bit-for-bit across all six arms;
the runner aborts on any mismatch. All 36 branch prefixes passed. Faynt then
reacts normally with its own cache and RNG as the branches diverge.

This is exact full-prefix replay, not O(1) state restoration. It is slower but
does not pretend that Faynt cache/RNG was snapshotted. No Faynt controller
action is exported as a training label; only prefix hashes and outcomes are
stored.

`report.json` contains per-variant and per-arm KO, damage and counterattack
costs. `verify.py` checks root/arm coverage, prefix identity and the single
hit-confirmed KO.
