# Matched own-Fox next-control versus causal chunks

Both 1.62M-parameter policies completed the preregistered 1,000 FP32 MPS
updates on the Mac mini. Each processed 4,096,000 sampled tokens. Their random
initial state, ordered train windows, fixed validation windows, optimizer,
schedule, data hashes and parameter count match exactly. No sealed test data was
read and the final update was exported without selection.

On the common realized-future pilot24 targets, the chunk policy was worse at
the immediate controller: 62.07% exact versus 64.13% for next-control
(-2.06 percentage points). Across h=4..8 it was better on average: 35.31%
versus 33.45% (+1.86 points). These exact metrics are fully autoregressive
across shoulder, c-stick, main stick and buttons. Teacher-forced NLL is labelled
separately in `offline/result.json`. The reused pilot24 split makes all of this
descriptive, not confirmatory.

The preregistered closed-loop simulator was uninformative: in all 32 cells both
policies emitted one unique action, made zero transitions, caused zero contact
or damage and preserved all stocks. The chunk arm completed 3,600 blocks, all
of length eight, with no event interruption. Therefore the identical zero
stock/damage result is policy collapse, not equivalence or game strength. Two
technical root-check attempts and their already-observed outcomes are retained
in `simulator/FIRST_ATTEMPT.md`; the accepted rerun enforces byte-identical
causal player roots before each matched pair.

The simulator findings motivated a factorial diagnostic crossing the two
checkpoints with both decoding methods. Against an active opponent, the
candidate emitted one unique control in 31 of 32 runs. Replanning less often
saved compute. Damage and first contact matched within each of the eight
blocks. [Factorial results](ablation/README.md)

Both checkpoints passed the end-to-end Dolphin smoke. Each then lost all four
main CPU 9 games by four stocks, with zero stock-margin difference in every
paired cell. This stopped the evaluation before Faynt Base or Arena.
[Game results and public replay verifier](game/README.md)

The checkpoints are `checkpoints/next_control.pt` and `checkpoints/chunk_4_8.pt`.
`verification.json` records hashes and parity checks for the training run.
