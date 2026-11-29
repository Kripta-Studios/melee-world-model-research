# Pre-result implementation attempts

No result file was produced and no labels were inspected in either failed
attempt.

1. `2026-11-29T14:55:47+01:00`: import failed before simulator creation because
   the staging directory did not match the code's sibling `own_fox/search`
   layout. The layout alone was corrected.
2. The next attempt reached native branching but raised `RuntimeError: buffer
   length exhausted` during rollback observation. This exposed the documented
   ring-cursor condition already handled by the reused E2 selector. The code
   was amended to call `reset_cursor()` after rollback when `t >= length`.

These corrections were driven by exceptions, not outcome values. The final
result records the hash of the successfully executed code. Failed logs remain
on the Mac staging directory.

The separate reactive generator also had two pre-label exceptions: the native
library path was not exported, then its preregistered descriptive seeds exceeded
the simulator's `uint32` ABI. The successful generator records the exact
`seed & 0xffffffff` value per row; no outcome was produced or inspected before
that mechanical conversion.
