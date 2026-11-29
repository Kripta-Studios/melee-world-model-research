import numpy as np
from pilot_v4 import LEVELS, draw


def test_common_uniform_draw_boundaries():
    p=np.asarray([.2,.3,.5])
    assert draw(p,0)==0 and draw(p,.200001)==1 and draw(p,.500001)==2 and draw(p,1)==2


def test_successive_halving_budget_is_fixed():
    actions=(8,4,2)
    assert sum(branches*decisions*12*n for (branches,decisions,_),n in zip(LEVELS,actions))==3648
    assert [keep for _,_,keep in LEVELS]==[4,2,1]
