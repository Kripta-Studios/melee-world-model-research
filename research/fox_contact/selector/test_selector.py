from __future__ import annotations
import sys
from pathlib import Path
import unittest
import numpy as np
import hashlib
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from features import v2_feature, v2_feature_matrix, FEATURE_VERSION
from research.fox_contact.selector.dolphin_adapter import _checkpoint
from research.fox_contact.selector.dolphin_adapter_v5 import ContactDolphinPolicy as V5
from research.fox_contact.selector.dolphin_adapter_v5_prior import ContactDolphinPolicy as V5Prior


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.z=np.load(HERE.parents[1]/"fox_e1_firsthit"/"v2"/"dataset.npz")

    def test_features_finite_and_fixed(self):
        z=self.z;x=v2_feature(z["history_slots"][0],z["history_actions"][0],z["candidate_plans"][0,0],z["stage"][0],-1.)
        self.assertEqual(x.ndim,1);self.assertTrue(np.isfinite(x).all());self.assertEqual(FEATURE_VERSION,"contact-causal-v2")

    def test_future_rival_actions_do_not_affect_features(self):
        z=self.z;p=z["candidate_plans"][0,0].copy();a=v2_feature(z["history_slots"][0],z["history_actions"][0],p,z["stage"][0],-1.)
        p[1:,1]["main_x"]=-p[1:,1]["main_x"]
        b=v2_feature(z["history_slots"][0],z["history_actions"][0],p,z["stage"][0],-1.)
        np.testing.assert_array_equal(a,b)

    def test_vectorized_feature_identity(self):
        z=self.z;logp=np.arange(8,dtype=float).reshape(2,4)/10
        batch=v2_feature_matrix(z["history_slots"][:2],z["history_actions"][:2],z["candidate_plans"][:2],z["stage"][:2],logp)
        scalar=np.stack([v2_feature(z["history_slots"][i],z["history_actions"][i],z["candidate_plans"][i,j],z["stage"][i],logp[i,j]) for i in range(2) for j in range(4)])
        np.testing.assert_array_equal(batch,scalar)

    def test_checkpoint_relocates_and_verifies(self):
        ck=HERE.parents[1]/"own_fox"/"train"/"weights"/"step25300.pt"
        h=hashlib.sha256(ck.read_bytes()).hexdigest()
        got=_checkpoint({"base_checkpoint":"Z:/absent/private/checkpoint.pt","base_checkpoint_sha256":h})
        self.assertEqual(got.resolve(),ck.resolve())

    def test_v5_macro_geometry_and_control_domain(self):
        def player(x,y,percent=0,on_ground=True,off_stage=False):
            return SimpleNamespace(position=SimpleNamespace(x=x,y=y),percent=percent,on_ground=on_ground,
                                   off_stage=off_stage,invulnerable=False,hitstun_frames_left=0,hitlag_left=0)
        q=V5.__new__(V5);q.port,q.opp,q._cooldown=1,2,0
        cases=[(player(0,0),player(6,0,70),"up_smash"),(player(50,0),player(62,0,70),"forward_smash"),
               (player(0,0),player(5,8,70,False),"jump_up_air"),(player(0,4,on_ground=False),player(4,8,70,False),"air_up")]
        for me,opp,kind in cases:
            q._cooldown=0;got=q._make_macro(SimpleNamespace(players={1:me,2:opp}));self.assertEqual(got[0],kind)
            for ctrl in got[1]:
                self.assertTrue(all(0<=v<=1 for v in (*ctrl["main"],*ctrl["c"],ctrl["l"],ctrl["r"])))
        self.assertTrue(issubclass(V5Prior,V5))


if __name__=="__main__":unittest.main()
