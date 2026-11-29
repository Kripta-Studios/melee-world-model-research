from __future__ import annotations
import sys
from pathlib import Path
import unittest
import numpy as np
import hashlib

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from features import v2_feature, v2_feature_matrix, FEATURE_VERSION
from research.fox_contact.selector.dolphin_adapter import _checkpoint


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


if __name__=="__main__":unittest.main()
