import numpy as np
from pilot import Net,features,MACROS
from v3_repertoire import FEATURE_NAMES, Macro, Executor, features_v3

def test_net_shapes():
    import torch
    p,v=Net()(torch.zeros(3,10)); assert p.shape==(3,len(MACROS)) and v.shape==(3,)

def test_feature_perspective_is_ten():
    dtype=np.dtype([("pos_x","f4"),("pos_y","f4"),("percent","f4"),("stocks","i4")])
    s=np.zeros(2,dtype=dtype); s[0]["pos_x"]=-2;s[1]["pos_x"]=3
    assert features(s,0).shape==(10,) and features(s,0)[-2]>0

def test_v3_public_feature_abi_and_repertoire():
    dtype=np.dtype([("pos_x","f4"),("pos_y","f4"),("speed_air_x_self","f4"),
      ("speed_ground_x_self","f4"),("speed_y_self","f4"),("speed_x_attack","f4"),
      ("speed_y_attack","f4"),("facing","i1"),("on_ground","?"),("jumps_left","i1"),
      ("action_id","i2"),("action_frame","i2")])
    s=np.zeros(2,dtype=dtype); s[0]["pos_x"]=-10;s[1]["pos_x"]=10
    s[0]["facing"]=1;s[1]["facing"]=-1;s[0]["on_ground"]=True
    x=features_v3(s,0,31)
    assert x.shape==(22,) and len(FEATURE_NAMES)==22 and x[10]==x[11]==1
    assert [m.value for m in Macro]==list(range(8))
