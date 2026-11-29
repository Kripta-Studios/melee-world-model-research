import torch
from run import Ranker

def test_ranker_shapes():
    m=Ranker();x=torch.zeros(5,22);a=torch.arange(5)%8
    assert m.latent(x).shape==(5,64) and m(x,a).shape==(5,2)
