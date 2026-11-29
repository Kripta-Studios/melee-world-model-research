import unittest
import torch
from decoder import action_key, decode, decode_contact, sample_proposal


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.out = torch.nn.ModuleList([torch.nn.Linear(3, n, bias=False) for n in (2, 3, 4, 2)])
        self.given = torch.nn.ModuleList([torch.nn.Embedding(n, 3) for n in (2, 3, 4)])
        for p in self.parameters(): torch.nn.init.constant_(p, 0.0)


class DecoderTest(unittest.TestCase):
    def setUp(self): self.model, self.hidden = Toy(), torch.zeros(3)

    def test_reproducible_and_complete(self):
        a = sample_proposal(self.model, self.hidden, torch.Generator().manual_seed(7))
        b = sample_proposal(self.model, self.hidden, torch.Generator().manual_seed(7))
        self.assertEqual(action_key(a.action), action_key(b.action))
        self.assertEqual(set(a.action), {"shoulder", "cstick", "stick", "buttons"})

    def test_top_p_one_class(self):
        self.model.out[0].weight.data[0].fill_(10)
        p = sample_proposal(self.model, torch.ones(3), torch.Generator().manual_seed(2), top_p=.01)
        self.assertEqual(p.action["shoulder"], 0)

    def test_ranker_can_decline_intervention(self):
        p, meta = decode(self.model, self.hidden, torch.Generator().manual_seed(3),
                         "change_ranked", {h: 0 for h in ("shoulder", "cstick", "stick", "buttons")},
                         switch_margin=100)
        self.assertFalse(meta["intervened"])
        self.assertEqual(meta["selected"], 0)

    def test_contact_decoder_is_causal_and_toggles_nearby(self):
        centers = torch.tensor([[-80., 0.], [0., 0.], [80., 0.], [0., 0.]])
        p, meta, phase = decode_contact(self.model, self.hidden, torch.Generator().manual_seed(4),
                                        None, centers, 3., 2., True)
        self.assertEqual(set(p.action), set(("shoulder", "cstick", "stick", "buttons")))
        self.assertTrue(meta["close"]); self.assertFalse(phase)


if __name__ == "__main__": unittest.main()
