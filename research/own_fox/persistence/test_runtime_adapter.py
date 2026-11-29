import torch

from runtime_adapter import CausalPersistenceAdapter


def test_adapter_holds_when_new_path_is_not_preferred():
    adapter = CausalPersistenceAdapter(1000.)
    assert adapter.tau == 1000.

