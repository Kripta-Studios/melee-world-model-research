import importlib.util
from pathlib import Path
from types import SimpleNamespace


MODULE = Path(__file__).with_name("validate_block.py")


def load_module():
    spec = importlib.util.spec_from_file_location("validate_block", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_final_postframe_stocks_and_unique_winner():
    validator = load_module()
    game = SimpleNamespace(frames=SimpleNamespace(ports=(
        SimpleNamespace(leader=SimpleNamespace(post=SimpleNamespace(stocks=[4, 2]))),
        SimpleNamespace(leader=SimpleNamespace(post=SimpleNamespace(stocks=[4, 0]))),
    )))
    stocks = validator.final_postframe_stocks(game)
    assert stocks == {1: 2, 2: 0}
    assert validator.unique_stock_winner(stocks) == 1
    assert validator.unique_stock_winner({1: 2, 2: 2}) is None
