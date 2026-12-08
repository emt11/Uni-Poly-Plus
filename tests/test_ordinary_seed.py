"""Protect the ordinary seed policy and compatibility with retained initial weights."""
import torch

from src.training import seed_policy
from src.modules import ua3m_paperfuse as native
from src.dataset.ua3m_paperfuse import loader


def test_new_modules_advance_model_rng_and_historical_modules_preserve_it(monkeypatch):
    monkeypatch.setenv(seed_policy.ENV, seed_policy.ORDINARY)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        first = native.modal_modules('TMOL3M')['A2'].weight
        second = native.modal_modules('TMOL3M')['A2'].weight
        assert not torch.equal(first, second)
        torch.default_generator.manual_seed(42)
        assert torch.equal(first, native.modal_modules('TMOL3M')['A2'].weight)
        monkeypatch.delenv(seed_policy.ENV)
        before = torch.get_rng_state()
        legacy = native.modal_modules('TMOL3M')['A2'].weight
        assert torch.equal(before, torch.get_rng_state())
        assert not torch.equal(legacy, first)


def test_shuffle_uses_a_separate_repeatable_stream(monkeypatch):
    monkeypatch.setenv(seed_policy.ENV, seed_policy.ORDINARY)
    def order():
        stream = loader(range(50), list(range(50)), shuffle=True)
        return list(stream.sampler), list(stream.sampler)
    before = torch.get_rng_state()
    first, second = order()
    assert first != second
    assert (first, second) == order()
    assert torch.equal(before, torch.get_rng_state())
    assert loader(range(2), [0, 1]).generator.initial_seed() == 42
