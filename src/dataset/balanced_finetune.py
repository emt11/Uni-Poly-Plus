"""Optional FT batching for the existing BASE and ADD256 training datasets."""

from torch.utils.data import BatchSampler, DataLoader, RandomSampler, Subset
import torch

from src.dataset.ua3m_paperfuse import collate


class BalancedBatches(BatchSampler):
    """Keep the shuffled permutation and update count, then move only boundaries."""

    def __init__(self, sampler, batch_size=24):
        super().__init__(sampler, batch_size, drop_last=False)

    def __iter__(self):
        # Materialize the small downstream permutation. This also exhausts the
        # original RandomSampler, preserving the RNG position for the next epoch.
        order = list(self.sampler)
        if len(order) != len(self.sampler) or not order:
            raise ValueError("invalid training permutation length")
        steps = len(self)
        for i in range(steps):
            yield order[i * len(order) // steps:(i + 1) * len(order) // steps]


def balanced_train_loader(dataset, seed):
    """Opt-in replacement for the shuffled training loader only."""
    subset = Subset(dataset, dataset.train)
    generator = torch.Generator().manual_seed(seed)
    sampler = RandomSampler(subset, generator=generator)
    return DataLoader(subset, batch_sampler=BalancedBatches(sampler), generator=generator,
                      collate_fn=collate, num_workers=0)
