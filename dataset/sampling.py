import math

import torch
from torch.utils.data import Sampler


class MixedSourceBatchSampler(Sampler):
    """Homogeneous microbatches, identical source schedule on all DDP ranks.

    One epoch covers paired data once (padded to a full global batch); Syn is
    shuffled/cycled to the requested share. Collation never needs fake clean
    images. set_epoch determines both source order and sample permutations.
    """

    def __init__(
        self,
        paired_size,
        syn_size,
        batch_size,
        syn_fraction=1 / 3,
        rank=0,
        world_size=1,
        seed=42,
    ):
        if min(paired_size, syn_size, batch_size, world_size) <= 0:
            raise ValueError("Empty source or invalid batch size")
        if not 0 < syn_fraction < 1:
            raise ValueError("syn_fraction must be between0 and1")
        if not 0 <= rank < world_size:
            raise ValueError("Invalid rank")
        self.sizes = (paired_size, syn_size)
        self.batch_size = batch_size
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.epoch = 0
        paired_batches = math.ceil(paired_size / (batch_size * world_size))
        syn_batches = max(1, round(paired_batches * syn_fraction / (1 - syn_fraction)))
        self.counts = (paired_batches, syn_batches)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return sum(self.counts)

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        width = self.batch_size * self.world_size
        queues = []
        for source, (size, count) in enumerate(zip(self.sizes, self.counts)):
            indexes = []
            while len(indexes) < count * width:
                indexes.extend(torch.randperm(size, generator=generator).tolist())
            queues.append(
                [i + (self.sizes[0] if source else 0) for i in indexes[: count * width]]
            )
        schedule = [0] * self.counts[0] + [1] * self.counts[1]
        schedule = [
            schedule[i]
            for i in torch.randperm(len(schedule), generator=generator).tolist()
        ]
        offsets = [0, 0]
        for source in schedule:
            start = offsets[source] + self.rank * self.batch_size
            yield queues[source][start : start + self.batch_size]
            offsets[source] += width
