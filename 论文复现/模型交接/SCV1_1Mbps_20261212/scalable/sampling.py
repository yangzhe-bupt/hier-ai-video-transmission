"""Deterministic shuffled epochs with exact once-per-epoch GOP coverage."""
import math
import random


class EpochBatches:
    def __init__(self, size, batch_size, seed):
        if size < 1 or batch_size < 1:
            raise ValueError('Epoch size and batch size must be positive')
        self.size, self.batch_size, self.seed = size, batch_size, seed
        self.steps_per_epoch = math.ceil(size / batch_size)
        self._epoch = None
        self._order = None

    def at(self, step):
        """Return 1-based epoch, indices and boundary for a 1-based step."""
        if step < 1:
            raise ValueError('Step must be positive')
        epoch, batch = divmod(step - 1, self.steps_per_epoch)
        if epoch != self._epoch:
            self._order = list(range(self.size))
            random.Random(self.seed * 1000003 + epoch).shuffle(self._order)
            self._epoch = epoch
        first = batch * self.batch_size
        return epoch + 1, self._order[first:first + self.batch_size], batch + 1 == self.steps_per_epoch
