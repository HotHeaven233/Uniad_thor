"""Positive selective counts, matching the earlier seeded random-query experiment."""
import random


def positive_counts(seed):
    if not 0 <= seed < 2**32:
        raise ValueError('Expected an unsigned 32-bit seed')
    rng = random.Random(f'count/{seed}')
    lo, stop, count = 32, 40000, 100
    return [rng.randrange(lo+i*(stop-lo)//count, lo+(i+1)*(stop-lo)//count)
            for i in range(count)]
