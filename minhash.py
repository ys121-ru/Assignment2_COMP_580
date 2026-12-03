# -*- coding: utf-8 -*-
"""
Created on Sun Nov 29 21:37:56 2026

@author: Yu-Ching
"""

import mmh3

K = 3            # three-word shingles
NUM_PERM = 128   # 128 hash functions (seeds 0..127)


def shingle(text, k=K):
    words = text.lower().split()             # split on any whitespace, ignore case
    if len(words) < k:                       # short text: the whole text is one shingle
        return {" ".join(words)}
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def minhash(inputset, hashkey):
    return min(mmh3.hash(x, hashkey, False) for x in inputset)


def signature(text):
    """Compute once per text and store it: 128 min-hash values."""
    s = shingle(text)
    return [minhash(s, hashkey) for hashkey in range(NUM_PERM)]


def Jaccard_sim(sigA, sigB):
    """Estimated Jaccard = fraction of matching signature positions."""
    return sum(a == b for a, b in zip(sigA, sigB)) / NUM_PERM


class LSH:
    """Banding: split each signature into `bands` bands of `rows` values.
    Two items become candidates if any band is identical.
    32 x 4 catches pairs with Jaccard above roughly (1/32)^(1/4) = 0.42."""

    def __init__(self, bands=32, rows=4):
        assert bands * rows == NUM_PERM
        self.bands, self.rows = bands, rows
        self.buckets = [dict() for _ in range(bands)]

    def _keys(self, sig):
        for b in range(self.bands):
            yield b, tuple(sig[b * self.rows:(b + 1) * self.rows])

    def insert(self, key, sig):
        for b, band in self._keys(sig):
            self.buckets[b].setdefault(band, []).append(key)

    def query(self, sig):
        found = set()
        for b, band in self._keys(sig):
            found.update(self.buckets[b].get(band, ()))
        return found
