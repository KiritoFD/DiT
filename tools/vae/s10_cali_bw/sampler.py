"""Three-stream mixture sampler (VAE.md section 3).

    stream A 65% : all train images, shuffled without replacement, cyclic
    stream B 25% : scripts {kai=3, xing=9, cao=8} balanced; inside a script,
                   slot ~ sqrt(n_slot), image uniform within slot
    stream C 10% : all scripts balanced, same slot rule

State is explicit (permutation cursor + python/numpy RNGs) so resume restores
the exact sampling cursor.
"""
from __future__ import annotations

import numpy as np

FOCUS_SCRIPTS = (3, 9, 8)          # 楷 行 草
W_A, W_B = 0.65, 0.90              # C gets the remaining 0.10


class SlotIndex:
    """Precomputed per-script slot -> image indices, weights ~ sqrt(n)."""

    def __init__(self, train_idx, script_of, slot_of):
        # slot_of: int array aligned with global row index
        self.by_script = {}
        for s in np.unique(script_of[train_idx]):
            sidx = train_idx[script_of[train_idx] == s]
            slots = {}
            for sl in np.unique(slot_of[sidx]):
                if sl < 0:                      # null-calligrapher: stream A only
                    continue
                slots[int(sl)] = sidx[slot_of[sidx] == sl]
            items = sorted(slots.items())
            if not items:
                continue                     # script has only null-callig rows
            self.by_script[int(s)] = {
                "slots": [v for _, v in items],
                "slot_ids": [k for k, _ in items],
                "w": np.sqrt([len(v) for _, v in items], dtype=np.float64),
            }
            self.by_script[int(s)]["w"] /= self.by_script[int(s)]["w"].sum()

    def sample(self, script, rng):
        d = self.by_script[int(script)]
        si = rng.choice(len(d["slots"]), p=d["w"])
        pool = d["slots"][si]
        return int(pool[rng.integers(len(pool))])


class ThreeStreamSampler:
    def __init__(self, train_idx, script_of, slot_of, seed=0,
                 w_full=0.65, w_focus=0.25):
        self.train_idx = np.asarray(train_idx, np.int64)
        self.script_of = script_of
        self.slot_index = SlotIndex(self.train_idx, script_of, slot_of)
        self.focus_scripts = [s for s in FOCUS_SCRIPTS
                              if s in self.slot_index.by_script]
        self.all_scripts = sorted(self.slot_index.by_script)
        self.w_full = w_full
        self.w_focus_end = w_full + w_focus
        self.rng = np.random.default_rng(seed)
        self._perm = self.rng.permutation(len(self.train_idx))
        self._cursor = 0

    # ------------------------------------------------------------- stream A
    def _next_full(self):
        if self._cursor >= len(self._perm):
            self._perm = self.rng.permutation(len(self.train_idx))
            self._cursor = 0
        i = int(self._perm[self._cursor])
        self._cursor += 1
        return int(self.train_idx[i])

    def _next_balanced(self, scripts):
        s = scripts[int(self.rng.integers(len(scripts)))]
        return self.slot_index.sample(s, self.rng)

    def sample_batch(self, bs):
        out = np.empty(bs, np.int64)
        for i in range(bs):
            u = self.rng.random()
            if u < self.w_full:
                out[i] = self._next_full()
            elif u < self.w_focus_end:
                out[i] = self._next_balanced(self.focus_scripts)
            else:
                out[i] = self._next_balanced(self.all_scripts)
        return out

    def state_dict(self):
        return {"cursor": self._cursor,
                "perm": self._perm,
                "rng": self.rng.bit_generator.state}

    def load_state_dict(self, st):
        self._cursor = int(st["cursor"])
        self._perm = np.asarray(st["perm"], np.int64)
        self.rng.bit_generator.state = st["rng"]
