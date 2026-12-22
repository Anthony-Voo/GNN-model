"""What a register-aware detector sees on top of `circuit.features`.

Cutting every flip-flop (Q becomes an input, D an output) is convenient but hides three things that
register-based trojans live on. This module puts them back:

  links    which next-state net D belongs to which register output Q. Without it a counter is a set of
           unrelated inputs and outputs: nothing shows that it feeds itself.
  kind     whether an input is a register, a real input pin, or just a wire cut at the edge of a window.
  history  signal activity over CYCLES clock cycles from reset, next to the one-shot statistics. With random
           register values a sticky flag looks like a fair coin; run from reset it is a net that never moves.

`Circuit.regs` holds the (Q, D) pairs and `Circuit.pi_kind` the kind of each input. Both are None on circuits
nobody annotated; `extras` then returns None and only plain detectors can score them.
"""
import numpy as np
import torch

from . import circuit as C

REG, PIN, CUT = 0, 1, 2
NUM_EXTRA = 7   # register | pin | cut wire | drives a register | P(1), rarity and toggle rate over time
CYCLES = 64     # clock cycles per run; 64 independent runs are packed into one machine word
_ALL = np.uint64(0xFFFFFFFFFFFFFFFF)


def _popcount(v):
    if hasattr(np, "bitwise_count"):  # numpy >= 2
        return np.bitwise_count(v)
    return np.unpackbits(v.view(np.uint8).reshape(-1, 8), axis=1).sum(1)


def carry(old, new):
    """Copy register annotations to `new` = `old` plus inserted gates (old node numbers unchanged). A payload
    may have replaced a next-state net, in which case the output list shows what took its place."""
    if old.regs is None:
        return new
    moved = dict(zip(old.outputs, new.outputs)) if len(old.outputs) == len(new.outputs) else {}
    new.regs = [(q, moved.get(d, d)) for q, d in old.regs]
    new.pi_kind = dict(old.pi_kind)
    return new


def invent(c, rng):
    """Random circuits have no registers: call some of their inputs registers, fed by some of their outputs."""
    pis = [i for i in range(c.n) if c.types[i] == C.PI]
    outs = [o for o in c.outputs if c.types[o] != C.PI]
    k = min(int(rng.uniform(0, 0.9) * len(pis)), len(outs))
    qs, ds = rng.permutation(pis)[:k], rng.permutation(outs)[:k]
    c.regs = [(int(q), int(d)) for q, d in zip(qs, ds)]
    c.pi_kind = {i: PIN for i in pis}
    c.pi_kind.update({q: REG for q, _ in c.regs})
    return c


def disguise(c, rng):
    """Training windows are full of cut wires, whole designs have none. So that a detector does not depend on
    them, present a window's cut wires as pins and registers in part of the examples."""
    if c.pi_kind and rng.random() < 0.5:
        p = rng.random()
        c.pi_kind = {i: (PIN if rng.random() < p else REG) if k == CUT else k for i, k in c.pi_kind.items()}
    return c


def _levels(c):
    """Gates grouped by (logic depth, type, number of inputs), so each group is one numpy operation."""
    depth, groups = np.zeros(c.n, np.int64), {}
    for u in c.topo_order():
        fi = c.fanins[u]
        if fi:
            depth[u] = 1 + max(depth[s] for s in fi)
            groups.setdefault((int(depth[u]), c.types[u], len(fi)), []).append(u)
    return [(t, np.array(us), np.array([c.fanins[u] for u in us]).T) for (_, t, _), us in sorted(groups.items())]


def history(c, rng, cycles=CYCLES, watch=None):
    """64 random runs of `cycles` clock cycles from the all-zero state -> (P(1), toggle rate) per node.
    An input either changes at random or, in half of the runs, mostly holds its value, as resets, enables
    and mode pins do; otherwise a random reset would keep clearing every counter.
    watch: a list; the packed register values of every cycle are appended to it, in the order of c.regs."""
    groups = _levels(c)
    pis = np.array([i for i in range(c.n) if c.types[i] == C.PI or not c.fanins[i]], np.int64)
    qs = np.array([q for q, _ in c.regs], np.int64)
    ds = np.array([d for _, d in c.regs], np.int64)
    word = lambda n: rng.integers(0, 2 ** 64, n, dtype=np.uint64)
    free = np.setdiff1d(pis, qs)
    v = np.zeros(c.n, np.uint64)
    v[free] = word(len(free))
    lively = word(len(free))
    ones, flips = np.zeros(c.n), np.zeros(c.n)
    for t in range(cycles):
        for ty, us, fi in groups:
            if ty in (C.BUF, C.NOT):
                r = v[fi[0]]
            elif ty in (C.AND, C.NAND):
                r = np.bitwise_and.reduce(v[fi], 0)
            elif ty in (C.OR, C.NOR):
                r = np.bitwise_or.reduce(v[fi], 0)
            else:
                r = np.bitwise_xor.reduce(v[fi], 0)
            v[us] = r ^ _ALL if ty in (C.NOT, C.NAND, C.NOR, C.XNOR) else r
        if watch is not None:
            watch.append(v[qs].copy())
        ones += _popcount(v)
        if t:
            flips += _popcount(v ^ prev)
        prev = v.copy()
        rare = word(len(free)) & word(len(free)) & word(len(free)) & word(len(free)) & word(len(free))
        v[free] ^= (word(len(free)) & lively) | (rare & ~lively)
        if len(qs):
            v[qs] = prev[ds]
    return ones / (64 * cycles), flips / (64 * (cycles - 1))


def extras(c, rng):
    """-> (extra features [n, NUM_EXTRA], D of each linked register, its Q), or None if not annotated."""
    if c.regs is None:
        return None
    p, tog = history(c, rng)
    x = np.zeros((c.n, NUM_EXTRA), np.float32)
    for i, k in c.pi_kind.items():
        x[i, k] = 1
    d, q = (np.array([r[j] for r in c.regs], np.int64) for j in (1, 0))
    x[d, 3] = 1
    x[:, 4] = p
    x[:, 5] = -np.log10(np.maximum(np.minimum(p, 1 - p), 1 / (64 * CYCLES))) / 4
    x[:, 6] = tog
    return x, d, q


def model_input(det, c, vals, rng=None):
    """(x, src, dst) tensors for `det`, with the register view if the detector uses it."""
    x, (src, dst) = C.features(c, vals), c.edges()
    if getattr(det, "regs", 0):
        e = extras(c, rng if rng is not None else np.random.default_rng(0))
        if e is None:
            raise ValueError("this detector needs register information: load the design with parse_bench")
        x, src, dst = np.concatenate([x, e[0]], 1), np.concatenate([src, e[1]]), np.concatenate([dst, e[2]])
    return torch.from_numpy(x), torch.from_numpy(src), torch.from_numpy(dst)
