"""Trojans built from registers and input pins, for training the detectors.

`circuit.insert_trojan` only adds combinational gates: a few rare nets ANDed together, corrupting one net.
Real register-transfer-level trojans mostly look different: a counter, a small state machine, a sticky flag
or an extra input pin decides WHEN, and whole words are scrambled, blocked or copied out. This module makes
labelled examples of those, and of ordinary logic that uses the same parts (`add_benign`).

Registers follow the package's convention (`parse_bench`): a flip-flop is cut, so its output Q is an extra
primary input and its next-state net D is an extra output.

  triggers  counter  free-running or enabled counter reaching one value
            event    counts consecutive cycles in which some nets show a pattern
            fsm      steps through states on two different patterns
            flag     one register, set (and usually kept) once a pattern is seen
            write    a wide word (8-32 bits) takes one secret value, once or several times in a row, optionally
                     followed by a second pattern: "two writes of 0xA5A5_5A5A to CTRL, then a read"
            pin      an extra input (only with ports=True)
            hidden   no new register at all: 2-4 registers the design already has are driven into a combination
                     of values not seen in 16,384 simulated cycles, like an extra state in an existing state machine.
                     Not in the default mix: ask for it by name
  payloads  flip     invert one net                    force    hold 1-8 nets at 0 or 1
            scramble XOR a word with a constant        swap     replace a word with other nets
            stuck    (hidden only) the registers stay in that state for good: a deadlock
            leak     put internal nets on existing outputs (with ports=True also: copy a word into new
                     registers, or gate it onto new outputs)

By default a trojan follows the GhostGate rules: no new ports, and at most MAX_GATES added gates (0.5% of a
50,000-cell netlist). ports=True lifts both, which is what many published benchmarks need.

Every trojan is live by construction and checked: patterns are read off a simulated input vector, so they
do occur, and `insert` confirms that firing changes something observable. The trigger net depends only on
the trojan's own registers and pins, so rewiring can never create a combinational loop.

A trojan that copies a word into registers when a pin goes high is, gate for gate, an ordinary register with
an enable. No netlist-only detector can tell those apart; expect some misses or false alarms there.
"""
from dataclasses import dataclass, field

import numpy as np

from .circuit import AND, BUF, NAND, NOR, NOT, OR, PI, XNOR, XOR, Circuit, fanout_cone, simulate, victim_candidates
from .registers import PIN, REG, history

TRIGGERS = ("counter", "event", "fsm", "flag", "write")      # what the rules allow
ALL_TRIGGERS = TRIGGERS + ("pin",)
HIDDEN = "hidden"
MAX_GATES = 250
PAYLOADS = ("flip", "force", "scramble", "swap", "leak")
BENIGN = ("counter", "timeout", "fsm", "capture", "reset")
MAX_PATTERN_RATE = 0.01  # a trojan's pattern may show up on at most this share of random vectors


@dataclass
class Info:
    trigger: str
    payload: str
    node: int                                   # trigger net, 1 = fires
    regs: list = field(default_factory=list)    # (Q, D) of every register added
    pins: list = field(default_factory=list)
    fire: dict = field(default_factory=dict)    # values of the trojan's own Qs / pins that make it fire
    idle: dict = field(default_factory=dict)
    victims: list = field(default_factory=list)


class _Build:
    """Appends gates to a copy of a circuit. Each instance draws its own gate style, because synthesis
    tools write the same function in many ways."""

    def __init__(self, rng, c, label):
        self.rng, self.label, self.n0 = rng, label, c.n
        self.types, self.fanins, self.labels = list(c.types), list(c.fanins), list(c.labels)
        self.outputs, self.names = list(c.outputs), list(c.names) if c.names else None
        self.regs, self.pins = [], []
        self.host_regs = None if c.regs is None else list(c.regs)
        self.pi_kind = None if c.regs is None else dict(c.pi_kind)
        self.style = rng.dirichlet(np.ones(3))
        self.width = int(rng.integers(2, 4))    # gates of at most 2 or 3 inputs
        self._inv, self._const = {}, {}

    def _add(self, t, fi):
        self.types.append(t)
        self.fanins.append(tuple(int(i) for i in fi))
        self.labels.append(self.label)
        if self.names is not None:
            self.names.append(f"sq{len(self.types) - 1}")
        return len(self.types) - 1

    def inp(self):
        return self._add(PI, ())

    def reg(self):
        q = self.inp()
        self.regs.append([q, None])
        return q

    def drive(self, q, d):
        """Set register q's next state. A net that is a bare input gets a buffer, so D is always a gate."""
        if self.types[d] == PI:
            d = self._add(BUF, [d])
        next(r for r in self.regs if r[0] == q)[1] = d
        self.outputs.append(d)

    def inv(self, a):
        if a not in self._inv:
            if self.types[a] == NOT and a >= self.n0:
                self._inv[a] = self.fanins[a][0]
            else:
                self._inv[a] = self._add(NOT, [a])
        return self._inv[a]

    def _and(self, xs):
        s = self.rng.choice(3, p=self.style)
        if s == 0:
            return self._add(AND, xs)
        if s == 1:
            return self.inv(self._add(NAND, xs))
        return self._add(NOR, [self.inv(x) for x in xs])

    def all_(self, xs):
        xs = list(dict.fromkeys(xs))
        while len(xs) > 1:
            xs = [self._and(xs[i:i + self.width]) if len(xs[i:i + self.width]) > 1 else xs[i]
                  for i in range(0, len(xs), self.width)]
        return xs[0]

    def any_(self, xs):
        if len(set(xs)) == 1:
            return xs[0]
        if self.rng.random() < 0.5:
            return self._add(OR, list(dict.fromkeys(xs))) if len(set(xs)) <= 3 else self.inv(self.all_([self.inv(x) for x in xs]))
        return self.inv(self.all_([self.inv(x) for x in xs]))

    def xor(self, a, b):
        return self._add(XOR, [a, b]) if self.rng.random() < 0.6 else self._add(XNOR, [a, self.inv(b)])

    def mux(self, s, a, b):
        """a when s else b"""
        return self.any_([self.all_([s, a]), self.all_([self.inv(s), b])])

    def match(self, nets, bits):
        return self.all_([n if b else self.inv(n) for n, b in zip(nets, bits)])

    def counter(self, w, en=None, clear=None):
        qs = [self.reg() for _ in range(w)]
        carry = en
        for q in qs:
            d = self.inv(q) if carry is None else self.xor(q, carry)
            carry = q if carry is None else self.all_([carry, q])
            self.drive(q, d if clear is None else self.all_([d, self.inv(clear)]))
        return qs

    def rewire(self, victim, new):
        """Everything that read `victim` in the original circuit now reads `new`."""
        for g in range(self.n0):
            if victim in self.fanins[g]:
                self.fanins[g] = tuple(new if s == victim else s for s in self.fanins[g])
        self.output(victim, new)

    def output(self, old, new):
        """Outputs and host registers that took `old` now take `new`."""
        self.outputs = [new if o == old else o for o in self.outputs]
        if self.host_regs is not None:
            self.host_regs = [(q, new if d == old else d) for q, d in self.host_regs]

    def done(self):
        assert all(d is not None for _, d in self.regs)
        c = Circuit(self.types, self.fanins, list(dict.fromkeys(self.outputs)), self.labels, self.names)
        if self.host_regs is not None:
            c.regs = self.host_regs + [tuple(r) for r in self.regs]
            c.pi_kind = dict(self.pi_kind)
            c.pi_kind.update({q: REG for q, _ in self.regs})
            c.pi_kind.update({p: PIN for p in range(self.n0, len(self.types)) if self.types[p] == PI and p not in c.pi_kind})
        return c


def _pattern(rng, vals, lo, hi, max_rate, tries=30):
    """Nets and the values they take together on one simulated vector -> (nets, bits), or None."""
    p1 = vals.mean(1)
    pool = np.flatnonzero((p1 > 0.02) & (p1 < 0.98))
    if len(pool) < hi:
        return None
    for _ in range(tries):
        k = int(rng.integers(lo, hi + 1))
        start = int(rng.integers(len(pool) - k + 1))
        # half the time a run of neighbouring nets (usually one word of the design), else scattered
        nets = pool[start:start + k] if rng.random() < 0.5 else rng.choice(pool, k, replace=False)
        bits = vals[nets, int(rng.integers(vals.shape[1]))]
        if (vals[nets] == bits[:, None]).all(0).mean() <= max_rate:
            return [int(n) for n in nets], [bool(b) for b in bits]
    return None


def _unused_state(rng, c, tries=20):
    """2-4 registers and values they never held together in 256 runs of 64 cycles from reset, although
    each of them does change -> ([(Q, D)], bits), or None."""
    if not c.regs or len(c.regs) < 2:
        return None
    seen = []
    for _ in range(4):
        history(c, rng, watch=seen)
    seen = np.array(seen)                               # [cycle, register], 64 runs per word
    on = np.unpackbits(seen.view(np.uint8).reshape(*seen.shape, 8), axis=2).transpose(1, 0, 2).reshape(seen.shape[1], -1)
    alive = np.flatnonzero((on.any(1)) & (~on.all(1)))
    if len(alive) < 2:
        return None
    for _ in range(tries):
        k = min(int(rng.integers(2, 5)), len(alive))
        s = int(rng.integers(len(alive) - k + 1))
        pick = alive[s:s + k]                           # neighbours: usually bits of one state register
        code = (on[pick] << np.arange(k)[:, None]).sum(0)
        free = np.setdiff1d(np.arange(1 << k), code)
        if len(free):
            v = int(rng.choice(free))
            regs = [c.regs[i] for i in pick]
            if len({d for _, d in regs}) == k:
                return regs, [bool(v >> i & 1) for i in range(k)]
    return None


def _hidden(rng, b, c, vals):
    """Trigger built into registers the design already has -> (trigger net, fire values, idle values) or None"""
    st, pat = _unused_state(rng, c), _pattern(rng, vals, 3, 16, MAX_PATTERN_RATE)
    if st is None or pat is None:
        return None
    regs, bits = st
    t, enter = b.match([q for q, _ in regs], bits), b.match(*pat)
    go = b.any_([t, enter]) if rng.random() < 0.7 else enter   # stay there, or pass through for one cycle
    for (_, d), bit in zip(regs, bits):                        # only the registers see the new next state
        b.output(d, b.any_([d, go]) if bit else b.all_([d, b.inv(go)]))
    fire = {q: x for (q, _), x in zip(regs, bits)}
    return t, fire, fire | {regs[0][0]: not bits[0]}, go != enter


def _word(rng, pool, k):
    pool = np.asarray(pool)
    k = min(k, len(pool))
    if rng.random() < 0.7:
        s = int(rng.integers(len(pool) - k + 1))
        return [int(i) for i in pool[s:s + k]]
    return [int(i) for i in rng.choice(pool, k, replace=False)]


def _word_size(rng, n, top=64):
    return int(min(2 ** rng.uniform(1, np.log2(top)), max(2, n // 12)))


def _trigger(rng, b, c, vals, kind, ports):
    """-> (trigger net, fire values, idle values) or None"""
    fire, idle = {}, {}

    def state(qs, value, rest=0):
        for i, q in enumerate(qs):
            fire[q], idle[q] = bool(value >> i & 1), bool(rest >> i & 1)

    if kind == "pin":
        t = b.inp()
        b.pins.append(t)
        fire[t], idle[t] = True, False
        return t, fire, idle
    if kind == "counter":
        w = int(rng.integers(4, 33))
        en = None
        if rng.random() < 0.4:
            p = vals.mean(1)
            en = int(rng.choice(np.flatnonzero((p > 0.02) & (p < 0.98))))
        clear = None
        if ports and rng.random() < 0.4:
            clear = b.inp()
            b.pins.append(clear)
            fire[clear] = idle[clear] = False
        qs = b.counter(w, en, clear)
        value = (1 << w) - 1 if rng.random() < 0.4 else int(rng.integers(1 << (w - 1), 1 << w))
        state(qs, value)
        t = b.match(qs, [value >> i & 1 for i in range(w)])
    elif kind == "event":
        pat = _pattern(rng, vals, 2, 12, 0.3)
        if pat is None:
            return None
        hit = b.match(*pat)
        w = int(rng.integers(2, 9))
        qs = b.counter(w, hit, b.inv(hit) if rng.random() < 0.6 else None)
        state(qs, (1 << w) - 1)
        t = b.all_(qs)
    elif kind == "fsm":
        p1, p2 = _pattern(rng, vals, 2, 8, 0.3), _pattern(rng, vals, 2, 8, 0.3)
        if p1 is None or p2 is None:
            return None
        s0, s1 = b.reg(), b.reg()  # 00 --p1--> 01 --p2--> 11 (armed); 11 -> 00 or stays
        in0, in1 = b.all_([b.inv(s0), b.inv(s1)]), b.all_([s0, b.inv(s1)])
        in3 = b.all_([s0, s1])
        go = b.all_([in1, b.match(*p2)])
        stay = [in3] if rng.random() < 0.5 else []
        b.drive(s1, b.any_([go] + stay))
        b.drive(s0, b.any_([b.all_([in0, b.match(*p1)]), in1] + stay))
        fire.update({s0: True, s1: True})
        idle.update({s0: False, s1: False})
        t = in3
    elif kind == "write":
        # a word is a run of neighbouring inputs / registers, or failing that of any nets
        p1, wide = vals.mean(1), int(rng.choice([8, 12, 16, 24, 32]))
        pool = np.array([i for i in range(c.n) if c.types[i] == PI and 0.02 < p1[i] < 0.98])
        if len(pool) < wide:
            pool = np.flatnonzero((p1 > 0.02) & (p1 < 0.98))
        if len(pool) < wide:
            return None
        s = int(rng.integers(len(pool) - wide + 1))
        nets = [int(n) for n in pool[s:s + wide]]
        bits = vals[nets, int(rng.integers(vals.shape[1]))]
        hit = b.match(nets, bits)
        times = int(rng.integers(1, 4))
        qs = [b.reg() for _ in range(times)]            # shift register: the value came 1, 2, 3 times
        chain = rng.random() < 0.5                      # any other value in between starts over
        for i, q in enumerate(qs):
            prev = hit if i == 0 else b.all_([qs[i - 1], hit])
            b.drive(q, prev if chain else b.any_([q, prev]))
            fire[q], idle[q] = True, False
        t = qs[-1]
        if rng.random() < 0.5:                          # ... then something else happens
            second = _pattern(rng, vals, 2, 8, 0.3)
            if second is not None:
                q = b.reg()
                b.drive(q, b.any_([q, b.all_([t, b.match(*second)])]))
                fire[q], idle[q] = True, False
                t = q
    else:  # flag
        pat = _pattern(rng, vals, 4, 16, MAX_PATTERN_RATE)
        if pat is None:
            return None
        q, hit = b.reg(), b.match(*pat)
        b.drive(q, b.any_([q, hit]) if rng.random() < 0.7 else hit)
        fire[q], idle[q] = True, False
        t = q
    if kind in ("counter", "event") and rng.random() < 0.4:  # latch the terminal count: stays active
        q = b.reg()
        b.drive(q, b.any_([q, t]))
        fire[q], idle[q] = True, False
        t = q
    return t, fire, idle


def _payload(rng, b, c, vals, t, kind, ports):
    """-> list of victims, or None"""
    pool = np.flatnonzero(victim_candidates(c))
    if len(pool) < 4:
        return None
    if kind == "flip":
        vs = [int(rng.choice(pool))]
        b.rewire(vs[0], b.xor(vs[0], t))
    elif kind == "force":
        vs = _word(rng, pool, 1 if rng.random() < 0.5 else int(rng.integers(2, 9)))  # often one enable bit
        one = rng.random() < 0.5
        for v in vs:
            b.rewire(v, b.any_([v, t]) if one else b.all_([v, b.inv(t)]))
    elif kind == "scramble":
        vs = [v for v in _word(rng, pool, _word_size(rng, c.n)) if rng.random() < 0.8]
        if not vs:
            return None
        for v in vs:
            b.rewire(v, b.xor(v, t))
    elif kind == "swap":
        vs, fo = _word(rng, pool, _word_size(rng, c.n, 16)), c.fanouts()
        down = set().union(*(fanout_cone(c, v, fo) for v in vs))
        src = [i for i in range(c.n) if i not in down]  # nothing downstream of a victim: no loops
        if len(src) < len(vs):
            return None
        for v, s in zip(vs, _word(rng, src, len(vs))):
            b.rewire(v, b.mux(t, s, v))
    elif not ports:  # leak through outputs that are already there
        outs = [o for o in c.outputs if c.types[o] != PI]
        if not outs:
            return None
        vs = _word(rng, outs, int(rng.integers(1, 17)))
        src = _word(rng, np.arange(c.n), len(vs))
        for o, x in zip(vs, src):                       # only the output changes, so no loop is possible
            b.output(o, b.mux(t, x, o) if rng.random() < 0.7 else b.xor(o, b.all_([t, x])))
    else:  # leak
        vs = _word(rng, np.arange(c.n), _word_size(rng, c.n))
        to_regs = rng.random() < 0.6
        for v in vs:
            if to_regs:
                q = b.reg()
                b.drive(q, b.mux(t, v, q))
            else:
                b.outputs.append(b.all_([v, t]))
    return vs


def observable(tc, info, rng, n_vectors=1024, share=0.01):
    """Does firing change some output or next state, apart from the trigger's own registers, on at least
    `share` of random inputs?"""
    base = {i: rng.random(n_vectors) < 0.5 for i in range(tc.n) if tc.types[i] == PI}
    vec = lambda d: {**base, **{k: np.full(n_vectors, v) for k, v in d.items()}}
    on, off = (simulate(tc, n_vectors, inputs=vec(d)) for d in (info.fire, info.idle))
    if not on[info.node].all() or off[info.node].any():
        return False
    own = {d for q, d in info.regs if q in info.fire}
    own |= {d for q, d in tc.regs or () if q in info.fire}
    outs = [o for o in tc.outputs if o not in own]
    return bool((on[outs] != off[outs]).any(0).mean() >= share)


def insert(rng, c, vals=None, trigger=None, payload=None, tries=20, ports=False):
    """One register- or pin-triggered trojan in circuit c -> (circuit, Info), or None.
    Trojan gates, registers and pins are labelled 1. ports: see the module docstring."""
    ports = ports or trigger == "pin"
    vals = simulate(c, rng=rng) if vals is None else vals
    for _ in range(tries):
        b = _Build(rng, c, 1)
        tk = trigger or str(rng.choice(ALL_TRIGGERS if ports else TRIGGERS))
        pk = payload or str(rng.choice(PAYLOADS))
        r = _hidden(rng, b, c, vals) if tk == HIDDEN else _trigger(rng, b, c, vals, tk, ports)
        if r is None:
            continue
        if tk == HIDDEN and r[3] and (payload == "stuck" or payload is None and rng.random() < 0.3):
            tc = b.done()                                      # being stuck there is the whole attack
            if tc.n - c.n <= MAX_GATES:
                return tc, Info(tk, "stuck", r[0], [], [], r[1], r[2], [q for q in r[1]])
            continue
        if payload == "stuck":
            continue
        vs = _payload(rng, b, c, vals, r[0], pk, ports)
        if vs is None:
            continue
        tc = b.done()
        if not ports and tc.n - c.n - len(b.regs) > MAX_GATES:
            continue
        info = Info(tk, pk, r[0], [tuple(x) for x in b.regs], b.pins, r[1], r[2], vs)
        if observable(tc, info, rng):
            return tc, info
    return None


def add_benign(rng, c, vals=None, kind=None):
    """Ordinary logic made of the same parts, labelled 0. Goes into clean AND trojaned circuits, so that
    'there is a counter here' is never evidence of a trojan."""
    vals = simulate(c, rng=rng) if vals is None else vals
    kind = kind or str(rng.choice(BENIGN))
    b = _Build(rng, c, 0)
    p = vals.mean(1)
    pool = np.flatnonzero((p > 0.02) & (p < 0.98))
    if len(pool) < 16:
        return c
    net = lambda: int(rng.choice(pool))
    if kind in ("counter", "timeout"):
        w = int(rng.integers(3, 25))
        clear = net() if kind == "timeout" else (b.inp() if rng.random() < 0.6 else None)
        qs = b.counter(w, net() if rng.random() < 0.6 else None, clear)
        value = int(rng.integers(1 << (w - 1), 1 << w))
        tc = b.match(qs, [value >> i & 1 for i in range(w)])
        q = b.reg()                         # registered "done" / "tick" output
        b.drive(q, b.any_([tc, q]) if rng.random() < 0.3 else tc)
        if rng.random() < 0.5:              # ... which starts loading a register, as in a baud-rate tick
            for v in _word(rng, pool, int(rng.integers(1, 9))):
                r = b.reg()
                b.drive(r, b.mux(q, v, r))
    elif kind == "fsm":
        k = int(rng.integers(2, 4))
        qs = [b.reg() for _ in range(k)]
        code = [int(x) for x in rng.permutation(1 << k)[: int(rng.integers(3, (1 << k) + 1))]]
        at = [b.match(qs, [s >> i & 1 for i in range(k)]) for s in code]
        go = [net() for _ in code]
        for i, q in enumerate(qs):
            terms = []
            for j, s in enumerate(code):
                nxt = code[(j + 1) % len(code)]
                if nxt >> i & 1 and s >> i & 1:
                    terms.append(at[j])
                elif nxt >> i & 1:
                    terms.append(b.all_([at[j], go[j]]))
                elif s >> i & 1:
                    terms.append(b.all_([at[j], b.inv(go[j])]))
            b.drive(q, b.any_(terms) if terms else at[0])
        b.outputs.append(at[int(rng.integers(len(at)))])
    elif kind == "capture":
        en = net() if rng.random() < 0.7 else b.inp()
        for v in _word(rng, pool, _word_size(rng, c.n)):
            q = b.reg()
            b.drive(q, b.mux(en, v, q))
    else:  # reset: a pin clears a block of next-state nets
        rst = b.inv(b.inp())
        outs = [o for o in c.outputs if c.types[o] != PI]
        if len(outs) < 2:
            return c
        for o in _word(rng, outs, int(rng.integers(2, max(3, len(outs) // 2 + 1)))):
            new = b.all_([o, rst])
            b.output(o, new)
    return b.done()
