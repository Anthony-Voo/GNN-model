"""Register / pin trojans: they fire when they should, only then, and lookalikes stay unlabelled."""
import numpy as np

from ghostgate import circuit as C
from ghostgate import seqtrojan as S


def host(seed=0, gates=400):
    return C.random_circuit(np.random.default_rng(seed), 40, gates)


def test_every_combination_is_live_and_labelled():
    for ti, t in enumerate(S.ALL_TRIGGERS):
        for pi, p in enumerate(S.PAYLOADS):
            for seed in range(4):
                rng = np.random.default_rng(1000 * ti + 10 * pi + seed)
                c = host(seed)
                r = S.insert(rng, c, trigger=t, payload=p)
                assert r is not None, (t, p, seed)
                tc, info = r
                tc.topo_order()  # raises on a combinational loop
                assert tc.labels[:c.n] == [0] * c.n and all(tc.labels[c.n:])
                assert S.observable(tc, info, rng, share=0.002)
                assert info.regs or info.pins


def test_idle_trojan_changes_nothing():
    """While the trigger is off, the original outputs behave exactly as in the clean circuit."""
    for seed in range(40):
        rng = np.random.default_rng(seed)
        c = host(seed)
        tc, info = S.insert(rng, c)
        x = {i: rng.random(512) < 0.5 for i in range(c.n) if c.types[i] == C.PI}
        a = C.simulate(c, 512, inputs=x)
        own = {i: np.zeros(512, bool) for i in range(c.n, tc.n) if tc.types[i] == C.PI}
        b = C.simulate(tc, 512, inputs={**x, **own, **{k: np.full(512, v) for k, v in info.idle.items()}})
        assert (a[c.outputs] == b[tc.outputs[:len(c.outputs)]]).all()


def run(tc, info, cycles, rng, x=None):
    """Clock the trojan's own registers from reset -> trigger value per cycle, state per cycle."""
    st = {q: False for q, _ in info.regs}
    pis = [i for i in range(tc.n) if tc.types[i] == C.PI and i not in st]
    fired, states = [], []
    for _ in range(cycles):
        inp = {i: np.array([rng.random() < 0.5]) for i in pis}
        inp.update({p: np.array([False]) for p in info.pins})
        inp.update({q: np.array([v]) for q, v in st.items()})
        inp.update(x or {})
        v = C.simulate(tc, 1, inputs=inp)
        fired.append(bool(v[info.node, 0]))
        states.append(dict(st))
        st = {q: bool(v[d, 0]) for q, d in info.regs}
    return fired, states


def test_counter_really_counts_to_its_trigger():
    done = 0
    for seed in range(200):
        rng = np.random.default_rng(seed)
        r = S.insert(rng, host(1, 120), trigger="counter", payload="flip")
        w = [q for q, _ in r[1].regs]
        latched = len(w) > 1 and r[1].node == w[-1]
        bits = w[:-1] if latched else w
        if len(bits) > 6:
            continue
        value = sum(r[1].fire[q] << i for i, q in enumerate(bits))
        fired, states = run(r[0], r[1], 400, rng)
        counts = [sum(s[q] << i for i, q in enumerate(bits)) for s in states]
        assert all(b in (a, (a + 1) % (1 << len(bits))) for a, b in zip(counts, counts[1:]))
        if value in counts:
            assert fired.index(True) == counts.index(value) + latched
            done += 1
        else:
            assert not any(fired)
    assert done >= 5


def test_sequence_triggers_fire_when_driven():
    """fsm / event / flag: search for the host inputs that show their pattern, then watch them fire."""
    for t in ("fsm", "event", "flag"):  # (a 32-bit "write" cannot be found by guessing: see below)
        hits = 0
        for seed in range(12):
            rng = np.random.default_rng(seed)
            tc, info = S.insert(rng, host(seed, 150), trigger=t, payload="flip")
            q_d = dict(info.regs)
            st = {q: False for q in q_d}
            for _ in range(600):  # each cycle, pick among 256 random inputs one that moves the state on
                inp = {i: rng.random(256) < 0.5 for i in range(tc.n) if tc.types[i] == C.PI}
                inp.update({q: np.full(256, v) for q, v in st.items()})
                v = C.simulate(tc, 256, inputs=inp)
                if v[info.node].any():
                    hits += 1
                    break
                nxt = np.stack([v[d] for d in q_d.values()])
                score = (nxt * (1 << np.arange(len(nxt)))[:, None]).sum(0)
                best = int(score.argmax())
                st = {q: bool(nxt[i, best]) for i, q in enumerate(q_d)}
        assert hits >= 10, (t, hits)


def test_default_trojans_obey_the_competition_rules():
    for seed in range(150):
        rng = np.random.default_rng(seed)
        c = host(seed % 5, 1500)
        tc, info = S.insert(rng, c)
        new_inputs = {i for i in range(c.n, tc.n) if tc.types[i] == C.PI}
        assert new_inputs == {q for q, _ in info.regs}, "new port"
        assert not info.pins and tc.n - c.n - len(info.regs) <= S.MAX_GATES
        assert len([o for o in tc.outputs if o not in {d for _, d in info.regs}]) <= len(c.outputs)


def test_write_trigger_fires_on_its_value_and_not_before():
    quiet = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        c = host(seed, 300)
        tc, info = S.insert(rng, c, trigger="write", payload="force")
        d0 = info.regs[0][1]
        from ghostgate.sat import can_fire  # some input really shows the value
        assert can_fire(tc, d0, True) is True
        fired, _ = run(tc, info, 60, rng)
        quiet += not any(fired)
    assert quiet >= 15  # only the 8-bit ones may be hit by chance


def test_benign_logic_is_never_labelled():
    for k in S.BENIGN:
        for seed in range(10):
            rng = np.random.default_rng(seed)
            c = host(seed)
            b = S.add_benign(rng, c, kind=k)
            b.topo_order()
            assert b.n > c.n and not any(b.labels)
            tc, _ = S.insert(rng, b)
            assert tc.labels[:b.n] == [0] * b.n


if __name__ == "__main__":
    for f in [v for k, v in list(globals().items()) if k.startswith("test_")]:
        f(); print("ok", f.__name__)
