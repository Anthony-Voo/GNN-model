"""The register view: links survive every edit, and history shows what a cut register hides."""
import numpy as np

from ghostgate import circuit as C
from ghostgate import realdesigns as RD
from ghostgate import registers as RG
from ghostgate import seqtrojan as S

COUNTER = """INPUT(rst)
INPUT(a)
OUTPUT(y)
n = NOT(rst)
""" + "".join(f"q{i} = DFF(d{i})\n" for i in range(12)) + "x0 = NOT(q0)\nd0 = AND(x0, n)\nc0 = BUF(q0)\n" + "".join(
    f"x{i} = XOR(q{i}, c{i-1})\nd{i} = AND(x{i}, n)\nc{i} = AND(c{i-1}, q{i})\n" for i in range(1, 12)) + "y = AND(c11, a)\n"


def test_links_and_kinds_from_bench():
    c = C.parse_bench(COUNTER)
    nm = c.names
    assert {(nm[q], nm[d]) for q, d in c.regs} == {(f"q{i}", f"d{i}") for i in range(12)}
    assert c.pi_kind[nm.index("rst")] == RG.PIN and c.pi_kind[nm.index("q3")] == RG.REG


def test_history_shows_a_counter_that_never_fills():
    c = C.parse_bench(COUNTER)
    p, tog = RG.history(c, np.random.default_rng(0))
    i = c.names.index
    assert p[i("q0")] > 0.15 and tog[i("q0")] > tog[i("q2")] > tog[i("q5")] > 0
    assert p[i("q11")] == 0 and p[i("y")] == 0  # 4096 cycles needed, 64 simulated
    one_shot = C.simulate(c, rng=np.random.default_rng(0)).mean(1)
    assert abs(one_shot[i("q11")] - 0.5) < 0.05  # which the ordinary features cannot see


def test_history_agrees_with_plain_simulation():
    """One cycle step of the packed simulator = circuit.simulate."""
    for seed in range(5):
        rng = np.random.default_rng(seed)
        c = RG.invent(C.random_circuit(rng, 20, 300), rng)
        c.regs = []
        p, _ = RG.history(c, rng, cycles=200)
        q = C.simulate(c, 12800, rng=rng).mean(1)
        gates = [i for i in range(c.n) if c.types[i] != C.PI]
        assert np.corrcoef(p[gates], q[gates])[0, 1] > 0.97


def test_links_survive_trojans_and_windows():
    text = COUNTER
    host = C.parse_bench(text)
    big = RD.Library({"d": S.add_benign(np.random.default_rng(1), RG.invent(
        C.random_circuit(np.random.default_rng(0), 60, 900), np.random.default_rng(0)), kind="counter")})
    for seed in range(30):
        rng = np.random.default_rng(seed)
        w = big.window(rng, 300)
        kinds = [w.pi_kind[i] for i in range(w.n) if w.types[i] == C.PI]
        assert len(kinds) == len(w.pi_kind)
        for c in (w, host):
            vals = C.simulate(c, rng=rng)
            made = [S.insert(rng, c, vals)[0]]
            r = C.random_trojan(rng, c, vals, 1e-3) if c is w else None
            made += [r[0]] if r else []
            for tc in made:
                assert len(tc.regs) >= len(c.regs)
                assert set(tc.pi_kind) == {i for i in range(tc.n) if tc.types[i] == C.PI}
                assert all(tc.types[q] == C.PI and d in set(tc.outputs) for q, d in tc.regs)
                x, d, q = RG.extras(tc, rng)
                assert np.isfinite(x).all() and x.shape == (tc.n, RG.NUM_EXTRA)


if __name__ == "__main__":
    for f in [v for k, v in list(globals().items()) if k.startswith("test_")]:
        f(); print("ok", f.__name__)
