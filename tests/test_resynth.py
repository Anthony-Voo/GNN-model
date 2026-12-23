"""Joint synthesis keeps the function, the registers and usable labels."""
import numpy as np
import pytest

from ghostgate import circuit as C
from ghostgate import registers as RG
from ghostgate import resynth as R
from ghostgate import seqtrojan as S

pytestmark = pytest.mark.skipif(not R.available(), reason="yosys not installed")


def make(seed, trojan=True):
    rng = np.random.default_rng(seed)
    c = S.add_benign(rng, RG.invent(C.random_circuit(rng, 40, 400), rng))
    return S.insert(rng, c)[0] if trojan else c


def test_same_function(tmp_path):
    import os, subprocess
    exact = 0
    for seed in range(8):
        c = make(seed)
        (tmp_path / "d.v").write_text(R.verilog(c))
        subprocess.run(["yosys", "-q", "-p", R.SCRIPT], cwd=tmp_path, check=True)
        new, origin = R._read(os.path.join(tmp_path, "d.json"), c)
        rng = np.random.default_rng(0)
        base = {i: rng.random(1024) < 0.5 for i in range(c.n) if c.types[i] == C.PI}
        a, b = C.simulate(c, 1024, inputs=base), C.simulate(new, 1024, inputs={i: base[o] for i, o in origin.items()})
        assert {i for i in range(new.n) if new.types[i] == C.PI} == set(origin)
        assert len(new.regs) >= 0.8 * len(c.regs)  # ordinary counters must survive synthesis
        d_old = dict(c.regs)
        if {origin[q] for q, _ in new.regs} == set(d_old):  # (else two equal registers were merged)
            assert all((b[d] == a[d_old[origin[q]]]).all() for q, d in new.regs)
            exact += 1
    assert exact >= 5


def test_labels_follow_the_trojan():
    kept = 0
    for seed in range(20):
        c = make(seed)
        n = R.resynth(c, np.random.default_rng(seed))
        if n is None:
            continue
        kept += 1
        k_old, k_new = sum(c.labels), sum(n.labels)
        # (a trojan built from redundant gates can shrink a lot: seed 13 goes from 28 gates to 4)
        assert 0.1 * k_old <= k_new <= 2.5 * k_old + 5, (seed, k_old, k_new)
    assert kept >= 17


def test_clean_stays_clean():
    for seed in range(5):
        assert not any(R.resynth(make(seed, False), np.random.default_rng(0)).labels)


def test_trojan_registers_survive():
    """Without a start value, current yosys may turn a sticky flag into a constant and delete the trojan."""
    for seed in (0, 2, 3, 7, 10, 11, 17):
        c = make(seed)
        n = R.resynth(c, np.random.default_rng(seed))
        q = lambda x: sum(bool(x.labels[a]) for a, _ in x.regs)
        assert n is not None and q(n) == q(c), seed
