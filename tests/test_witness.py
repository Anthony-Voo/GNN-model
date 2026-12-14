"""The witness/assurance boundary: a suspect gate must come with a stimulus that replays."""
import numpy as np

from ghostgate import circuit as C
from ghostgate import sat


def _c():
    # a,b,c inputs; g3=AND(a,b); g4=XOR(g3,c); g5=OR(g4,a)
    return C.Circuit(types=[C.PI, C.PI, C.PI, C.AND, C.XOR, C.OR],
                     fanins=[[], [], [], [0, 1], [3, 2], [4, 0]],
                     outputs=[5], names=list("abc") + ["g3", "g4", "g5"])


def _replays(c, node, value):
    w = sat.witness(c, node, value)
    assert w is not None
    inp = {u: np.array([v]) for u, v in w.items()}
    return bool(C.simulate(c, n_vectors=1, inputs=inp)[node, 0]) == value


def test_witness_replays_both_polarities():
    c = _c()
    for node in (3, 4, 5):
        assert _replays(c, node, True)
        assert _replays(c, node, False)


def test_witness_only_over_primary_inputs():
    c = _c()
    w = sat.witness(c, 4, True)
    assert set(w) <= {0, 1, 2}  # keys are PI indices only


def test_dead_trigger_has_no_witness():
    # g = AND(a, NOT a) can never be 1
    c = C.Circuit(types=[C.PI, C.NOT, C.AND], fanins=[[], [0], [0, 1]],
                  outputs=[2], names=["a", "na", "g"])
    assert sat.can_fire(c, 2, True) is False
    assert sat.witness(c, 2, True) is None


def test_can_fire_unchanged():
    c = _c()
    assert sat.can_fire(c, 4, True) is True
    assert type(sat.can_fire(c, 4, True)) is bool
    assert isinstance(sat.encode(c, 4, True), list)  # still a bare clause list
