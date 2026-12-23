"""Synthesize a trojaned circuit as ONE design, the way a real one reaches a netlist, and keep the labels.

Trojans here are inserted into finished netlists, so their gates keep the shape the inserter gave them. A
trojan written in RTL goes through synthesis together with its host, which merges and reshapes both. Detectors
trained only on inserted trojans lean on that seam: after joint re-synthesis they caught 28% of test trojans,
against 95% before it. `resynth` sends a circuit (clean or trojaned) through yosys + abc and transfers the labels
by function: a new gate is trojan logic if it computes something only trojan gates computed before.

Needs `yosys` on the PATH (OSS CAD Suite has it, for Windows too).
"""
import json
import os
import re
import shutil
import subprocess
import tempfile

import numpy as np

from . import circuit as C
from .registers import PIN, REG

SCRIPT = ("read_verilog d.v; hierarchy -top top; proc; flatten; opt; dffunmap; techmap; opt -fast; "
          "abc -g AND,NAND,OR,NOR,XOR,XNOR; opt_clean; write_json d.json")
_OP = {C.AND: "&", C.NAND: "&", C.OR: "|", C.NOR: "|", C.XOR: "^", C.XNOR: "^"}
_CELL = {"$_AND_": C.AND, "$_OR_": C.OR, "$_NAND_": C.NAND, "$_NOR_": C.NOR, "$_XOR_": C.XOR, "$_XNOR_": C.XNOR,
         "$_NOT_": C.NOT, "$_BUF_": C.BUF}


def available():
    return shutil.which("yosys") is not None


def _unread(c, outs):
    """Registers that influence no output of the circuit. In the full design something reads them (or, in a
    window, something outside it did); synthesis would delete them, ordinary counters first of all."""
    d, seen = dict(c.regs), set()
    q = list(outs)
    while q:
        u = q.pop()
        if u not in seen:
            seen.add(u)
            q += list(c.fanins[u]) + ([d[u]] if u in d else [])
    return [a for a in d if a not in seen]


def verilog(c):
    q, dn = {a for a, _ in c.regs}, {d for _, d in c.regs}
    ins = [i for i in range(c.n) if c.types[i] == C.PI and i not in q]
    outs = [o for o in c.outputs if o not in dn] or [c.outputs[0]]
    keep = _unread(c, outs)
    L = [f"module top({','.join(['clk'] + [f'n{i}' for i in ins] + [f'o{o}' for o in outs] + [f'k{r}' for r in keep])});",
         "input clk;"] + [f"output k{r}; assign k{r}=n{r};" for r in keep]
    L += [f"input n{i};" for i in ins] + [f"output o{o}; assign o{o}=n{o};" for o in outs]
    for i in range(c.n):
        t, f = c.types[i], c.fanins[i]
        if t != C.PI:
            e = f"n{f[0]}" if t in (C.BUF, C.NOT) else _OP[t].join(f"n{s}" for s in f)
            L.append(f"wire n{i}; assign n{i}={'~' if t in (C.NOT, C.NAND, C.NOR, C.XNOR) else ''}({e});")
    L += [f"reg n{a} = 0; always @(posedge clk) n{a}<=n{d};" for a, d in c.regs]  # start at 0, as after reset
    return "\n".join(L + ["endmodule"])


def _read(path, c):
    """yosys JSON -> (Circuit, {input node: node in the original circuit})"""
    m = json.load(open(path))["modules"]["top"]
    types, fanins, node, regs, outs, origin = [], [], {}, [], [], {}

    def add(t, fi=()):
        types.append(t)
        fanins.append(tuple(fi))
        return len(types) - 1

    def net(b):
        if b not in node:
            node[b] = add(C.PI)
        return node[b]

    for name, p in m["ports"].items():
        if name != "clk" and name[0] != "k":      # k*: only there to keep unread registers
            (outs.append(p["bits"][0]) if p["direction"] == "output" else origin.__setitem__(net(p["bits"][0]), int(name[1:])))
    names = {}
    for name, info in m["netnames"].items():
        if re.fullmatch(r"n\d+", name) and isinstance(info["bits"][0], int):
            names.setdefault(info["bits"][0], []).append(int(name[1:]))
    qs = {a for a, _ in c.regs}
    ff = []
    for cell in m["cells"].values():
        t, w = cell["type"], {p: v[0] for p, v in cell["connections"].items()}
        if t in _CELL:
            o = net(w["Y"])
            types[o], fanins[o] = _CELL[t], tuple(net(w[p]) for p in "AB" if p in w)
        else:
            ff.append((t, w))
    inv = lambda a: add(C.NOT, [a])
    mux = lambda s, a, b: add(C.OR, [add(C.AND, [s, a]), add(C.AND, [inv(s), b])])
    for t, w in ff:                               # enables and synchronous resets become ordinary logic
        k = re.fullmatch(r"\$_(S?)DFF(C?)(E?)_[PN]([PN]?)([01]?)([PN]?)_", t)
        if not k:
            raise ValueError(t)
        sync, ce, en, a, val, b = k.groups()
        q, d = net(w["Q"]), net(w["D"])
        hold = lambda x: x
        if en:
            pol = b if sync else a
            e = net(w["E"]) if pol == "P" else inv(net(w["E"]))
            hold = lambda x: mux(e, x, q)
        if sync:
            r = net(w["R"]) if a == "P" else inv(net(w["R"]))
            clear = (lambda x: add(C.OR, [x, r])) if val == "1" else (lambda x: add(C.AND, [x, inv(r)]))
            d = hold(clear(d)) if ce else clear(hold(d))
        else:
            d = hold(d)
        if types[d] == C.PI:
            d = add(C.BUF, [d])
        regs.append((q, d))
        origin[q] = next(n for n in names.get(w["Q"], []) if n in qs)
    out_nodes = [net(b) for b in outs]            # (an output may be a constant)
    for b in ("0", "1", "x"):                     # constants: x AND NOT x, on some input
        if b in node and types[node[b]] == C.PI:
            i = node[b]
            src = next(iter(origin))
            types[i], fanins[i] = (C.XNOR if b == "1" else C.XOR), (src, src)
    outputs = list(dict.fromkeys(out_nodes + [d for _, d in regs]))
    kind = {i: REG if any(i == q for q, _ in regs) else c.pi_kind.get(o, PIN) for i, o in origin.items()}
    return C.Circuit(types, fanins, outputs, regs=regs, pi_kind=kind), origin


def _signatures(c, inputs, n):
    v = C.simulate(c, n, inputs=inputs)
    v = v ^ v[:, :1]                              # a gate and its inverse count as the same function
    return [b.tobytes() for b in np.packbits(v, axis=1)], ~v.any(1)


def relabel(old, new, origin, rng, n=4096):
    pis = [i for i in range(old.n) if old.types[i] == C.PI]
    p = rng.choice([0.1, 0.5, 0.9], (len(pis), 8))  # skewed inputs too, so that rare logic shows itself
    base = {i: rng.random(n) < np.repeat(p[k], n // 8) for k, i in enumerate(pis)}
    so, flat_o = _signatures(old, base, n)
    sn, flat_n = _signatures(new, {i: base[o] for i, o in origin.items()}, n)
    host = {s for s, y, f in zip(so, old.labels, flat_o) if not y and not f}
    troj = {s for s, y, f in zip(so, old.labels, flat_o) if y and not f} - host
    lab = np.array([-1 if f else 1 if s in troj else 0 if s in host else -1 for s, f in zip(sn, flat_n)])
    for i, o in origin.items():
        lab[i] = old.labels[o]
    order, fo = new.topo_order(), new.fanouts()
    for u in reversed(order):                     # unknown function: trojan if it only feeds trojan gates ...
        if lab[u] == -1 and fo[u] and all(lab[g] == 1 for g in fo[u]):
            lab[u] = 1
    for u in order:                               # ... or is computed from one
        if lab[u] == -1:
            lab[u] = int(any(lab[s] == 1 for s in new.fanins[u]))
    new.labels = [int(x) for x in lab]
    return new


def resynth(c, rng, timeout=60):
    """-> the re-synthesized, relabelled circuit, or None (synthesis failed, or removed the whole trojan)."""
    if c.regs is None:
        raise ValueError("resynth needs register annotations (see ghostgate.registers)")
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "d.v"), "w") as f:
            f.write(verilog(c))
        r = subprocess.run(["yosys", "-q", "-p", SCRIPT], cwd=d, capture_output=True, text=True, timeout=timeout)
        if r.returncode:
            return None
        new, origin = _read(os.path.join(d, "d.json"), c)
    if any(c.labels):
        relabel(c, new, origin, rng)
        if not any(y and t != C.PI for y, t in zip(new.labels, new.types)):
            return None
    return new
