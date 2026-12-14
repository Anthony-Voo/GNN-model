"""Assurance front-end: turn a detector's per-node scores into localized, replayable findings.

The detectors (GNN/CNN/RNN) answer "is there a trojan, and which gate?" -- a score per node.
That is necessary but not a submittable assurance claim: a claim has to be *localized* and come
with a *reproducing stimulus* a harness can replay. This module is the stable boundary an agent
drops in on top of any detector checkpoint. For each suspect gate it attaches:

  * the gate identity (name, type, fan-in) and the detector score,
  * a SAT **witness**: a concrete primary-input vector that drives the gate to its active value
    (controllability -> the input to replay), for both polarities when reachable,
  * **liveness**: whether each value is reachable at all (a dead trigger is not a real trojan),
  * the **observable outputs**: primary outputs in the gate's transitive fan-out -- where a
    downstream equivalence check against the reference should look for the deviation.

`assess()` returns a plain dict (JSON-serializable) so an agent container can emit it directly and
the harness can replay every witness. The detector decides *whether/where*; this layer produces
the *evidence*. It deliberately does NOT decide certify/quarantine polarity beyond the detector's
own calibrated cutoff -- threat-model mapping and the final verdict belong to the agent above it.
"""
import argparse
import json

import numpy as np
import torch

from . import circuit as C
from . import sat
from .compare import load_detector


def node_scores(det, c, seed=0):
    """Per-node trojan score in [0,1]; 0.5 is the model's calibrated decision line."""
    vals = C.simulate(c, rng=np.random.default_rng(seed))
    src, dst = c.edges()
    with torch.no_grad():
        logit = det(torch.from_numpy(C.features(c, vals)),
                    torch.from_numpy(src), torch.from_numpy(dst)) - det.threshold
        return torch.sigmoid(logit).numpy()


def _observable_outputs(c, node):
    """Primary outputs reachable from `node` through fan-out (where its effect could show)."""
    outs = set(c.outputs)
    fo = c.fanouts()
    seen, stack, hit = {node}, [node], []
    while stack:
        u = stack.pop()
        if u in outs:
            hit.append(u)
        for g in fo[u]:
            if g not in seen:
                seen.add(g)
                stack.append(g)
    return hit


def finding(c, node, score, names, sat_limit=300000):
    """One localized, evidence-bearing finding for a suspect gate."""
    def vec(w):
        return None if w is None else {names[u]: int(v) for u, v in w.items()}

    w1, w0 = sat.witness(c, node, True, sat_limit), sat.witness(c, node, False, sat_limit)
    outs = _observable_outputs(c, node)
    return {
        "node": names[node],
        "node_index": int(node),
        "type": C.TYPE_NAMES[c.types[node]],
        "fanins": [names[s] for s in c.fanins[node]],
        "score": round(float(score), 4),
        "live_1": w1 is not None,            # some input drives it high
        "live_0": w0 is not None,            # some input drives it low
        "witness_1": vec(w1),                # reproducing stimulus: gate -> 1
        "witness_0": vec(w0),                # reproducing stimulus: gate -> 0
        "observable_outputs": [names[o] for o in outs],
    }


def assess(checkpoint, bench_text, cutoff=0.5, max_findings=3, seed=0, sat_limit=300000):
    """Run a detector over a netlist and return a structured, replayable assurance record.

    cutoff: score above which a gate is suspect (0.5 = the model's calibrated line).
    max_findings: cap on reported suspect gates (the competition allows up to 3 insertions).
    """
    det, _ = load_detector(checkpoint)
    c = C.parse_bench(bench_text)
    names = c.names or [f"n{i}" for i in range(c.n)]
    p = node_scores(det, c, seed)
    order = [i for i in np.argsort(-p) if p[i] > cutoff][:max_findings]
    findings = [finding(c, int(i), p[i], names, sat_limit) for i in order]
    return {
        "verdict": "quarantine" if findings else "certify",
        "n_nodes": int(c.n),
        "max_score": round(float(p.max()), 4),
        "cutoff": cutoff,
        "findings": findings,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Detector-backed assurance record (node + witness).")
    ap.add_argument("checkpoint")
    ap.add_argument("bench")
    ap.add_argument("--cutoff", type=float, default=0.5)
    ap.add_argument("--max-findings", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", action="store_true", help="emit the raw JSON record only")
    a = ap.parse_args(argv)
    rec = assess(a.checkpoint, open(a.bench).read(), a.cutoff, a.max_findings, a.seed)
    if a.json:
        print(json.dumps(rec, indent=2))
        return
    print(f"{a.bench}: {rec['n_nodes']} nodes, max score {rec['max_score']:.4f} -> {rec['verdict'].upper()}")
    for f in rec["findings"]:
        w = f["witness_1"] or f["witness_0"] or {}
        stim = " ".join(f"{k}={v}" for k, v in list(w.items())[:12])
        print(f"  [{f['score']:.4f}] {f['node']} = {f['type']}({', '.join(f['fanins'])})")
        print(f"      live: 1={f['live_1']} 0={f['live_0']}  outputs<-{f['observable_outputs']}")
        print(f"      stimulus: {stim}{' ...' if len(w) > 12 else ''}")


if __name__ == "__main__":
    main()
