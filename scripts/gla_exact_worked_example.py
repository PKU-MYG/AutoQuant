"""Numbers of the worked K example (Section 7 of docs/specs/GLA_QK_EXACT_POSTNORM_REVISED_EN.md).

The targets come from one explicit full-precision GLA teacher with the same gain, epsilon,
recurrence and head mapping as the student.  Every quantity is computed in exact rationals
where possible and in 50-digit decimals otherwise, and the script asserts the claims made in
the specification.  Run: ``python scripts/gla_exact_worked_example.py``.
"""

from __future__ import annotations

from fractions import Fraction as Fr

import mpmath as mp

mp.mp.dps = 50

D_FEAT = 2
EPS = mp.mpf(1)
GAIN = (Fr(1), Fr(2))  # D = diag(1, 2)
WD = (Fr(1), Fr(4))  # W = D^2
ALPHA = {1: Fr(1, 3), 2: Fr(1, 2)}  # alpha_1 never matters (S_0 = 0)
V = {1: (Fr(1), Fr(0)), 2: (Fr(0), Fr(1))}
X = {1: (Fr(2), Fr(2)), 2: (Fr(1), Fr(-1))}
WQ = {"a": (Fr(3, 4), Fr(-1, 4)), "b": (Fr(3, 4), Fr(-5, 4))}  # student = teacher
WK_TEACHER = (Fr(1), Fr(1, 2))
WK_STUDENT = (Fr(-1), Fr(-1))
ROWS = [(1, "a"), (1, "b"), (2, "a"), (2, "b")]
STEPS = (Fr(-1, 2), Fr(1, 2))


def M(z):
    return mp.mpf(z.numerator) / z.denominator if isinstance(z, Fr) else mp.mpf(z)


def dot(a, b):
    return sum(p * q for p, q in zip(a, b))


def wdot(a, b):
    return sum(WD[e] * a[e] * b[e] for e in range(D_FEAT))


def q_of(t, h):
    return dot(WQ[h], X[t])


def states(wk):
    s, out = (Fr(0), Fr(0)), {}
    for t in (1, 2):
        k = dot(wk, X[t])
        s = (ALPHA[t] * s[0] + k * V[t][0], ALPHA[t] * s[1] + k * V[t][1])
        out[t] = s
    return out


def readouts(wk):
    s = states(wk)
    return {r: (q_of(*r) * s[r[0]][0], q_of(*r) * s[r[0]][1]) for r in ROWS}


def norm(o):
    o = [M(o[0]), M(o[1])]
    s = mp.sqrt(EPS + (o[0] ** 2 + o[1] ** 2) / D_FEAT)
    return (M(GAIN[0]) * o[0] / s, M(GAIN[1]) * o[1] / s)


O_TEACHER = readouts(WK_TEACHER)
YSTAR = {r: norm(O_TEACHER[r]) for r in ROWS}
CVEC = {r: (M(GAIN[0]) * YSTAR[r][0], M(GAIN[1]) * YSTAR[r][1]) for r in ROWS}


def loss(wk):
    o = readouts(wk)
    tot = mp.mpf(0)
    for r in ROWS:
        n = norm(o[r])
        tot += (n[0] - YSTAR[r][0]) ** 2 + (n[1] - YSTAR[r][1]) ** 2
    return tot


def directions():
    u, prev = {}, {1: (Fr(0), Fr(0)), 2: (Fr(0), Fr(0))}
    for t in (1, 2):
        for j in (1, 2):
            prev[j] = (
                ALPHA[t] * prev[j][0] + X[t][j - 1] * V[t][0],
                ALPHA[t] * prev[j][1] + X[t][j - 1] * V[t][1],
            )
            u[(t, j)] = prev[j]
    return u


U = directions()


def stats(wk):
    o = readouts(wk)
    out = {}
    for r in ROWS:
        t, h = r
        kap = q_of(t, h)
        orr, c = o[r], CVEC[r]
        out[r] = dict(
            kap=kap,
            o=orr,
            A=dot(orr, orr),
            B=wdot(orr, orr),
            P=c[0] * M(orr[0]) + c[1] * M(orr[1]),
            g=[kap * dot(U[(t, j)], orr) for j in (1, 2)],
            gW=[kap * wdot(U[(t, j)], orr) for j in (1, 2)],
            p=[kap * (c[0] * M(U[(t, j)][0]) + c[1] * M(U[(t, j)][1])) for j in (1, 2)],
            Gam=[kap**2 * dot(U[(t, j)], U[(t, j)]) for j in (1, 2)],
            GamW=[kap**2 * wdot(U[(t, j)], U[(t, j)]) for j in (1, 2)],
        )
    return out


def dl_r3(A, B, P, g, gW, p, Gam, GamW, a):
    """(R3): exact row-loss difference along one direction."""
    A, B, g, gW, Gam, GamW, a = (M(z) for z in (A, B, g, gW, Gam, GamW, a))
    sig = EPS + A / D_FEAT
    dA = 2 * a * g + a * a * Gam
    dB = 2 * a * gW + a * a * GamW
    dP = a * p
    x = dA / (D_FEAT * sig)
    sq = mp.sqrt(1 + x)
    return (dB - x * B) / (sig * (1 + x)) - 2 / mp.sqrt(sig) * (dP - x * P / (1 + sq)) / sq


def f7(z):
    return mp.nstr(M(z), 7, min_fixed=-10, max_fixed=10)


def main() -> None:
    print("teacher states", states(WK_TEACHER))
    for r in ROWS:
        print("row", r, "o*", O_TEACHER[r], "y*", [f7(z) for z in YSTAR[r]], "c", [f7(z) for z in CVEC[r]])
    for t in (1, 2):
        ki = [[dot(U[(t, i)], U[(t, j)]) for j in (1, 2)] for i in (1, 2)]
        kw = [[wdot(U[(t, i)], U[(t, j)]) for j in (1, 2)] for i in (1, 2)]
        print(f"token {t}: U1={U[(t, 1)]} U2={U[(t, 2)]} K^I={ki} K^W={kw}")

    # every teacher output is a realizable post-norm output: ||D^{-1} n(o)||^2 < d
    for r in ROWS:
        assert YSTAR[r][0] ** 2 + (YSTAR[r][1] / 2) ** 2 < D_FEAT

    st0 = stats(WK_STUDENT)
    f0 = loss(WK_STUDENT)
    print("\nanchor F =", f7(f0))
    for r in ROWS:
        s = st0[r]
        print(r, "kappa", s["kap"], "o", s["o"], "A", s["A"], "B", s["B"], "P", f7(s["P"]),
              "g", s["g"], "gW", s["gW"], "p", [f7(z) for z in s["p"]])

    print("\nedit 1, column 1")
    s1 = {}
    for a in STEPS:
        cached = sum(
            dl_r3(st0[r]["A"], st0[r]["B"], st0[r]["P"], st0[r]["g"][0], st0[r]["gW"][0],
                  st0[r]["p"][0], st0[r]["Gam"][0], st0[r]["GamW"][0], a)
            for r in ROWS
        )
        direct = loss((WK_STUDENT[0] + a, WK_STUDENT[1])) - f0
        assert abs(cached - direct) < mp.mpf(10) ** -45
        s1[a] = direct
        print(f"  a={a}: cached {f7(cached)} direct {f7(direct)}")
    a1 = min(STEPS, key=lambda a: (s1[a], a))
    assert a1 == Fr(1, 2) and s1[a1] < 0
    w1 = (WK_STUDENT[0] + a1, WK_STUDENT[1])
    f1 = loss(w1)
    st1 = stats(w1)
    print("  commit", a1, "F =", f7(f1), "states", states(w1))
    for r in ROWS:
        s = st0[r]
        trip = (s["A"] + 2 * a1 * s["g"][0] + a1 * a1 * s["Gam"][0],
                s["B"] + 2 * a1 * s["gW"][0] + a1 * a1 * s["GamW"][0])
        assert trip == (st1[r]["A"], st1[r]["B"])
        assert abs(s["P"] + M(a1) * s["p"][0] - st1[r]["P"]) < mp.mpf(10) ** -45
        print("  direct triple", r, st1[r]["A"], st1[r]["B"], f7(st1[r]["P"]))

    print("\n(R5) update of the column-2 products")
    for r in ROWS:
        t = r[0]
        kap = st0[r]["kap"]
        g2 = st0[r]["g"][1] + a1 * kap**2 * dot(U[(t, 2)], U[(t, 1)])
        gw2 = st0[r]["gW"][1] + a1 * kap**2 * wdot(U[(t, 2)], U[(t, 1)])
        assert (g2, gw2) == (st1[r]["g"][1], st1[r]["gW"][1])
        print(" ", r, "g2", st0[r]["g"][1], "->", g2, " gW2", st0[r]["gW"][1], "->", gw2)

    print("\nedit 2, column 2")
    scores = {}
    for label, stale in (("cached (R4) after (R5)", False), ("stale g2, gW2", True)):
        sc = {}
        for a in STEPS:
            tot, trip = mp.mpf(0), []
            for r in ROWS:
                s = st1[r]
                g = st0[r]["g"][1] if stale else s["g"][1]
                gw = st0[r]["gW"][1] if stale else s["gW"][1]
                tot += dl_r3(s["A"], s["B"], s["P"], g, gw, s["p"][1], s["Gam"][1], s["GamW"][1], a)
                trip.append((s["A"] + 2 * a * g + a * a * s["Gam"][1],
                             s["B"] + 2 * a * gw + a * a * s["GamW"][1],
                             f7(s["P"] + M(a) * s["p"][1])))
            sc[a] = tot
            if a == Fr(1, 2):
                print(f"  {label}: triples at +1/2 {trip}")
        sel = min(STEPS, key=lambda a: (sc[a], a))
        scores[label] = (sc, sel if sc[sel] < 0 else Fr(0))
        print(f"  {label}: {{-1/2: {f7(sc[STEPS[0]])}, +1/2: {f7(sc[STEPS[1]])}}} selects {scores[label][1]}")
    direct2 = {a: loss((w1[0], w1[1] + a)) - f1 for a in STEPS}
    print(f"  direct: {{-1/2: {f7(direct2[STEPS[0]])}, +1/2: {f7(direct2[STEPS[1]])}}}")
    exact_sc, exact_sel = scores["cached (R4) after (R5)"]
    stale_sc, stale_sel = scores["stale g2, gW2"]
    for a in STEPS:
        assert abs(exact_sc[a] - direct2[a]) < mp.mpf(10) ** -45
    assert exact_sel == Fr(1, 2) and stale_sel == Fr(-1, 2)
    for label, sc, sel in (("exact", exact_sc, exact_sel), ("stale", stale_sc, stale_sel)):
        for a in STEPS:
            parts = []
            for r in ROWS:
                s = st1[r]
                g = st0[r]["g"][1] if label == "stale" else s["g"][1]
                gw = st0[r]["gW"][1] if label == "stale" else s["gW"][1]
                parts.append(f7(dl_r3(s["A"], s["B"], s["P"], g, gw, s["p"][1], s["Gam"][1], s["GamW"][1], a)))
            print(f"  {label} per-row differences at a={a}: {parts}")
    # stale products on the rows of one token only
    stale_one = {}
    for tok in (1, 2):
        sc = {}
        for a in STEPS:
            tot = mp.mpf(0)
            for r in ROWS:
                s = st1[r]
                use = r[0] == tok
                g = st0[r]["g"][1] if use else s["g"][1]
                gw = st0[r]["gW"][1] if use else s["gW"][1]
                tot += dl_r3(s["A"], s["B"], s["P"], g, gw, s["p"][1], s["Gam"][1], s["GamW"][1], a)
            sc[a] = tot
        sel = min(STEPS, key=lambda a: (sc[a], a))
        stale_one[tok] = sel if sc[sel] < 0 else Fr(0)
        print(f"  stale on token {tok} only: {{-1/2: {f7(sc[STEPS[0]])}, +1/2: {f7(sc[STEPS[1]])}}}"
              f" selects {stale_one[tok]}")
    assert stale_one == {1: Fr(1, 2), 2: Fr(0)}
    print("  F after exact commit", f7(loss((w1[0], w1[1] + exact_sel))))
    print("  F after stale commit", f7(loss((w1[0], w1[1] + stale_sel))))
    for r in ROWS:
        s = st1[r]
        g, gw = st0[r]["g"][1], st0[r]["gW"][1]
        caught = g * g > s["A"] * s["Gam"][1] or gw * gw > s["B"] * s["GamW"][1]
        print("  Cauchy-Schwarz guard on stale row", r, "catches" if caught else "misses",
              f"(g^2={g * g}, A Gam={s['A'] * s['Gam'][1]}, gW^2={gw * gw}, B GamW={s['B'] * s['GamW'][1]})")
    print("\nall assertions passed")


if __name__ == "__main__":
    main()
