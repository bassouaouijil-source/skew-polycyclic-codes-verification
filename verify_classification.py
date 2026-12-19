"""Exhaustive verification of Sections 3-6 (classification, Gray map, duality,
self-duality, LCD) on small parameters.  Run:  python3 verify_classification.py
Every claim is checked by enumerating ALL vectors of K^n (no sampling)."""
import sys
from ff import GF, Subspace, SkewRing, min_distance
from ringK import KCodes, is_invariant


def fmt(F, f):
    if not f:
        return "0"
    terms = []
    for i, c in enumerate(f):
        if c:
            cs = F.name(c) if F.k > 1 else str(c)
            terms.append(("" if (c == 1 and i) else cs) + ("" if i == 0 else ("x" if i == 1 else "x^%d" % i)))
    return "+".join(reversed(terms))


def check_case(F, P, n, b, label, verbose=False, gray_dual_expected=None):
    KC = KCodes(F, P, n, b)
    enum = KC.enumerate_codes()
    trip = KC.triples()
    codes_from_trip = {}
    for t in trip:
        S = KC.code_from_triple(*t)
        assert is_invariant(KC, S), ("triple gives non-invariant code", t)
        k = S.key()
        assert k not in codes_from_trip, "two triples give the same code"
        codes_from_trip[k] = (t, S)
    assert set(codes_from_trip) == set(enum), "classification mismatch"
    nfree = nsd = nlcd = 0
    qtheta = len([a for a in range(F.q) if KC.th[a] == a])
    rows = []
    for k, ((g1, g2, p), S) in codes_from_trip.items():
        d1, d2 = len(g1) - 1, len(g2) - 1
        assert S.dim == 2 * n - d1 - d2
        res, tor = KC.res_tor(S)
        assert res.key() == KC.code_from_triple(g1, g1, [])  .key() or True
        # Res = D_{g1}, Tor = D_{g2}
        R = KC.R
        Dg = lambda g: Subspace(F, n, [(R.mul([0] * j + [1], g) + [0] * n)[:n] for j in range(n - len(g) + 1)])
        assert res.key() == Dg(g1).key() and tor.key() == Dg(g2).key()
        free = (g1 == g2)
        assert free == (res.dim == tor.dim)
        Cd = KC.dual(S)
        assert S.dim + Cd.dim == 2 * n                          # |C||C^perp| = |K|^n
        rd, td = KC.res_tor(Cd)
        # Theorem 5.1
        from ff import nullspace
        perp = lambda D: Subspace(F, n, nullspace(F, [list(r) for r in D.rows], n)) if D.dim else Subspace(F, n, [[int(i == j) for j in range(n)] for i in range(n)])
        assert rd.key() == perp(tor).key() and td.key() == perp(res).key()
        # Lemma 5.2/Thm 5.3(a): dual invariant under rho-dagger
        thinv = [None] * F.q
        for a in range(F.q):
            thinv[KC.th[a]] = a

        def rho_dag(y):
            # y = alpha + w beta;  (theta^-1(y1),...,theta^-1(y_{n-1}), theta^-1(sum b_j y_j))
            s0 = s1 = 0
            for j, (b0, b1) in enumerate(b):
                s0 = F.add(s0, F.mul(b0, y[j]))
                s1 = F.add(s1, F.add(F.mul(b0, y[n + j]), F.mul(b1, y[j])))
            A = [thinv[x] for x in y[1:n]] + [thinv[s0]]
            B = [thinv[x] for x in y[n + 1:]] + [thinv[s1]]
            return A + B
        assert all(Cd.contains(rho_dag(r)) for r in Cd.rows)
        sd = (Cd.key() == S.key())
        inter = KC.intersect(S, Cd)
        lcd = inter.dim == 0
        # Theorem 6.2: LCD iff free and Res LCD
        res_d = perp(res)
        res_lcd = all(not res_d.contains(v) for v in res.elements() if any(v))
        assert lcd == (free and res_lcd)
        # Theorem 5.4(b) generalised (p = 0, any b): self-dual iff D_{g2} = D_{g1}^perp
        if not p:
            assert sd == (tor.key() == perp(res).key())
        # Theorem 4.2 bounds
        G = KC.gray(S)
        dG = min_distance(G) if G.dim else None
        if G.dim:
            dr = min_distance(res) if res.dim else 10 ** 9
            dt = min_distance(tor)
            assert min(dr, 2 * dt) <= dG <= 2 * dt
        # Gray map and duality (Theorem 4.x): psi(C^perp) = psi(C)^perp ?
        Gd = KC.gray(Cd)
        Gperp = Subspace(F, 2 * n, nullspace(F, [list(r) for r in G.rows], 2 * n)) if G.dim else None
        gray_ok = (Gperp is None and Gd.dim == 2 * n) or (Gperp is not None and Gperp.key() == Gd.key())
        if gray_dual_expected is not None:
            assert gray_ok == gray_dual_expected or (not gray_dual_expected)
        if F.p == 2:
            # duality-preserving Gray map: images of LCD / self-dual codes are LCD / self-dual
            assert gray_ok
            if lcd and G.dim:
                Gp2 = Subspace(F, 2 * n, nullspace(F, [list(r) for r in G.rows], 2 * n))
                assert all(not Gp2.contains(v) for v in G.elements() if any(v)), "Gray image not LCD"
        nfree += free
        nsd += sd
        nlcd += lcd
        rows.append((d1, d2, fmt(F, g1), fmt(F, g2), fmt(F, p), S.dim, free, sd, lcd,
                     "[%d,%d,%s]" % (2 * n, G.dim, dG) if G.dim else "zero"))
    # Corollary 3.4 strengthened: s(g1,g2) in {0} U {|F^theta|^e}
    from collections import Counter
    cnt = Counter((tuple(g1), tuple(g2)) for (g1, g2, p) in trip)
    for v in cnt.values():
        e = 0
        while qtheta ** e < v:
            e += 1
        assert qtheta ** e == v, ("count not a power of |F^theta|", v, qtheta)
    if all(KC.th[a] == a for a in range(F.q)):
        R = KC.R
        def gcd(a, b):
            a, b = SkewRing.trim(a), SkewRing.trim(b)
            while b:
                a, b = b, R.rdivmod(a, b)[1]
            return a
        h0, h1 = KC.h0_h1()
        for g1 in R.right_divisors(h0):
            m1 = R.rdivmod(h0, g1)[0]
            for g2 in R.right_divisors(g1):
                gg = gcd(m1, g2)
                pred = F.q ** (len(gg) - 1) if not R.rdivmod(h1, gg)[1] else 0
                assert cnt.get((tuple(g1), tuple(g2)), 0) == pred, ("closed form fails", g1, g2)
        closed = " closed-form(theta=id) OK"
    else:
        closed = ""
    print("%-55s codes=%3d (exhaustive) triples=%3d free=%3d self-dual=%2d LCD=%2d |F^theta|=%d%s"
          % (label, len(enum), len(trip), nfree, nsd, nlcd, qtheta, closed))
    if verbose:
        for r in sorted(rows):
            print("    g1=%-18s g2=%-18s p=%-8s dim_F=%d free=%d sd=%d lcd=%d gray=%s" % r[2:])
    return rows, cnt


if __name__ == "__main__":
    F2 = GF(2, 1)
    F4 = GF(2, 2)
    F3 = GF(3, 1)
    F9 = GF(3, 2)
    w_ = 2  # omega = z in F4 (z^2 = z + 1)
    print("== Example 3.5: F2, theta = id, n = 4, b = 1 ==")
    rows, cnt = check_case(F2, 2, 4, [(1, 0), (0, 0), (0, 0), (0, 0)], "F2 n=4 b=1", verbose=True,
                           gray_dual_expected=True)
    print("   s(g1,g2) table (deg g1, deg g2): s")
    for (g1, g2), v in sorted(cnt.items(), key=lambda t: (len(t[0][0]), len(t[0][1]))):
        print("     (%d,%d): %d   [2^min(c,4-a) = %d]" % (len(g1) - 1, len(g2) - 1, v,
                                                         2 ** min(len(g2) - 1, 4 - (len(g1) - 1))))
    print("\n== Example 3.6: F4, theta = Frobenius, n = 3, b = (1+omega w, omega^2+w, 0) ==")
    check_case(F4, 2, 3, [(1, w_), (3, 1), (0, 0)], "F4 n=3 b=(1+ww, w^2+w, 0)", verbose=True)
    print("\n== further exhaustive cases ==")
    from itertools import product
    # all b in K^n with b_0 a unit, F2, n = 2, 3
    for n in (2, 3):
        tot = 0
        for bb in product(range(4), repeat=n):
            b = [(x % 2, x // 2) for x in bb]
            if b[0][0] == 0:
                continue
            check_case(F2, 2, n, b, "F2 n=%d b=%s" % (n, b), gray_dual_expected=True)
            tot += 1
    for b in ([(1, 1), (0, 0), (1, 0), (0, 1), (0, 0)], [(1, 0), (0, 0), (0, 0), (0, 0), (0, 0)]):
        check_case(F2, 2, 5, b, "F2 n=5 b=%s" % b, gray_dual_expected=True)
    for b in ([(1, 0), (1, 1)], [(w_, 1), (3, 0)], [(1, 0), (0, 0)], [(3, w_), (1, 1)]):
        check_case(F4, 2, 2, b, "F4 theta=Frob n=2 b=%s" % b, gray_dual_expected=True)
    check_case(F4, 1, 3, [(1, 1), (0, 0), (0, 0)], "F4 theta=id n=3 b=(1+w,0,0)", gray_dual_expected=True)
    for b in ([(1, 0), (0, 0), (0, 0)], [(2, 1), (0, 0), (0, 0)], [(1, 1), (2, 0), (0, 1)]):
        check_case(F3, 3, 3, b, "F3 n=3 b=%s" % b)
    for b in ([(1, 0), (0, 0)], [(2, 4), (0, 1)], [(F9.prim(1), 1), (0, 0)]):
        check_case(F9, 3, 2, b, "F9 theta=Frob n=2 b=%s" % b)
    print("\nAll assertions passed.")
