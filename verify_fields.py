"""Verification of Sections 7-8 (skew BCH/GRS, Hermitian dual containment, quantum
MDS parameters) and of the duality-preserving Gray maps of Section 4.
Run:  python3 verify_fields.py"""
from itertools import combinations, product
from math import gcd
from ff import GF, Subspace, nullspace, rank, SkewRing
from ringK import KCodes


def skew_pow_exps(P, n):
    """[i] = 1 + P + ... + P^{i-1}"""
    out, s = [], 0
    for i in range(n):
        out.append(s)
        s = s * P + 1
    return out


def skew_order(L, zeta, P, bound=10 ** 6):
    s = 0
    for d in range(1, bound):
        s = s * P + 1  # s = [d]
        if L.pw(zeta, s) == 1:
            return d
    return None


def trace_rows(L, F_size, deg, vals):
    """F-linear constraints equivalent to sum_i c_i vals_i = 0 (vals in L, c in F):
    Tr_{L/F}(lam * sum c_i vals_i) = 0 for lam running over L^* (spans the dual)"""
    rows = []
    for lam in range(1, L.q):
        row = []
        for a in vals:
            x = L.mul(lam, a)
            t = 0
            y = x
            for _ in range(deg):
                t = L.add(t, y)
                y = L.pw(y, F_size)
            row.append(t)
        rows.append(row)
    return rows


def code_params_from_checks(L, rows, n):
    """rows: F-valued (elements of subfield, stored as L-ints) parity checks.
    Returns (k, d) with d computed as the least number of dependent columns."""
    rows = [list(x) for x in Subspace(L, n, rows).rows]
    r = len(rows)
    k = n - r
    if k == 0:
        return 0, None
    cols = [[row[i] for row in rows] for i in range(n)]
    for w in range(1, n + 1):
        for S in combinations(range(n), w):
            sub = [[rows[a][i] for i in S] for a in range(len(rows))]
            if rank(L, sub, w) < w:
                return k, w
    return k, None


def example_7_8():
    print("== Example 7.8: zeros in an extension field ==")
    for (p, kL, kF, rs) in [(3, 4, 2, (1, 2, 3)), (2, 8, 2, (1, 2))]:
        L = GF(p, kL)
        Fsize = p ** kF
        deg = kL // kF
        P = Fsize if False else p  # theta(a)=a^p on F (= a^3 on F9, a^2 on F4)
        results = {}
        for t in range(1, L.q - 1):
            if gcd(t, L.q - 1) != 1:
                continue
            zeta = L.prim(t)
            n = skew_order(L, zeta, P)
            ex = skew_pow_exps(P, n)
            params = []
            for r in rs:
                vals_rows = []
                for j in range(1, r + 1):
                    vals = [L.pw(zeta, j * e) for e in ex]
                    vals_rows += trace_rows(L, Fsize, deg, vals)
                # check theta-cyclicity: kernel invariant under shift
                ker = nullspace(L, vals_rows, n)
                K = Subspace(L, n, ker)
                th = lambda a: L.pw(a, P)
                for v in ker:
                    sv = [th(v[-1])] + [th(x) for x in v[:-1]]
                    assert K.contains(sv)
                params.append((n,) + code_params_from_checks(L, vals_rows, n))
            mp_p = tuple(L.minpoly(zeta, p))
            results.setdefault(tuple(params), []).append((t, mp_p))
        print(" F_%d inside F_%d, theta = Frobenius x->x^%d:" % (Fsize, L.q, P))
        for params, lst in results.items():
            polys = sorted(set(m for _, m in lst))
            print("   %3d primitive zeta give %s ; e.g. zeta = z^%d ; min. polys over F_%d: %s"
                  % (len(lst), ["[%d,%d,%s]" % x for x in params], lst[0][0], p,
                     [list(reversed(m)) for m in polys][:8]))
        z = L.prim(1)
        tz = [k for k, v in results.items() if any(t == 1 for t, _ in v)][0]
        print("   zeta = z (root of the Conway polynomial):", ["[%d,%d,%s]" % x for x in tz],
              "; min poly over F_%d (high->low):" % Fsize,
              [L.name(c) for c in reversed(L.minpoly(z, Fsize))])


def hermitian_checks():
    print("\n== Skew GRS codes over F_{Q^2}, theta = x^Q: skew order, MDS, theta-cyclicity, Hermitian threshold ==")
    for (p, e) in [(2, 1), (3, 1), (2, 2), (5, 1), (7, 1), (2, 3), (3, 2), (11, 1), (13, 1)]:
        Q = p ** e
        F = GF(p, 2 * e)
        FQ = set(F.subfield(Q))
        bad = 0
        checked = 0
        summary = {}
        for zeta in range(1, F.q):
            if zeta in FQ:
                continue
            N = F.pw(zeta, Q + 1)
            d = F.order(N)
            n = skew_order(F, zeta, Q)
            assert n == 2 * d, (Q, zeta, n, d)
            ex = skew_pow_exps(Q, n)
            loc = [F.pw(zeta, x) for x in ex]
            assert len(set(loc)) == n
            # locators = mu_d  U  zeta mu_d
            mu = {F.pw(N, m) for m in range(d)}
            assert set(loc) == mu | {F.mul(zeta, x) for x in mu}
            maxr = 0
            for r in range(1, n):
                H = [[F.pw(y, j) for y in loc] for j in range(1, r + 1)]
                assert rank(F, H, n) == r
                HQ = [[F.pw(a, Q) for a in row] for row in H]
                ok = all(sum_zero(F, H[a], HQ[b]) for a in range(r) for b in range(r))
                if ok:
                    if r != maxr + 1:
                        bad += 1
                    maxr = r
            checked += 1
            expected = d // 2 if d >= 2 else None
            if d >= 2 and maxr != expected:
                bad += 1
                print("   MISMATCH Q=%d zeta=%s d=%d maxr=%d expected=%d" % (Q, F.name(zeta), d, maxr, expected))
            summary.setdefault(d, set()).add(maxr)
        print("  Q=%2d: %3d elements zeta outside F_Q; by d=ord(N(zeta)): max r with C^perpH in C = %s   [floor(d/2) predicted]  %s"
              % (Q, checked, {d: sorted(v) for d, v in sorted(summary.items())}, "OK" if bad == 0 else "FAIL"))


def sum_zero(F, a, b):
    s = 0
    for x, y in zip(a, b):
        s = F.add(s, F.mul(x, y))
    return s == 0


def hermitian_q16():
    """Q = 16 (F_256, theta(a) = a^16): zeta = root of the Conway polynomial of F_256.
    Checks skew order 2*ord N(zeta), theta-cyclicity of C(zeta;r), and that
    C(zeta;r)^perpH is contained in C(zeta;r) exactly for r <= floor(d/2)."""
    print("\n== Q = 16: zeta = root of the Conway polynomial of F_256, theta(a) = a^16 ==")
    Q = 16
    F = GF(2, 8)
    zeta = F.prim(1)
    d = F.order(F.pw(zeta, Q + 1))
    n = skew_order(F, zeta, Q)
    assert n == 2 * d
    ex = skew_pow_exps(Q, n)
    loc = [F.pw(zeta, x) for x in ex]
    assert len(set(loc)) == n
    th = lambda a: F.pw(a, Q)
    ok_r = []
    for r in range(1, n):
        H = [[F.pw(y, j) for y in loc] for j in range(1, r + 1)]
        assert rank(F, H, n) == r
        ker = nullspace(F, H, n)
        K = Subspace(F, n, ker)
        for v in ker:
            assert K.contains([th(v[-1])] + [th(x) for x in v[:-1]])
        HQ = [[F.pw(a, Q) for a in row] for row in H]
        if all(sum_zero(F, H[a], HQ[b]) for a in range(r) for b in range(r)):
            ok_r.append(r)
    assert ok_r == list(range(1, d // 2 + 1)), ok_r
    rmax = d // 2
    print("  d = ord N(zeta) = %d, skew order n = %d; C^perpH in C exactly for r <= %d = floor(d/2): OK"
          % (d, n, rmax))
    print("  => quantum MDS codes [[%d, %d-2r, r+1]]_16 for 1 <= r <= %d, e.g. [[%d,%d,%d]]_16"
          % (n, n, rmax, n, n - 2 * rmax, rmax + 1))


def theta_cyclic_and_mds():
    print("\n== theta-cyclicity and MDS (all r-subsets of columns) for primitive zeta ==")
    for (p, kk, P) in [(3, 2, 3), (2, 4, 2), (5, 2, 5), (7, 2, 7), (2, 4, 4)]:
        F = GF(p, kk)
        zeta = F.prim(1)
        n = skew_order(F, zeta, P)
        ex = skew_pow_exps(P, n)
        loc = [F.pw(zeta, x) for x in ex]
        th = lambda a: F.pw(a, P)
        for r in range(1, n):
            H = [[F.pw(y, j) for y in loc] for j in range(1, r + 1)]
            ker = nullspace(F, H, n)
            K = Subspace(F, n, ker)
            assert K.dim == n - r
            for v in ker:
                assert K.contains([th(v[-1])] + [th(x) for x in v[:-1]])
            for S in combinations(range(n), r):
                assert rank(F, [[row[i] for i in S] for row in H], r) == r
        print("  F_%d, theta=x^%d, zeta = z (Conway root): skew order n=%d, all codes [n,n-r,r+1] theta-cyclic MDS, r=1..%d OK"
              % (F.q, P, n, n - 1))


def orbit_reduction():
    print("\n== phi-orbits: orbit of y0 under y -> zeta*theta(y) equals y0 * (zeta'^[i]), zeta' = zeta*theta(y0)/y0 ==")
    for (p, kk, P) in [(3, 2, 3), (5, 2, 5), (2, 4, 4), (2, 4, 2), (3, 4, 3)]:
        F = GF(p, kk)
        cnt = 0
        for zeta in range(1, F.q):
            for y0 in range(1, F.q):
                zp = F.mul(F.mul(zeta, F.pw(y0, P)), F.inv(y0))
                n = skew_order(F, zp, P)
                ex = skew_pow_exps(P, n)
                y = y0
                for i in range(n):
                    assert y == F.mul(y0, F.pw(zp, ex[i]))
                    y = F.mul(zeta, F.pw(y, P))
                assert y == y0  # orbit closes after n steps
                cnt += 1
        print("  F_%d, theta=x^%d: verified for all %d pairs (zeta, y0)" % (F.q, P, cnt))


def gray_duality():
    print("\n== Gray maps phi(a+bw) = a*u + b*v (u,v basis of F^2) preserving Euclidean duality ==")
    for (p, e) in [(2, 1), (3, 1), (2, 2), (5, 1), (7, 1), (3, 2)]:
        F = GF(p, e)
        q = F.q
        minus1_square = any(F.mul(x, x) == F.neg(1) for x in range(q))
        allcodes = {}
        for n in (1, 2):
            KC = KCodes(F, 1, n, [(1, 0)] + [(0, 0)] * (n - 1))
            if q ** (2 * n) > 700 and n == 2:
                continue
            codes = list(KC.enumerate_codes(invariant=False).values())
            allcodes[n] = (KC, codes, [KC.dual(C) for C in codes])
        good = 0
        pred_good = 0
        total = 0
        for u in product(range(q), repeat=2):
            for v in product(range(q), repeat=2):
                if F.sub(F.mul(u[0], v[1]), F.mul(u[1], v[0])) == 0:
                    continue
                total += 1
                vv = F.add(F.mul(v[0], v[0]), F.mul(v[1], v[1]))
                pred = (vv == 0)
                ok = True
                for n, (KC, codes, duals) in allcodes.items():
                    def img(vec):
                        a, b = vec[:n], vec[n:]
                        return [F.add(F.mul(x, u[0]), F.mul(y, v[0])) for x, y in zip(a, b)] + \
                               [F.add(F.mul(x, u[1]), F.mul(y, v[1])) for x, y in zip(a, b)]
                    for C, D in zip(codes, duals):
                        G = Subspace(F, 2 * n, [img(r) for r in C.rows])
                        Gd = Subspace(F, 2 * n, [img(r) for r in D.rows])
                        Gp = Subspace(F, 2 * n, nullspace(F, [list(r) for r in G.rows], 2 * n)) if G.dim else \
                            Subspace(F, 2 * n, [[int(i == j) for j in range(2 * n)] for i in range(2 * n)])
                        if Gp.key() != Gd.key():
                            ok = False
                            break
                    if not ok:
                        break
                good += ok
                pred_good += pred
                assert ok == pred, (q, u, v)
        print("  q=%d: -1 square: %s; duality-preserving maps: %d of %d (prediction v.v=0: %d); lengths n checked: %s; paper's map (b|a+b) %s"
              % (q, minus1_square, good, total, pred_good, sorted(allcodes),
                 "preserves duality" if (p == 2) else "does NOT preserve duality"))


if __name__ == "__main__":
    theta_cyclic_and_mds()
    hermitian_checks()
    hermitian_q16()
    orbit_reduction()
    gray_duality()
    example_7_8()
    print("\nAll assertions passed.")
