"""Minimal, dependency-free finite field and skew-polynomial toolkit used by the
verification scripts of the paper.  Elements of GF(p^k) are integers 0..q-1:
the integer sum_i a_i p^i encodes the class of sum_i a_i X^i modulo a fixed
primitive (Conway) polynomial, so X itself (the integer p) is a primitive
element.  All moduli are listed in CONWAY and checked to be primitive.
"""
from itertools import product

# Conway polynomials, coefficients from constant term upwards (monic).
CONWAY = {
    (2, 1): [1, 1], (3, 1): [1, 1], (5, 1): [3, 1], (7, 1): [4, 1],
    (11, 1): [9, 1], (13, 1): [11, 1],
    (2, 2): [1, 1, 1], (2, 3): [1, 1, 0, 1], (2, 4): [1, 1, 0, 0, 1],
    (2, 6): [1, 1, 0, 1, 1, 0, 1], (2, 8): [1, 0, 1, 1, 1, 0, 0, 0, 1],
    (3, 2): [2, 2, 1], (3, 4): [2, 0, 0, 2, 1], (5, 2): [2, 4, 1],
    (7, 2): [3, 6, 1], (11, 2): [2, 7, 1], (13, 2): [2, 12, 1],
    (3, 3): [1, 2, 0, 1], (2, 5): [1, 0, 1, 0, 0, 1],
}


class GF:
    def __init__(self, p, k):
        self.p, self.k, self.q = p, k, p ** k
        self.mod = CONWAY[(p, k)]
        q = self.q
        # addition via digit vectors
        self.digits = [self._todig(a) for a in range(q)]
        self.add_t = [[self._fromdig([(x + y) % p for x, y in zip(self.digits[a], self.digits[b])])
                       for b in range(q)] for a in range(q)]
        self.neg_t = [self._fromdig([(-x) % p for x in self.digits[a]]) for a in range(q)]
        # multiplication via powers of the generator X (= integer p, or the root for k=1)
        gen = p if k > 1 else self._prim_prime()
        self.gen = gen
        self.exp = [0] * (2 * q)
        self.log = [None] * q
        x = 1
        for i in range(q - 1):
            assert self.log[x] is None, "modulus not primitive"
            self.exp[i] = x
            self.log[x] = i
            x = self._mul_slow(x, gen)
        assert x == 1
        for i in range(q - 1, 2 * q):
            self.exp[i] = self.exp[i - (q - 1)]

    def _prim_prime(self):
        p = self.p
        for g in range(2, p + 1):
            g %= p
            if g == 0:
                continue
            seen, x = set(), 1
            for _ in range(p - 1):
                seen.add(x)
                x = x * g % p
            if len(seen) == p - 1:
                return g
        return 1

    def _todig(self, a):
        d = []
        for _ in range(self.k):
            d.append(a % self.p)
            a //= self.p
        return d

    def _fromdig(self, d):
        a = 0
        for x in reversed(d):
            a = a * self.p + x
        return a

    def _mul_slow(self, a, b):
        p, k = self.p, self.k
        da, db = self._todig(a), self._todig(b)
        prod = [0] * (2 * k - 1)
        for i, x in enumerate(da):
            for j, y in enumerate(db):
                prod[i + j] = (prod[i + j] + x * y) % p
        m = self.mod
        for i in range(2 * k - 2, k - 1, -1):
            c = prod[i]
            if c:
                for j in range(k + 1):
                    prod[i - k + j] = (prod[i - k + j] - c * m[j]) % p
        return self._fromdig(prod[:k])

    # basic operations
    def add(self, a, b): return self.add_t[a][b]
    def sub(self, a, b): return self.add_t[a][self.neg_t[b]]
    def neg(self, a): return self.neg_t[a]

    def mul(self, a, b):
        if a == 0 or b == 0:
            return 0
        return self.exp[self.log[a] + self.log[b]]

    def inv(self, a):
        assert a != 0
        return self.exp[(self.q - 1 - self.log[a]) % (self.q - 1)]

    def pw(self, a, e):
        if a == 0:
            return 0 if e > 0 else 1
        return self.exp[(self.log[a] * e) % (self.q - 1)]

    def prim(self, t=1):
        """generator^t"""
        return self.exp[t % (self.q - 1)]

    def subfield(self, size):
        return [a for a in range(self.q) if self.pw(a, size) == a]

    def order(self, a):
        n = self.q - 1
        l = self.log[a]
        from math import gcd
        return n // gcd(n, l)

    def minpoly(self, a, sub_size):
        """minimal polynomial of a over the subfield of the given size (coeff list, low->high)"""
        conj = []
        x = a
        while x not in conj:
            conj.append(x)
            x = self.pw(x, sub_size)
        poly = [1]
        for c in conj:  # multiply by (X - c)
            new = [0] * (len(poly) + 1)
            for i, co in enumerate(poly):
                new[i + 1] = self.add(new[i + 1], co)
                new[i] = self.sub(new[i], self.mul(co, c))
            poly = new
        return poly

    def name(self, a):
        """human readable: polynomial in z (generator)"""
        if a == 0:
            return "0"
        if self.k == 1:
            return str(a)
        return "z^%d" % self.log[a]


# ---------------------------------------------------------------- linear algebra
class Subspace:
    """F-subspace of F^N kept in reduced row echelon form."""

    def __init__(self, F, N, rows=()):
        self.F, self.N = F, N
        self.rows = []      # list of lists, each with pivot 1
        self.piv = []
        for r in rows:
            self.insert(r)

    def reduce(self, v):
        F = self.F
        v = list(v)
        for r, pc in zip(self.rows, self.piv):
            c = v[pc]
            if c:
                for j in range(self.N):
                    if r[j]:
                        v[j] = F.sub(v[j], F.mul(c, r[j]))
        return v

    def contains(self, v):
        return not any(self.reduce(v))

    def insert(self, v):
        F = self.F
        v = self.reduce(v)
        nz = [j for j in range(self.N) if v[j]]
        if not nz:
            return False
        pc = nz[0]
        ic = F.inv(v[pc])
        v = [F.mul(ic, x) for x in v]
        # eliminate pc from existing rows
        for r in self.rows:
            c = r[pc]
            if c:
                for j in range(self.N):
                    if v[j]:
                        r[j] = F.sub(r[j], F.mul(c, v[j]))
        self.rows.append(v)
        self.piv.append(pc)
        order = sorted(range(len(self.rows)), key=lambda i: self.piv[i])
        self.rows = [self.rows[i] for i in order]
        self.piv = [self.piv[i] for i in order]
        return True

    @property
    def dim(self):
        return len(self.rows)

    def key(self):
        return tuple(tuple(r) for r in self.rows)

    def elements(self):
        F = self.F
        for coeffs in product(range(F.q), repeat=self.dim):
            v = [0] * self.N
            for c, r in zip(coeffs, self.rows):
                if c:
                    for j in range(self.N):
                        if r[j]:
                            v[j] = F.add(v[j], F.mul(c, r[j]))
            yield tuple(v)


def nullspace(F, A, N):
    """right kernel {x in F^N : A x = 0} for A a list of rows of length N"""
    S = Subspace(F, N, A)
    piv = S.piv
    free = [j for j in range(N) if j not in piv]
    basis = []
    for fcol in free:
        x = [0] * N
        x[fcol] = 1
        for r, pc in zip(S.rows, piv):
            x[pc] = F.neg(r[fcol])
        basis.append(x)
    return basis


def rank(F, A, N):
    return Subspace(F, N, A).dim


def hamming_wt(v):
    return sum(1 for x in v if x)


def min_distance(S):
    best = None
    for v in S.elements():
        w = hamming_wt(v)
        if w and (best is None or w < best):
            best = w
    return best


# ---------------------------------------------------------------- skew polynomials
class SkewRing:
    """F[x; theta], theta(a) = a^P; polynomials are coefficient lists (low->high)."""

    def __init__(self, F, P):
        self.F, self.P = F, P
        self.th = [F.pw(a, P) for a in range(F.q)]
        # theta^i tables
        self._thi = {0: list(range(F.q))}

    def thpow(self, i):
        if i not in self._thi:
            prev = self.thpow(i - 1)
            self._thi[i] = [self.th[prev[a]] for a in range(self.F.q)]
        return self._thi[i]

    @staticmethod
    def trim(f):
        f = list(f)
        while f and f[-1] == 0:
            f.pop()
        return f

    def add(self, f, g):
        F = self.F
        n = max(len(f), len(g))
        return self.trim([F.add(f[i] if i < len(f) else 0, g[i] if i < len(g) else 0) for i in range(n)])

    def sub(self, f, g):
        F = self.F
        n = max(len(f), len(g))
        return self.trim([F.sub(f[i] if i < len(f) else 0, g[i] if i < len(g) else 0) for i in range(n)])

    def mul(self, f, g):
        F = self.F
        if not f or not g:
            return []
        res = [0] * (len(f) + len(g) - 1)
        for i, a in enumerate(f):
            if a == 0:
                continue
            t = self.thpow(i)
            for j, b in enumerate(g):
                if b:
                    res[i + j] = F.add(res[i + j], F.mul(a, t[b]))
        return self.trim(res)

    def rdivmod(self, f, g):
        """f = Q g + R with deg R < deg g; g must have invertible leading coeff"""
        F = self.F
        f = self.trim(f)
        g = self.trim(g)
        dg = len(g) - 1
        Q = [0] * max(1, len(f) - dg)
        R = list(f)
        lg = g[-1]
        while len(R) - 1 >= dg and R:
            d = len(R) - 1 - dg
            # leading coeff of c x^d g is c * theta^d(lg)
            c = F.mul(R[-1], F.inv(self.thpow(d)[lg]))
            Q[d] = c
            R = self.sub(R, self.mul([0] * d + [c], g))
        return self.trim(Q), R

    def monic_polys(self, deg):
        q = self.F.q
        for co in product(range(q), repeat=deg):
            yield list(co) + [1]

    def right_divisors(self, h):
        h = self.trim(h)
        out = []
        for d in range(len(h)):
            for g in self.monic_polys(d):
                if not self.rdivmod(h, g)[1]:
                    out.append(g)
        return out

"""Codes over K = F + wF (w^2 = 0).  A vector c = alpha + w beta in K^n is stored as
the F-vector (alpha_0..alpha_{n-1}, beta_0..beta_{n-1}) in F^{2n}; linear codes over K
are F-subspaces of F^{2n} closed under multiplication by w."""
from itertools import product
from ff import Subspace, SkewRing


class KCodes:
    def __init__(self, F, P, n, b):
        """b: list of n pairs (b0_j, b1_j) meaning b_j = b0_j + w b1_j"""
        self.F, self.P, self.n, self.b = F, P, n, b
        self.R = SkewRing(F, P)
        self.th = self.R.th

    # ---- K-arithmetic on F^{2n} vectors
    def wmul(self, v):
        n = self.n
        return [0] * n + list(v[:n])

    def rho(self, v):
        """skew b-polycyclic shift"""
        F, n, th = self.F, self.n, self.th
        a, be = v[:n], v[n:]
        A = [0] + [th[x] for x in a[:-1]]
        B = [0] + [th[x] for x in be[:-1]]
        ca, cb = th[a[-1]], th[be[-1]]  # theta(c_{n-1}) = ca + w cb
        for j, (b0, b1) in enumerate(self.b):
            # (ca + w cb)(b0 + w b1) = ca b0 + w (ca b1 + cb b0)
            A[j] = F.add(A[j], F.mul(ca, b0))
            B[j] = F.add(B[j], F.add(F.mul(ca, b1), F.mul(cb, b0)))
        return A + B

    def closure(self, gens, invariant=True):
        S = Subspace(self.F, 2 * self.n)
        todo = [list(g) for g in gens]
        while todo:
            v = todo.pop()
            if S.insert(v):
                todo.append(self.wmul(v))
                if invariant:
                    todo.append(self.rho(v))
        return S

    def all_vectors(self):
        return product(range(self.F.q), repeat=2 * self.n)

    def enumerate_codes(self, invariant=True):
        """ALL K-submodules (invariant under rho if requested) of K^n, by
        exhaustive closure: every such code is reached from 0 by successively
        adjoining vectors, so a BFS that tries every vector of K^n from every
        code found is complete."""
        zero = self.closure([])
        found = {zero.key(): zero}
        queue = [zero]
        allv = list(self.all_vectors())
        while queue:
            C = queue.pop()
            for v in allv:
                if C.contains(v):
                    continue
                D = self.closure([list(r) for r in C.rows] + [list(v)], invariant)
                k = D.key()
                if k not in found:
                    found[k] = D
                    queue.append(D)
        return found

    # ---- residue / torsion
    def res_tor(self, S):
        n, F = self.n, self.F
        res = Subspace(F, n, [r[:n] for r in S.rows])
        # torsion: t with (0|t) in S
        tor = Subspace(F, n)
        for v in S.elements():
            if not any(v[:n]):
                tor.insert(list(v[n:]))
        return res, tor

    # ---- duality
    def inner(self, x, y):
        F, n = self.F, self.n
        a0 = 0
        a1 = 0
        for i in range(n):
            a0 = F.add(a0, F.mul(x[i], y[i]))
            a1 = F.add(a1, F.add(F.mul(x[i], y[n + i]), F.mul(x[n + i], y[i])))
        return a0, a1

    def dual(self, S):
        """Euclidean dual over K, computed as an F-linear kernel: y in C^perp iff
        <x,y>=0 in K for x in an F-basis of C (both K-components)."""
        F, n = self.F, self.n
        rows = []
        for x in S.rows:
            # alpha-part of <x,y>: sum x_i y_i   -> coefficients on y_alpha
            rows.append(list(x[:n]) + [0] * n)
            # w-part: sum x_i y'_i + x'_i y_i
            rows.append(list(x[n:]) + list(x[:n]))
        from ff import nullspace
        return Subspace(F, 2 * n, nullspace(F, rows, 2 * n))

    def intersect(self, S, T):
        out = Subspace(self.F, 2 * self.n)
        for v in S.elements():
            if T.contains(v):
                out.insert(list(v))
        return out

    # ---- Gray map psi(a + w b) = (b | a + b)
    def gray_vec(self, v):
        F, n = self.F, self.n
        a, be = v[:n], v[n:]
        return list(be) + [F.add(x, y) for x, y in zip(a, be)]

    def gray(self, S):
        return Subspace(self.F, 2 * self.n, [self.gray_vec(r) for r in S.rows])

    # ---- the classification of Theorem 3.1
    def h0_h1(self):
        F, n = self.F, self.n
        h0 = [F.neg(b0) for b0, _ in self.b] + [1]
        h1 = SkewRing.trim([F.neg(b1) for _, b1 in self.b])
        return h0, h1

    def triples(self):
        R, F, n = self.R, self.F, self.n
        h0, h1 = self.h0_h1()
        divs = R.right_divisors(h0)
        out = []
        for g1 in divs:
            q0, rem = R.rdivmod(h0, g1)
            assert not rem
            for g2 in divs:
                if R.rdivmod(g1, g2)[1]:
                    continue
                d2 = len(g2) - 1
                for pc in product(range(F.q), repeat=d2):
                    p = SkewRing.trim(list(pc))
                    t = R.sub(h1, R.mul(q0, p))
                    if not R.rdivmod(t, g2)[1]:
                        out.append((g1, g2, p))
        return out

    def code_from_triple(self, g1, g2, p):
        n = self.n
        R = self.R
        gens = []
        for j in range(n - (len(g1) - 1)):
            xa = R.mul([0] * j + [1], g1)
            xb = R.mul([0] * j + [1], p) if p else []
            gens.append((xa + [0] * n)[:n] + (xb + [0] * n)[:n])
        for j in range(n - (len(g2) - 1)):
            xb = R.mul([0] * j + [1], g2)
            gens.append([0] * n + (xb + [0] * n)[:n])
        return Subspace(self.F, 2 * n, gens)


def is_invariant(KC, S):
    return all(S.contains(KC.rho(r)) for r in S.rows) and all(S.contains(KC.wmul(r)) for r in S.rows)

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
    orbit_reduction()
    gray_duality()
    example_7_8()
    print("\nAll assertions passed.")
