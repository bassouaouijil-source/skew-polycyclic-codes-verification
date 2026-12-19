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
