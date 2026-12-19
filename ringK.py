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
