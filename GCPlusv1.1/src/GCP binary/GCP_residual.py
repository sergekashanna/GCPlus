"""
Approximation of the residual term of Theorem 1 (Appendix).

    R = Pr(E, G),   G = no E1, no E2, no E3,

i.e. decoding errors that occur although none of the three problematic events happens.
On G the effective offset pattern delta* is in the search space and yields the correct,
validated guess, so an error requires an incorrect validated guess from a pattern processed
before delta*. The approximation is

    R_hat = sum_{Delta, l, e>=1, zeta} pi_Delta(l, e, zeta) * min{1, A_Delta(l, e, zeta)},

    A_Delta(l, e, zeta) = sum_{(l', e') < (l, e)} N_Delta(l', e') gamma(e')
                          + (kappa_zeta(e) N_Delta(l, e) - 1) gamma(e),

where
  * gamma(e) = V_q(N'-e, t_e) q^{-(c1-e)-c2}, t_e = floor((c1-e)/2), upper bounds the probability
    that a wrong pattern with e erasures yields an accepted incorrect guess, when the non-erased
    symbols are modelled as a uniformly random word (random-word approximation);
  * N_Delta(l, e) is the number of patterns of P_general with L1-norm l and e non-zero entries;
  * patterns are processed in increasing L1-norm, then increasing number of non-zero entries,
    then patterns with a non-zero last entry first (zeta = 1); the order within each of these
    two classes is arbitrary;
  * kappa_1(e) = e/N' is the fraction of patterns of a group with a non-zero last entry and
    kappa_0(e) = 1, so that kappa_zeta(e) N_Delta(l, e) - 1 bounds the number of patterns of the
    group of delta* processed before delta*;
  * pi_Delta(l, e, zeta) = Pr(Delta, ||delta*||_1 = l, ||delta*||_0 = e, zeta(delta*) = zeta,
    no E1, no E2), computed by a forward recursion over the segments.

The decoding window is encoded in `lambda_depths`: lambda(Delta) = lambda_depths[|Delta|] for
|Delta| < len(lambda_depths), and lambda(Delta) = -1 (no search, decoding failure) otherwise.

All lengths are in working-domain symbols (bits for the binary code, nucleotides for DNA);
q is the RS field size (2**l for binary, 4**l for DNA with l in nucleotides).
"""
from math import comb
from functools import lru_cache


def _binom(a: int, b: int) -> int:
    """Binomial coefficient with the paper's convention: C(a, a) = 1 (also for a = -1),
    C(a, b) = 0 if b > a or (b < 0 and a != b)."""
    if a == b:
        return 1
    if b < 0 or b > a:
        return 0
    return comb(a, b)


def gamma_random_word(N: int, c1: int, c2: int, q: int) -> dict:
    """gamma(e) = V_q(N-e, t_e) * q^{-(c1-e)-c2}, e = 0..c1."""
    out = {}
    for e in range(c1 + 1):
        t = (c1 - e) // 2
        vol = sum(comb(N - e, i) * (q - 1) ** i for i in range(t + 1))
        out[e] = vol / float(q) ** (c1 - e + c2)
    return out


def group_size(d: int, L1: int, s: int, N: int) -> int:
    """N_Delta(l, s) for |Delta| = d: number of patterns with L1-norm L1 and s non-zero entries."""
    if (L1 - d) % 2 or L1 < d:
        return 0
    c = (L1 - d) // 2
    if s == 0:
        return 1 if L1 == 0 else 0
    rows = sum(_binom(s, j) * _binom(d + c - 1, s - j - 1) * _binom(c - 1, j - 1) for j in range(s + 1))
    return comb(N, s) * rows


def _segment_pmf(l: int, Pd: float, Pi: float, Ps: float) -> dict:
    """Joint PMF of (D_i, E_i) for one segment of l symbols:
    D = #ins - #del; E = 0 (error-free), 1 (#del != #ins), 2 (errors without offset)."""
    P0 = 1.0 - Pd - Pi - Ps
    out = {}
    for nd in range(l + 1):
        for ni in range(l + 1 - nd):
            for ns in range(l + 1 - nd - ni):
                n0 = l - nd - ni - ns
                p = comb(l, nd) * comb(l - nd, ni) * comb(l - nd - ni, ns) \
                    * Pd ** nd * Pi ** ni * Ps ** ns * P0 ** n0
                if p == 0.0:
                    continue
                D = ni - nd
                E = 0 if (nd == 0 and ni == 0 and ns == 0) else (1 if nd != ni else 2)
                out[(D, E)] = out.get((D, E), 0.0) + p
    return out


def _offset_pmf(m: int, Pd: float, Pi: float) -> dict:
    """PMF of the net offset (#ins - #del) over m symbols (Proposition 1)."""
    out = {}
    for nd in range(m + 1):
        for ni in range(m + 1 - nd):
            p = comb(m, nd) * comb(m - nd, ni) * Pd ** nd * Pi ** ni * (1.0 - Pd - Pi) ** (m - nd - ni)
            out[ni - nd] = out.get(ni - nd, 0.0) + p
    return out


def configuration_pmf(l: int, N: int, c1: int, n_tilde: int, lambda_depths, Pd: float, Pi: float, Ps: float,
                      thr: float = 1e-24) -> dict:
    """pi_Delta(l*, s*, zeta) as a dict {(|Delta|, l*, s*, zeta): prob}, restricted to no E1 and
    no E2 (E3 is dropped, which can only increase R_hat)."""
    lim = len(lambda_depths)
    lam_max = max(lambda_depths) if lim else 0
    seg = _segment_pmf(l, Pd, Pi, Ps)

    # forward recursion over the first N-1 segments: state (partial sum, partial L1, #E=1, #E=2)
    states = {(0, 0, 0, 0): 1.0}
    for _ in range(N - 1):
        new = {}
        for (sd, l1, j1, j2), p in states.items():
            for (D, E), pe in seg.items():
                nj1 = j1 + (E == 1)
                nj2 = j2 + (E == 2)
                if nj1 + 2 * nj2 > c1:                # violates no-E1 (error count only grows)
                    continue
                nsd = sd + D
                nl1 = l1 + abs(D)
                if nl1 - abs(nsd) > 2 * lam_max:     # violates no-E2 (L1 - |sum| only grows)
                    continue
                pq = p * pe
                if pq < thr:
                    continue
                key = (nsd, nl1, nj1, nj2)
                new[key] = new.get(key, 0.0) + pq
        states = new

    # last segment and offset Q of the n_tilde encoded check-parity symbols
    Q = _offset_pmf(n_tilde, Pd, Pi)
    pi = {}
    for (sd, l1, j1, j2), p in states.items():
        for (DN, EN), pe in seg.items():
            for qv, pq in Q.items():
                Delta = sd + DN + qv
                d = abs(Delta)
                if d >= lim:                          # lambda(Delta) = -1: no search (in E2)
                    continue
                lam = lambda_depths[d]
                if j1 + 2 * j2 + EN + (qv != 0) > c1:  # E1
                    continue
                if l1 + abs(DN) + abs(qv) > d + 2 * lam:  # E2
                    continue
                last = DN + qv                        # last entry of delta*
                zeta = int(last != 0)
                s_star = j1 + zeta
                l_star = l1 + abs(last)
                key = (d, l_star, s_star, zeta)
                pi[key] = pi.get(key, 0.0) + p * pe * pq
    return pi


def preceding_in_group(n: int, N: int, s: int, zeta: int) -> float:
    """Upper bound on the number of patterns of a group of size n with s non-zero entries processed
    before delta*: all other patterns with a non-zero last entry if zeta = 1, the whole group
    otherwise."""
    if zeta:
        return n * s / N - 1
    return n - 1


def residual_approx(l: int, N: int, c1: int, c2: int, q: int, n_tilde: int, lambda_depths,
                    Pd: float, Pi: float, Ps: float) -> float:
    """R_hat for one value of (Pd, Pi, Ps)."""
    gamma = gamma_random_word(N, c1, c2, q)
    pi = configuration_pmf(l, N, c1, n_tilde, lambda_depths, Pd, Pi, Ps)

    @lru_cache(maxsize=None)
    def groups(d):
        lam = lambda_depths[d]
        return tuple((L1, s, group_size(d, L1, s, N))
                     for L1 in range(d, d + 2 * lam + 1, 2)
                     for s in range(0, min(c1, L1) + 1))

    R = 0.0
    for (d, l_star, s_star, zeta), p in pi.items():
        if s_star == 0:                               # delta* = 0 is processed first: no error
            continue
        A = 0.0
        for (L1, s, n) in groups(d):
            if (L1, s) < (l_star, s_star):
                A += n * gamma[s]
            elif (L1, s) == (l_star, s_star):
                A += preceding_in_group(n, N, s, zeta) * gamma[s]
        R += p * min(1.0, A)
    return R
