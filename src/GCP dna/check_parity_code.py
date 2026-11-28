"""
Check-parity code of GC+: construction, verification and decoding.

The c2*l check-parity bits (one RS symbol) select a codeword c of a codebook C of length n_check,
which is appended at the end of the GC+ codeword. The codebook is designed so that the check
parities can always be recovered when at most t_check edits hit the check-parity region.

Window sets.
    For a codeword c, W(c) is the set of all windows of length n_check that the decoder can read
    when c is sent and at most t_check of its symbols are edited by the channel:
      * each edited symbol x is deleted, substituted by another symbol, or preceded by an
        inserted symbol (output (s, x)), exactly as in binary_channel / DNA_channel;
      * if the edited codeword is shorter than n_check, the window starts with arbitrary symbols
        (the end of the preceding part of the GC+ codeword);
      * if it is longer, the window is its last n_check symbols.

Codebook condition.
    W(c) and W(c') are disjoint for every pair of distinct codewords c, c'. Then every window
    produced by at most t_check edits belongs to the window set of exactly one codeword, so the
    check parities are recovered without error.

Decoder.
    Return the unique codeword whose window set contains the received window (table lookup).
    If the window belongs to no window set (more than t_check edits), return the codeword with
    the smallest Levenshtein distance to the window; this case is counted as a failure in the
    theoretical analysis.

Usage (from this folder):
    python check_parity_code.py construct --n 21 --alphabet 01 --size 128 --t 2 --seed 2 --out codebook_binary.txt
    python check_parity_code.py construct --n 13 --alphabet ACGT --size 256 --t 2 --seed 2 --out codebook_DNA.txt
    python check_parity_code.py verify --codebook codebook_binary.txt --alphabet 01 --t 2
"""
import argparse
import hashlib
import itertools
import os
import random
import time

import numpy as np

_CACHE_DIR = os.path.dirname(os.path.abspath(__file__))
_TABLES = {}   # in-process cache: key -> (keys, vals)


# --------------------------------------------------------------------------------------------
# Window sets
# --------------------------------------------------------------------------------------------
def _as_str(word) -> str:
    """Codeword or window as a string ('0'/'1' for binary lists of ints, 'ACGT' for DNA)."""
    return word if isinstance(word, str) else ''.join(str(int(s)) for s in word)


def window_set(c: str, alphabet: str, t: int) -> set:
    """W(c): all length-n windows readable after at most t channel edits of codeword c."""
    n = len(c)
    out = set()
    for k in range(t + 1):
        for pos in itertools.combinations(range(n), k):
            # options per edited symbol: deletion, substitutions, insertions (s, x)
            opts = [[''] + [b for b in alphabet if b != c[p]] + [s + c[p] for s in alphabet] for p in pos]
            for choice in itertools.product(*opts):
                s = list(c)
                for p, ch in zip(pos, choice):
                    s[p] = ch
                e = ''.join(s)
                if len(e) >= n:
                    out.add(e[-n:])
                else:
                    for f in itertools.product(alphabet, repeat=n - len(e)):
                        out.add(''.join(f) + e)
    return out


def _key_fn(alphabet: str):
    base = len(alphabet)
    trans = str.maketrans({a: str(i) for i, a in enumerate(alphabet)})
    return lambda w: int(w.translate(trans), base)


# --------------------------------------------------------------------------------------------
# Lookup table (sorted window keys -> codeword index)
# --------------------------------------------------------------------------------------------
def build_window_table(codebook, alphabet: str, t: int):
    """Sorted array of window keys and the codeword index of each window.
    Raises ValueError if two codewords share a window (codebook condition violated)."""
    cb = [_as_str(c) for c in codebook]
    key = _key_fn(alphabet)
    keys, vals = [], []
    for i, c in enumerate(cb):
        ks = [key(w) for w in window_set(c, alphabet, t)]
        keys.extend(ks)
        vals.extend([i] * len(ks))
    keys = np.asarray(keys, dtype=np.int64)
    vals = np.asarray(vals, dtype=np.int32)
    order = np.argsort(keys, kind='stable')
    keys, vals = keys[order], vals[order]
    dup = keys[1:] == keys[:-1]
    if np.any(dup & (vals[1:] != vals[:-1])):
        raise ValueError("codebook condition violated: two codewords share a window")
    keep = np.concatenate(([True], ~dup))
    return keys[keep], vals[keep]


def get_window_table(codebook, alphabet: str, t: int):
    """Window table, cached in memory and on disk (file next to this module).
    Call it once in the main process before starting worker processes."""
    cb = [_as_str(c) for c in codebook]
    tag = hashlib.sha1(('|'.join(cb) + f'#{alphabet}#{t}').encode()).hexdigest()[:16]
    if tag in _TABLES:
        return _TABLES[tag]
    path = os.path.join(_CACHE_DIR, f'.check_table_{tag}.npz')
    if os.path.exists(path):
        d = np.load(path)
        table = (d['keys'], d['vals'])
    else:
        table = build_window_table(cb, alphabet, t)
        tmp = path + f'.{os.getpid()}.tmp.npz'
        np.savez(tmp, keys=table[0], vals=table[1])
        os.replace(tmp, path)
    _TABLES[tag] = table
    return table


# --------------------------------------------------------------------------------------------
# Decoder
# --------------------------------------------------------------------------------------------
def levenshtein(a, b) -> int:
    """Levenshtein distance between two sequences."""
    m, n = len(a), len(b)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        curr[0] = i
        ai = a[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[n]


def decode_check_parity(window, codebook, alphabet: str, t: int) -> int:
    """Index of the decoded check-parity codeword for a received window of length n_check."""
    keys, vals = get_window_table(codebook, alphabet, t)
    w = _as_str(window)
    k = _key_fn(alphabet)(w)
    j = int(np.searchsorted(keys, k))
    if j < len(keys) and keys[j] == k:
        return int(vals[j])
    # more than t edits in the check-parity region: closest codeword in Levenshtein distance
    cb = [_as_str(c) for c in codebook]
    return min(range(len(cb)), key=lambda i: levenshtein(cb[i], w))


# --------------------------------------------------------------------------------------------
# Construction and verification
# --------------------------------------------------------------------------------------------
def construct_codebook(n: int, alphabet: str, size: int, t: int, seed: int = 0, time_limit: float = 3600.0):
    """Greedy construction: draw random words and keep a word if its window set is disjoint
    from the window sets of the words kept so far."""
    rng = random.Random(seed)
    used, code = set(), []
    t0, tried = time.time(), 0
    while len(code) < size:
        if time.time() - t0 > time_limit:
            raise RuntimeError(f"only {len(code)} codewords found within the time limit")
        c = ''.join(rng.choice(alphabet) for _ in range(n))
        tried += 1
        w = window_set(c, alphabet, t)
        if used.isdisjoint(w):
            used |= w
            code.append(c)
    return code, tried


def verify_codebook(codebook, alphabet: str, t: int) -> bool:
    try:
        build_window_table(codebook, alphabet, t)
        return True
    except ValueError:
        return False


def load_codebook(path: str):
    with open(path, encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('construct')
    a.add_argument('--n', type=int, required=True)
    a.add_argument('--alphabet', required=True)
    a.add_argument('--size', type=int, required=True)
    a.add_argument('--t', type=int, default=2)
    a.add_argument('--seed', type=int, default=0)
    a.add_argument('--out', required=True)
    b = sub.add_parser('verify')
    b.add_argument('--codebook', required=True)
    b.add_argument('--alphabet', required=True)
    b.add_argument('--t', type=int, default=2)
    args = ap.parse_args()
    if args.cmd == 'construct':
        t0 = time.time()
        code, tried = construct_codebook(args.n, args.alphabet, args.size, args.t, args.seed)
        with open(args.out, 'w', encoding='utf-8') as f:
            f.write('\n'.join(code) + '\n')
        print(f"{len(code)} codewords of length {args.n} after {tried} candidates ({time.time() - t0:.0f} s)")
    else:
        cb = load_codebook(args.codebook)
        ok = verify_codebook(cb, args.alphabet, args.t)
        print(f"{args.codebook}: {len(cb)} codewords of length {len(cb[0])}, "
              f"window sets {'disjoint' if ok else 'NOT disjoint'} for t={args.t}")
