"""Minimal Reed-Solomon erasure coding over GF(256), systematic Vandermonde.
Self-contained, no external deps. Used to protect SCV1 base-layer packets.
GF(256) primitive polynomial 0x11d (x^8+x^4+x^3+x^2+1)."""
import numpy as np

EXP = [0] * 512
LOG = [0] * 256
_x = 1
for _i in range(255):
    EXP[_i] = _x
    LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    EXP[_i] = EXP[_i - 255]


def gmul(a, b):
    if a == 0 or b == 0:
        return 0
    return EXP[LOG[a] + LOG[b]]


def ginv(a):
    if a == 0:
        raise ZeroDivisionError("GF inverse of 0")
    return EXP[255 - LOG[a]]


def vandermonde(rows, cols):
    """rows x cols matrix, element [i,j] = alpha^(i*j), i,j start 0."""
    m = np.zeros((rows, cols), dtype=np.uint8)
    for i in range(rows):
        for j in range(cols):
            m[i, j] = EXP[(i * j) % 255]
    return m


def encode(data_blocks, n_parity):
    """Systematic RS: return data_blocks + parity blocks.
    data_blocks: list of np.uint8 arrays, all same length (pre-padded by caller).
    Parity block j = sum_i coeff[j,i] * data[i], coeff from Vandermonde rows k..k+m-1."""
    k = len(data_blocks)
    L = len(data_blocks[0])
    coeff = vandermonde(n_parity, k)  # rows start at exponent 0 -> could collide with identity; offset rows
    # Offset parity rows by k to avoid degenerate all-ones row overlap; use rows k..k+n_parity-1
    coeff = np.array([[EXP[((k + r) * c) % 255] for c in range(k)] for r in range(n_parity)], dtype=np.uint8)
    out = [np.array(b, dtype=np.uint8).copy() for b in data_blocks]
    for r in range(n_parity):
        par = np.zeros(L, dtype=np.uint8)
        for i in range(k):
            c = coeff[r, i]
            if c:
                par ^= (data_blocks[i] * c).astype(np.uint8) if c == 1 else np.array([gmul(int(v), int(c)) for v in data_blocks[i]], dtype=np.uint8)
        out.append(par)
    return out, coeff


def decode(received, present, k, block_len):
    """Reconstruct first k data blocks from any k of (k+m) received blocks.
    received: list of blocks (len n=k+m); present: bool list; k: number of data blocks."""
    idx = [i for i in range(len(received)) if present[i]]
    if len(idx) < k:
        return None
    idx = idx[:k]  # use first k available (systematic or parity)
    # Build k x k matrix: for received block index s, its generator row.
    # Data block i generator = e_i (systematic). Parity row r -> coeff[r].
    # We need coeff matrix G (n x k); use stored? recompute with same rule.
    m = len(received) - k
    G = np.zeros((len(received), k), dtype=np.uint8)
    G[:k, :] = np.eye(k, dtype=np.uint8)
    for r in range(m):
        G[k + r, :] = [EXP[((k + r) * c) % 255] for c in range(k)]
    A = G[idx, :].astype(np.int32)  # k x k
    # Invert A over GF(256) via Gauss-Jordan
    Aaug = np.concatenate([A, np.eye(k, dtype=np.int32)], axis=1)  # k x 2k
    row = 0
    pivot_col = []
    for col in range(k):
        pr = None
        for r in range(row, k):
            if Aaug[r, col] != 0:
                pr = r
                break
        if pr is None:
            return None
        Aaug[[row, pr]] = Aaug[[pr, row]]
        inv = ginv(int(Aaug[row, col]))
        Aaug[row] = [gmul(int(v), inv) for v in Aaug[row]]
        for r in range(k):
            if r != row and Aaug[r, col] != 0:
                f = int(Aaug[r, col])
                Aaug[r] = [(int(Aaug[r, c]) ^ gmul(f, int(Aaug[row, c]))) for c in range(2 * k)]
        pivot_col.append(col)
        row += 1
    Ainv = np.array(Aaug[:, k:], dtype=np.uint8)
    # data[i] = sum_j Ainv[i,j] * received[idx[j]]
    data = []
    for i in range(k):
        acc = np.zeros(block_len, dtype=np.uint8)
        for j in range(k):
            c = int(Ainv[i, j])
            if c:
                acc ^= np.array([gmul(int(v), c) for v in received[idx[j]]], dtype=np.uint8)
        data.append(acc)
    return data


def self_test():
    import random
    rng = random.Random(7)
    for k in (4, 6):
        for m in (1, 2, 3):
            for trial in range(6):
                L = 32
                data = [np.array([rng.randrange(256) for _ in range(L)], dtype=np.uint8) for _ in range(k)]
                blocks, _ = encode(data, m)
                n = k + m
                drop = rng.sample(range(n), m)  # drop any m blocks
                present = [i not in drop for i in range(n)]
                got = decode(blocks, present, k, L)
                assert got is not None, (k, m, drop)
                for i in range(k):
                    assert np.array_equal(got[i], data[i]), (k, m, drop, i)
    return "RS GF(256) self-test PASS: k in {4,6}, m in {1,2,3}, 6 trials each"


if __name__ == "__main__":
    print(self_test())
