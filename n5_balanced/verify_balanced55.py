"""Check the ordered propagation log for Theorem 3 without an LP solver.
Run from n5_balanced after cert55 and dump55 on a little-endian machine
with 32-bit C int. Checks use assertions; do not run with python -O.
The enumeration and initial 0/1 certificates are checked by cert55.c.
"""
import math
import pickle
import struct
import sys
from fractions import Fraction
from pathlib import Path


class CertificateUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ('fractions', 'Fraction'):
            return Fraction
        raise ValueError(f'Unexpected type: {module}.{name}')


def keys_from_file(path):
    values = [k for k, in struct.iter_unpack('<Q', Path(path).read_bytes())]
    assert len(set(values)) == len(values)
    return set(values)


def check_weights(keys, ranks, ne, target, weights, settled):
    assert len(ranks) == 5 * ne and all(r < 5 for r in ranks)
    assert target in keys and target not in settled
    assert len({c for c, w in weights}) == len(weights)
    assert all(0 <= c < 20 and isinstance(w, (Fraction, int)) for c, w in weights)
    assert all(w >= 0 or keys[c] in settled for c, w in weights)
    assert any(w > 0 and keys[c] == target for c, w in weights)
    denominator = math.lcm(*(Fraction(w).denominator for _, w in weights))
    utility = [[0] * 5 for _ in range(5)]
    for c, w in weights:
        i, k = divmod(c, 4)
        for r in range(k + 1):
            utility[i][r] += int(w * denominator)
    values = {sum(utility[i][ranks[5*a+i]] for i in range(5)) for a in range(ne)}
    assert len(values) == 1, (target, values)


def main():
    if not __debug__ or sys.byteorder != 'little':
        raise RuntimeError('Run without -O on a little-endian platform')
    with open('exact_certs55.pkl', 'rb') as f:
        log = CertificateUnpickler(f).load()
    settled = keys_from_file('cert_keys55.bin')
    unsettled = keys_from_file('uncert_keys55.bin')
    assert len(settled) == 2162280 and len(unsettled) == 110900
    assert not settled & unsettled
    assert len(log) == len(unsettled)
    needed = {i for i, _, _ in log}
    records = {}
    header = struct.Struct('<5i20Qi')
    with open('lp55.bin', 'rb') as f:
        pi = 0
        while raw := f.read(header.size):
            *p, ne = header.unpack(raw)
            assert 1 <= ne <= 120
            keys = tuple(p[5:])
            ranks = f.read(5*ne)
            assert len(ranks) == 5*ne
            if pi in needed:
                records[pi] = (keys, ranks, ne)
            pi += 1
    assert pi == 483690 and len(records) == len(needed)
    for pi, key, weights in log:
        assert key in unsettled and key not in settled
        keys, ranks, ne = records[pi]
        if weights == 'trivial':
            assert ne == 1 and key in keys
        else:
            check_weights(keys, ranks, ne, key, weights, settled)
        settled.add(key)
    assert len(settled) == 2273180 and unsettled <= settled
    print('VERIFIED 110900 exact propagation certificates; all 2273180 cases settled')


if __name__ == '__main__':
    main()
