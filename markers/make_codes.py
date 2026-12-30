"""The ring markers' code table: markers/codes.json (DESIGN.md, "The code table").

    python make_codes.py            # make the table by the rule and write codes.json
    python make_codes.py --check    # read the committed codes.json, write nothing: it must be the rule's,
                                    # and every property must hold (exhaustively, as the detector decodes)

A ring has no start, so a code is a word of N bits up to rotation (bit i is the ring segment from
i * 360/N to (i + 1) * 360/N degrees; bit 0 is the least significant). The rule:

1. every N-bit word in its smallest rotation;
2. kept when every rotation is at least MIN_DISTANCE bits from the word's other rotations (the
   ring's turn is as sure as its id), when the word read backwards (its mirror image) is at least
   MIN_MIRROR_DISTANCE bits from every rotation of the word, when it is balanced (between ceil(N/3)
   and floor(2N/3) ones) and has no run of equal bits longer than floor(N/3) around the ring;
3. in increasing order, a word is kept when every rotation of it is at least MIN_DISTANCE bits, and
   every rotation of its mirror image at least MIN_MIRROR_DISTANCE bits, from every rotation of
   every word kept so far;
4. the identifier is the position in the kept list, from 0.

N is BITS, chosen by measurement (DESIGN.md); `counts_tried` in the table records what the
rule gives at other N and mirror distances.

How the detector decodes (android/core/algo/src/ring.rs, `CodeTable::decode_erased`): a read with no doubtful
bit must be exactly one rotation of one word; with one doubtful bit, every other bit must match
exactly one; with more, nothing. Wrong bits are never corrected. --check proves by enumerating every
id and rotation read with up to 3 wrong bits, or up to 2 wrong bits and one doubtful bit (read
either way): the right id at the right rotation or nothing, never another, and one doubtful bit
alone always read. And of the same reads of the mirrored marker: nothing when read exactly, with
one wrong bit or with one doubtful bit (impossible at mirror distance 2); with more it can give a
marker, and --check counts how often.

The table is made once and committed; the sheet and the detector read it and never make their own.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / 'codes.json'
BITS = 14
# Between the words, and between the rotations of one word: another id or turn then needs 4 wrong
# bits, or 3 and a doubtful one.
MIN_DISTANCE = 4
# From the mirror images: 2 keeps a mirrored read, exact or with one wrong or one doubtful bit, off
# every word. 4 would make the table far smaller (N = 14: 5 markers, N = 16: 25; DESIGN.md).
MIN_MIRROR_DISTANCE = 2
# what the rule gives at other N (and mirror distances), for the record: (N, mirror distance)
ALTERNATIVES = ((12, 2), (14, 4), (16, 2), (16, 4))


def rotations(w: int, n: int) -> list[int]:
    m = (1 << n) - 1
    return [((w >> k) | (w << (n - k))) & m for k in range(n)]


def mirror(w: int, n: int) -> int:
    """The word read the other way round the ring (bit i -> bit n - 1 - i)."""
    return int(format(w, f'0{n}b')[::-1], 2)


def max_run(w: int, n: int) -> int:
    """Longest run of equal bits around the ring (n for a constant word)."""
    bits = [(w >> i) & 1 for i in range(n)]
    if len(set(bits)) == 1:
        return n
    start = next(i for i in range(n) if bits[i] != bits[i - 1])     # a run starts here
    best = run = 0
    for k in range(n):
        b = bits[(start + k) % n]
        run = run + 1 if k and b == bits[(start + k - 1) % n] else 1
        best = max(best, run)
    return best


def dist(a: int, b: int) -> int:
    return bin(a ^ b).count('1')


def self_distance(w: int, n: int) -> int:
    """The least distance between two different rotations of a word (0: periodic)."""
    return min(dist(w, q) for q in rotations(w, n)[1:])


def mirror_distance(w: int, n: int) -> int:
    """The least distance between the word's mirror image and any rotation of the word."""
    return min(dist(mirror(w, n), q) for q in rotations(w, n))


def rule(n: int, min_distance: int = MIN_DISTANCE, min_mirror: int = MIN_MIRROR_DISTANCE) -> dict:
    return {'min_ones': -(-n // 3), 'max_ones': (2 * n) // 3, 'max_run': n // 3,
            'aperiodic': True, 'min_self_distance': min_distance, 'min_mirror_distance': min_mirror,
            'min_distance': min_distance}


def make_table(n: int, min_distance: int = MIN_DISTANCE, min_mirror: int = MIN_MIRROR_DISTANCE) -> list[int]:
    r = rule(n, min_distance, min_mirror)
    kept, kept_rots = [], []
    for w in range(1 << n):
        rots = rotations(w, n)
        if w != min(rots) or self_distance(w, n) < min_distance or mirror_distance(w, n) < min_mirror:
            continue
        if not r['min_ones'] <= bin(w).count('1') <= r['max_ones'] or max_run(w, n) > r['max_run']:
            continue
        # Hamming distance is rotation invariant (and the same for both words mirrored): w and its
        # mirror against every rotation of the kept words covers every pair of rotations and mirrors
        m = mirror(w, n)
        if all(dist(w, q) >= min_distance and dist(m, q) >= min_mirror for q in kept_rots):
            kept.append(w)
            kept_rots.extend(rots)
    return kept


def table_json(n: int, words: list[int], counts: dict) -> dict:
    return {'bits': n, 'rule': rule(n), 'counts_tried': counts,
            'count': len(words), 'words': words,
            # bit 0 first, as the ring reads clockwise from the marker's +x
            'words_bin': [format(w, f'0{n}b')[::-1] for w in words]}


class Decoder:
    """The detector's decoding on many reads at once, through a lookup table of all 2^N words."""

    def __init__(self, words: list[int], n: int):
        self.exact = np.full(1 << n, -1, np.int64)     # id * n + rotation of the word, or -1
        for i, w in enumerate(words):
            for k, q in enumerate(rotations(w, n)):
                self.exact[q] = i * n + k

    def __call__(self, obs: np.ndarray, erased: np.ndarray) -> np.ndarray:
        """Per read (word, erased mask of at most one bit): id * n + rotation, or -1."""
        e0, e1 = self.exact[obs & ~erased], self.exact[obs | erased]
        one = np.where((e0 >= 0) & (e1 < 0), e0, np.where((e1 >= 0) & (e0 < 0), e1, -1))
        return np.where(erased == 0, self.exact[obs], one)


def reads(q: int, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every read of the word q with at most three wrong bits, and with at most two wrong bits and one
    doubtful bit, read either way: the words, the erased masks and the number of wrong bits."""
    obs, era, nw = [], [], []
    for k in range(4):
        for wrong in itertools.combinations(range(n), k):
            x = q
            for b in wrong:
                x ^= 1 << b
            obs.append(x)
            era.append(0)
            nw.append(k)
            if k == 3:
                continue
            for d in range(n):
                for v in (0, 1):
                    obs.append((x & ~(1 << d)) | (v << d))
                    era.append(1 << d)
                    nw.append(k)
    return np.array(obs, np.int64), np.array(era, np.int64), np.array(nw)


def check(table: dict) -> tuple[list[str], dict]:
    """Every property of the table, from its words alone. Returns the failures (none: it holds) and
    what the exhaustive decoding found."""
    n, words, r = table['bits'], table['words'], table['rule']
    md, mm = r['min_distance'], r.get('min_mirror_distance', 0)
    fails = []
    if table['count'] != len(words):
        fails.append(f"count {table['count']} != {len(words)} words")
    if words != make_table(n, md, mm):
        fails.append("the words are not the rule's")
    for i, w in enumerate(words):
        if w != min(rotations(w, n)):
            fails.append(f'{i}: not in its smallest rotation')
        if self_distance(w, n) < r.get('min_self_distance', n):
            fails.append(f'{i}: two of its rotations {self_distance(w, n)} bits apart')
        if mirror_distance(w, n) < mm:
            fails.append(f'{i}: its mirror image {mirror_distance(w, n)} bits from it')
        if not r['min_ones'] <= bin(w).count('1') <= r['max_ones']:
            fails.append(f'{i}: {bin(w).count("1")} ones')
        if max_run(w, n) > r['max_run']:
            fails.append(f'{i}: run of {max_run(w, n)}')
        if table['words_bin'][i] != format(w, f'0{n}b')[::-1]:
            fails.append(f'{i}: words_bin')
    worst, worst_m = n, n
    for (i, a), (j, b) in itertools.combinations(enumerate(words), 2):
        rb = rotations(b, n)
        d = min(dist(a, q) for q in rb)
        dm = min(dist(mirror(a, n), q) for q in rb)
        worst, worst_m = min(worst, d), min(worst_m, dm)
        if d < md or dm < mm:
            fails.append(f'{i}, {j}: {d} bits apart, {dm} mirrored')
    dec = Decoder(words, n)
    s = {'reads': 0, 'right': 0, 'nothing': 0, 'other': 0, 'one_doubtful': 0, 'one_doubtful_read': 0,
         'mirror_reads': 0, 'mirror_found_le1': 0, 'mirror_found_1w1d': 0, 'mirror_found_2w': 0,
         'mirror_found_3w': 0, 'mirror_1w1d': 0, 'mirror_2w': 0, 'mirror_3w': 0}
    for i, w in enumerate(words):
        for k, (q, qm) in enumerate(zip(rotations(w, n), rotations(mirror(w, n), n))):
            want = i * n + k
            obs, era, nw = reads(q, n)
            got = dec(obs, era)
            s['reads'] += len(got)
            s['right'] += int((got == want).sum())
            s['nothing'] += int((got == -1).sum())
            s['other'] += int(((got != -1) & (got != want)).sum())
            dbt = (nw == 0) & (era != 0)
            s['one_doubtful'] += int(dbt.sum())
            s['one_doubtful_read'] += int((got[dbt] == want).sum())
            # the same reads of the mirrored marker
            obs, era, nw = reads(qm, n)
            got = dec(obs, era) != -1
            s['mirror_reads'] += len(got)
            s['mirror_found_le1'] += int((got & (nw + (era != 0) <= 1)).sum())
            s['mirror_found_1w1d'] += int((got & (nw == 1) & (era != 0)).sum())
            s['mirror_found_2w'] += int((got & (nw == 2)).sum())
            s['mirror_found_3w'] += int((got & (nw == 3)).sum())
            s['mirror_1w1d'] += int(((nw == 1) & (era != 0)).sum())
            s['mirror_2w'] += int((nw == 2).sum())
            s['mirror_3w'] += int((nw == 3).sum())
    if s['other']:
        fails.append(f"{s['other']} reads with <= 3 wrong (or 2 wrong and 1 doubtful) bits give another id or turn")
    if s['one_doubtful_read'] != s['one_doubtful']:
        fails.append(f"one doubtful bit read in {s['one_doubtful_read']} of {s['one_doubtful']} cases")
    if s['mirror_found_le1']:
        fails.append(f"{s['mirror_found_le1']} reads of a mirrored marker, exact or with one wrong or one "
                     f"doubtful bit, give a marker")
    s['min_distance_found'], s['min_mirror_distance_found'] = worst, worst_m
    return fails, s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--check', action='store_true',
                    help='verify the committed codes.json against the rule and every property; writes nothing')
    a = ap.parse_args()
    words = make_table(BITS)
    counts = {f'{n}/{m}': len(make_table(n, MIN_DISTANCE, m)) for n, m in ALTERNATIVES}
    counts[f'{BITS}/{MIN_MIRROR_DISTANCE}'] = len(words)
    want = table_json(BITS, words, counts)
    if not a.check:
        OUT.write_text(json.dumps(want, indent=1) + '\n', encoding='utf-8')
        print(f'{OUT.name}: N = {BITS}, {len(words)} markers, distances {MIN_DISTANCE} / {MIN_DISTANCE} / '
              f'mirror {MIN_MIRROR_DISTANCE} (others, N/mirror: {counts})')
        return
    t = json.loads(OUT.read_text(encoding='utf-8'))
    fails, s = check(t)
    if t != want:
        fails.insert(0, f'{OUT.name} is not what the rule gives now (run make_codes.py to rewrite it)')
    print(f"{OUT.name}: N = {t['bits']}, {t['count']} markers; least distance between words "
          f"{s['min_distance_found']}, from a mirror image {s['min_mirror_distance_found']}")
    print(f"every id x rotation x (<= 3 wrong, or <= 2 wrong + 1 doubtful bit): {s['reads']} reads, right "
          f"{s['right']}, nothing {s['nothing']}, another id or turn {s['other']}; one doubtful bit alone read "
          f"{s['one_doubtful_read']} of {s['one_doubtful']}")
    print(f"mirrored, of {s['mirror_reads']} reads, giving a marker: exact, one wrong or one doubtful bit "
          f"{s['mirror_found_le1']}; one wrong + one doubtful {s['mirror_found_1w1d']} of {s['mirror_1w1d']}; "
          f"two wrong (one doubtful or none) {s['mirror_found_2w']} of {s['mirror_2w']}; three wrong "
          f"{s['mirror_found_3w']} of {s['mirror_3w']}")
    for f in fails:
        print('FAIL', f)
    raise SystemExit(1 if fails else 0)


if __name__ == '__main__':
    main()
