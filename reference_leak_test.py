"""
A drop-in test for whether a design score leaks the native sequence.

BACKGROUND

Section 3 of the accompanying note shows that an excluded-volume term calibrated
against native side-chain volumes inflated native-sequence recovery by roughly
thirty to forty percentage points, and section 3.5 shows the information is there
for any score that makes the same calibration choice. Neither result tells another
author whether THEIR score has the problem.

This does. It is the design-recovery analogue of the antisymmetry tests that
exposed native-state bias in stability predictors, where a balanced dataset of
forward and reverse mutations revealed that many published tools were not
symmetric and had covert access to the native state [Usmanova 2018, Pucci 2018].
The mechanism here is different, a reference state rather than a training-set
imbalance, but the shape of the fix is the same: construct the comparison that
makes the leak visible, and report the number.

THE TEST

A design score is a function score(sequence, structure) that you maximise over
sequences. If any term in it is calibrated using the native identity at each
position, then the score knows part of the answer before it starts.

Run the same optimiser three times:

    1. native reference      the score as published
    2. permuted reference    native identities shuffled between positions, used
                             ONLY where the reference is computed; the contact
                             map, the geometry and every other term stay fixed
    3. blind reference       the reference replaced by a sequence-independent
                             value, e.g. the observed Cbeta-Cbeta distance

Recovery under (1) minus recovery under (2) is the leak. Permuting rather than
removing is the important part: it holds the reference's distribution, magnitude
and functional form constant, and changes only whether it is aligned with the
truth. A score with no leak is unaffected. Row (3) is the honest number to report.

INTERPRETING IT

    drop < 1 point     no meaningful leak
    1 to 5 points      worth disclosing
    > 5 points         the published recovery figure is not a measure of the
                       method, and should not be compared to backbone-only
                       methods such as ProteinMPNN or ESM-IF

USING IT ON YOUR OWN SCORE

Implement one function and call check().

    def my_score(seq, ctx):
        '''seq: candidate sequence as a string.
           ctx: whatever your score needs. ctx["ref"] must be the per-position
                reference values, so this harness can swap them.'''
        ...
        return a float, higher is better

    check(my_score, native_sequence, make_ctx)

where make_ctx(reference_sequence) returns the ctx built from that sequence. The
harness calls it three times, with the native, with a permutation, and with None
for the blind case.

This file also demonstrates the test on a deliberately leaky toy score, so you
can confirm the harness detects a leak it is known to contain.

    python reference_leak_test.py
"""
import math
import numpy as np

AAS = 'ACDEFGHIKLMNPQRSTVWY'
VOL = {'A': 88.6, 'R': 173.4, 'N': 114.1, 'D': 111.1, 'C': 108.5, 'Q': 143.8,
       'E': 138.4, 'G': 60.1, 'H': 153.2, 'I': 166.7, 'L': 166.7, 'K': 168.6,
       'M': 162.9, 'F': 189.9, 'P': 112.7, 'S': 89.0, 'T': 116.1, 'W': 227.8,
       'Y': 193.6, 'V': 140.0}
RAD = {a: (3 * v / (4 * math.pi)) ** (1 / 3.) for a, v in VOL.items()}


# --------------------------------------------------------------- the harness
def greedy_design(score, ctx, L, rng, sweeps=30):
    """Maximise score over sequences by single-position hill-climbing."""
    seq = list(rng.choice(list(AAS), L))
    best = score(''.join(seq), ctx)
    for _ in range(sweeps):
        improved = False
        for i in rng.permutation(L):
            keep, cur = seq[i], best
            for a in AAS:
                if a == keep:
                    continue
                seq[i] = a
                s = score(''.join(seq), ctx)
                if s > cur:
                    cur, keep, improved = s, a, True
            seq[i] = keep
            best = cur
        if not improved:
            break
    return ''.join(seq), best


def recovery(designed, native):
    return 100.0 * sum(d == n for d, n in zip(designed, native)) / len(native)


def check(score, native, make_ctx, starts=5, seed=37, verbose=True):
    """Run the three conditions and report the leak.

    score(seq, ctx) -> float, higher is better
    make_ctx(reference_sequence_or_None) -> ctx
    """
    rng = np.random.default_rng(seed)
    L = len(native)
    conditions = [
        ('native reference', native),
        ('permuted reference', ''.join(rng.permutation(list(native)))),
        ('blind reference', None),
    ]
    out = {}
    for label, ref in conditions:
        ctx = make_ctx(ref)
        recs = []
        for k in range(starts):
            designed, _ = greedy_design(score, ctx,
                                        L, np.random.default_rng(seed + k))
            recs.append(recovery(designed, native))
        out[label] = (float(np.mean(recs)), float(np.std(recs)))

    if verbose:
        print(f'{"condition":<22}{"recovery":>10}{"sd":>8}')
        for label, _ in conditions:
            m, s = out[label]
            print(f'{label:<22}{m:9.2f}%{s:8.2f}')
        leak = out['native reference'][0] - out['permuted reference'][0]
        blind = out['native reference'][0] - out['blind reference'][0]
        print()
        print(f'leak, native minus permuted: {leak:+.2f} points')
        print(f'      native minus blind:    {blind:+.2f} points')
        verdict = ('no meaningful leak' if leak < 1 else
                   'worth disclosing' if leak <= 5 else
                   'RECOVERY FIGURE DOES NOT MEASURE THE METHOD')
        print(f'verdict: {verdict}')
    return out


# ------------------------------------------- demonstration on a leaky score
def _demo():
    """A toy pairwise score with the same reference-state mistake as section 3.

    Contacts are fixed and random. The steric term's zero point is the sum of the
    two NATIVE radii at the contacting positions, which is the leak. Everything
    else about the score is identical between conditions.
    """
    rng = np.random.default_rng(0)
    L = 40
    native = ''.join(rng.choice(list(AAS), L))
    pairs = set()
    while len(pairs) < 3 * L:
        i, j = rng.integers(0, L, 2)
        if abs(int(i) - int(j)) > 1:
            pairs.add((min(int(i), int(j)), max(int(i), int(j))))
    pairs = sorted(pairs)
    dist = {p: float(rng.uniform(4.5, 8.0)) for p in pairs}

    def make_ctx(ref):
        if ref is None:
            # blind: one sequence-independent value for every pair, on the same
            # scale as a radii sum, so only the alignment with truth differs
            mean_sum = 2 * float(np.mean(list(RAD.values())))
            room = {p: mean_sum for p in pairs}
        else:                                 # native or permuted identities
            room = {(i, j): RAD[ref[i]] + RAD[ref[j]] for (i, j) in pairs}
        return {'pairs': pairs, 'dist': dist, 'room': room}

    def score(seq, ctx):
        """Reward pairs whose radii sum matches the reference. With a native
        reference this is 'guess the native volume', which is the leak in its
        baldest form. Two-sided rather than one-sided, so there is a single
        optimum per pair instead of a free direction."""
        tot = 0.0
        for (i, j) in ctx['pairs']:
            d = ctx['dist'][(i, j)]
            dev = RAD[seq[i]] + RAD[seq[j]] - ctx['room'][(i, j)]
            tot -= (dev ** 2) / d
        return tot

    print('DEMONSTRATION: a score built to contain the leak\n')
    check(score, native, make_ctx, starts=5)
    print('\nA harness that reports no leak here would be broken. The permuted')
    print('row is the control: same reference magnitudes, wrong alignment.')


if __name__ == '__main__':
    _demo()
