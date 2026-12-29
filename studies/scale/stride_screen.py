"""Check one proposed nanochat history decoder. Python 3.10+. No training.

No arguments prints the forward product model. --self-test and --target
require NumPy. --target reads a numerical .npy array of shape (groups,4,width).
Each row is the desired correction before final RMSNorm, i.e. baseline input
to final RMSNorm minus the frozen candidate's local bypass. Each group is
one complete anchor block. Never combine rows from different checkpoints.
"""
import argparse
from math import floor
from fractions import Fraction


def counts(d, rank, n=512):
    """Full windows, aspect 64 rounded up, equal query and KV heads, stride 4."""
    if min(d, rank, n) < 1:
        raise ValueError("Use positive dimensions")
    w, m, u = 128 * ((64*d+127)//128), (n+3)//4, d//2
    b = n*w*(32768 + d*(12*w + n+1))
    c = n*w*(32768 + 16 + (d-u)*(12*w+n+1)) + m*w*(10*rank + u*(12*w+m+1))
    return w, b, c


def budget(baseline_total, setup, per_update, saving):
    """Return None when even setup cannot fit. Use like units, decimal strings OK."""
    b, h, c, f = [Fraction(str(x)) for x in (baseline_total, setup, per_update, saving)]
    if b <= 0 or c <= 0 or h < 0 or not 0 <= f < 1:
        raise ValueError("Require B>0, H>=0, C>0, 0<=saving<1")
    left = b*(1-f)-h
    return None if left < 0 else floor(left/c)


def tails(target, ranks):
    """Numerical lower bounds in exact-arithmetic theory, with floating-point error."""
    import numpy as np
    x = np.asarray(target)
    if x.ndim != 3 or x.shape[1] != 4 or min(x.shape) == 0:
        raise ValueError("Expected [complete anchor groups, 4, width]")
    if x.dtype.kind not in "fiu" or not np.all(np.isfinite(x)):
        raise ValueError("Need finite real data")
    if not ranks or any(r < 1 for r in ranks):
        raise ValueError("Positive rank(s) needed")
    x = x.astype(np.float64)
    # Common scaling avoids extreme magnitudes and cancels in the ratios.
    scale = np.abs(x).max()
    if scale:
        x /= scale
    width = x.shape[2]
    means = x.mean(axis=1, keepdims=True)

    def energy(rows):
        return np.linalg.svd(rows.reshape(-1, width), compute_uv=False)**2

    all_e = energy(x)
    mean_e = 4 * energy(means)  # each mean occurs four times
    dev_e = energy(x-means)
    total = float(all_e.sum())
    result = {}
    for r in ranks:
        a = float(all_e[9*r:].sum())
        m = float(mean_e[9*r:].sum())
        v = float(dev_e[8*r:].sum())
        result[r] = dict(
            whole_fraction=a/total if total else 0.,
            split_fraction=(m+v)/total if total else 0.,
            bound=max(a, m+v)/total if total else 0.,
            within_fraction=v/float(dev_e.sum()) if dev_e.sum() else None,
            within_can_test=bool(min(width, 3*len(x)) > 8*r))
    return result


def calibration():
    """Construct residual targets feasible for r=48. Only tests the decoder."""
    import numpy as np
    # Four rows, orthonormal columns whose group means are zero.
    q = np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]], dtype=float)/2
    h = np.repeat(np.eye(48), 3, axis=0)
    slopes = np.zeros((144,4,8))
    for k in range(48):
        for j, cells in enumerate((slice(0,3), slice(3,6), slice(6,8))):
            slopes[3*k+j, :, cells] = q[:, :cells.stop-cells.start]
    # The j-th slope routes anchor coordinate k to output 8*k+j.
    return (h[:,None,:,None] * slopes[:,:,None,:]).reshape(144,4,384)


def test():
    import numpy as np
    assert counts(4, 32)[1] == 6174539776
    for d in [4, 6, 12, 24]:
        for r in [32, 48, 96, 192]:
            for n in [1, 3, 4, 5, 512]:
                w, b, c = counts(d, r, n)
                def layer(positions):
                    return 12*w*w*positions + sum(2*w*(i+1) for i in range(positions))
                m = len(range(0, n, 4))
                head = 32768*n*w
                assert b == head+d*layer(n)
                assert c == head+(d-d//2)*layer(n)+(d//2)*layer(m)+10*r*w*m+16*n*w
    assert budget(1000, 0, "0.9", ".10") == 1000
    assert budget(1000, 901, 1, ".10") is None
    assert budget(1000, 900, 1, ".10") == 0
    assert budget(1000, 10, 2, ".10") == 445
    # Randomly generated legal corrections must leave only roundoff in the tail.
    rng = np.random.default_rng(108)
    for r, w, groups in [(2, 32, 30), (32, 384, 128)]:
        phi = rng.normal(size=(groups,4,9))
        phi[:, :, 0] = 1.
        h = rng.normal(size=(groups,r))
        coef = rng.normal(size=(9,w,r))
        out = np.einsum('gtj,jwr,gr->gtw', phi, coef, h, optimize=True)
        assert tails(out, [r])[r]['bound'] < 1e-25
    # Nine orthogonal directions, zero group means. Rank 9r alone misses
    # this case, while 8r rules out a perfect reconstruction at r=1.
    target = np.zeros((9,4,9))
    target[:,0] = np.eye(9)
    target[:,1] = -np.eye(9)
    s = tails(target, [1,2])
    assert s[1]['whole_fraction'] == 0 and abs(s[1]['bound']-1/9) < 1e-12
    assert s[2]['bound'] == 0
    assert tails(0*target, [1])[1]['bound'] == 0
    cal = tails(calibration(), [32,48])
    assert abs(cal[32]["bound"] - 1/3) < 1e-12 and cal[48]["bound"] == 0
    print("Known 384-wide synthetic example, minimum squared error fraction:", cal)
    print("PASS: product counts, budgets, legal corrections, known rank obstruction, zero case")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--calibration', action='store_true', help='run synthetic width-384 example')
    parser.add_argument('--target', help='pre-normalization correction tensor (.npy)')
    parser.add_argument('--rank', type=int, nargs='+', default=[32,48,96])
    parser.add_argument('--length', type=int, default=512)
    parser.add_argument('--budget', nargs=4, metavar=('BASE_TOTAL','CAND_FIXED','CAND_STEP','SAVING'),
                        help='Use the same time units for all three times and a fraction for saving')
    args = parser.parse_args()
    if args.self_test:
        test()
    if args.budget:
        try:
            bmax = budget(*args.budget)
        except (ValueError, ZeroDivisionError) as e:
            parser.error(str(e))
        print("Maximum updates to match quality:", bmax if bmax is not None else "setup exceeds budget")
    if args.target and args.calibration:
        parser.error("use just one of --target or --calibration")
    if args.target or args.calibration:
        import numpy as np
        x = calibration() if args.calibration else np.load(args.target, allow_pickle=False)
        report = tails(x, args.rank)
        print("Squared error floors for fixed pre-norm correction only (numerical estimates)")
        for r, row in report.items():
            print(f"rank {r}: {row}")
    if not any((args.budget, args.target, args.calibration, args.self_test)):
        if args.length < 1:
            parser.error("positive length needed")
        print(f"Forward products only, {args.length} tokens, full causal windows, stride 4")
        print("depth width rank  within cap  cut (%)  max updates for 10% less work per 1000 baseline")
        for d in [4, 6, 8, 12, 24]:
            w = counts(d, 32)[0]
            for r in sorted({32, w//8}):
                _, b, c = counts(d, r, args.length)
                print(f"{d:5} {w:5} {r:4} {min(8*r,w):11} {100*(1-c/b):8.3f} {budget(1000*b,0,c,'.10'):15}")


if __name__ == "__main__":
    main()
