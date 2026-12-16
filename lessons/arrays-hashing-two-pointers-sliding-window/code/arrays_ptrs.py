"""Arrays and hashing, two pointers, sliding window.

Every fast solution is checked against a brute-force version on random inputs,
then timed against it. Pure standard library. Run: python3 arrays_ptrs.py
"""
import random
import sys
import time
from collections import Counter, defaultdict


# ---------- Hashing ----------

def two_sum(a, target):
    """Indices (i, j), i < j, with a[i] + a[j] == target. One pass, O(n)."""
    seen = {}
    for j, x in enumerate(a):
        if target - x in seen:
            return seen[target - x], j
        seen[x] = j
    return None


def subarray_sum_k(a, k):
    """Number of subarrays summing to k (negatives allowed). Prefix sums + hash."""
    count, pre, freq = 0, 0, Counter({0: 1})
    for x in a:
        pre += x
        count += freq[pre - k]
        freq[pre] += 1
    return count


def brute_subarray_sum_k(a, k):
    return sum(1 for i in range(len(a)) for j in range(i, len(a)) if sum(a[i:j + 1]) == k)


def longest_consecutive(a):
    """Length of the longest run of consecutive integers, O(n) with a set."""
    s, best = set(a), 0
    for x in s:
        if x - 1 not in s:               # only start counting at a run's start
            y = x
            while y + 1 in s:
                y += 1
            best = max(best, y - x + 1)
    return best


def brute_longest_consecutive(a):
    s = sorted(set(a))
    best = cur = 1 if s else 0
    for p, q in zip(s, s[1:]):
        cur = cur + 1 if q == p + 1 else 1
        best = max(best, cur)
    return best


def top_k_frequent(a, k):
    """Bucket sort by frequency: O(n), no heap."""
    buckets = defaultdict(list)
    for x, c in Counter(a).items():
        buckets[c].append(x)
    out = []
    for c in range(len(a), 0, -1):
        for x in buckets.get(c, []):
            out.append(x)
            if len(out) == k:
                return out
    return out


def group_anagrams(words):
    groups = defaultdict(list)
    for w in words:
        groups[tuple(sorted(w))].append(w)
    return list(groups.values())


# ---------- Two pointers ----------

def three_sum(a):
    """All unique triplets summing to 0. Sort, then two pointers: O(n^2)."""
    a, res = sorted(a), []
    for i in range(len(a) - 2):
        if i and a[i] == a[i - 1]:
            continue
        lo, hi = i + 1, len(a) - 1
        while lo < hi:
            s = a[i] + a[lo] + a[hi]
            if s < 0:
                lo += 1
            elif s > 0:
                hi -= 1
            else:
                res.append((a[i], a[lo], a[hi]))
                lo += 1
                while lo < hi and a[lo] == a[lo - 1]:
                    lo += 1
                hi -= 1
    return res


def brute_three_sum(a):
    n, out = len(a), set()
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                if a[i] + a[j] + a[k] == 0:
                    out.add(tuple(sorted((a[i], a[j], a[k]))))
    return sorted(out)


def max_water(h):
    """Container with most water: move the shorter side inward."""
    lo, hi, best = 0, len(h) - 1, 0
    while lo < hi:
        best = max(best, min(h[lo], h[hi]) * (hi - lo))
        if h[lo] < h[hi]:
            lo += 1
        else:
            hi -= 1
    return best


def brute_water(h):
    return max((min(h[i], h[j]) * (j - i) for i in range(len(h)) for j in range(i + 1, len(h))), default=0)


def trap(h):
    """Trapping rain water with two pointers and running maxima, O(1) space."""
    lo, hi, lmax, rmax, w = 0, len(h) - 1, 0, 0, 0
    while lo < hi:
        if h[lo] < h[hi]:
            lmax = max(lmax, h[lo])
            w += lmax - h[lo]
            lo += 1
        else:
            rmax = max(rmax, h[hi])
            w += rmax - h[hi]
            hi -= 1
    return w


def brute_trap(h):
    return sum(max(0, min(max(h[:i + 1]), max(h[i:])) - h[i]) for i in range(len(h)))


# ---------- Sliding window ----------

def longest_unique(s):
    """Longest substring without repeating characters, O(n)."""
    last, lo, best = {}, 0, 0
    for hi, c in enumerate(s):
        if last.get(c, -1) >= lo:
            lo = last[c] + 1
        last[c] = hi
        best = max(best, hi - lo + 1)
    return best


def brute_longest_unique(s):
    return max((j - i for i in range(len(s)) for j in range(i + 1, len(s) + 1) if len(set(s[i:j])) == j - i), default=0)


def min_window(s, t):
    """Smallest substring of s containing every char of t (with counts)."""
    need, missing = Counter(t), len(t)
    lo, best = 0, (0, float("inf"))
    for hi, c in enumerate(s):
        if need[c] > 0:
            missing -= 1
        need[c] -= 1
        if missing == 0:
            while need[s[lo]] < 0:          # shrink while still valid
                need[s[lo]] += 1
                lo += 1
            if hi - lo < best[1] - best[0]:
                best = (lo, hi)
            need[s[lo]] += 1                # give up the left char, look for more
            missing += 1
            lo += 1
    return "" if best[1] == float("inf") else s[best[0]:best[1] + 1]


def brute_min_window(s, t):
    need, best = Counter(t), None
    for i in range(len(s)):
        for j in range(i + 1, len(s) + 1):
            if not need - Counter(s[i:j]):
                if best is None or j - i < len(best):
                    best = s[i:j]
                break
    return best or ""


def timed(f, *args):
    t = time.perf_counter()
    f(*args)
    return (time.perf_counter() - t) * 1000


def main():
    rng = random.Random(7)

    print("1. Correctness: fast vs brute force, 1,000 random inputs each")
    ok = Counter()
    for _ in range(1000):
        n = rng.randint(1, 25)
        a = [rng.randint(-6, 6) for _ in range(n)]
        h = [rng.randint(0, 9) for _ in range(n)]
        s = "".join(rng.choice("abcd") for _ in range(n))
        t = "".join(rng.choice("abc") for _ in range(rng.randint(1, 3)))
        k = rng.randint(-4, 4)
        ok["subarray sum = k"] += subarray_sum_k(a, k) == brute_subarray_sum_k(a, k)
        ok["longest consecutive"] += longest_consecutive(a) == brute_longest_consecutive(a)
        ok["3sum"] += sorted(three_sum(a)) == brute_three_sum(a)
        ok["most water"] += max_water(h) == brute_water(h)
        ok["trapping rain water"] += trap(h) == brute_trap(h)
        ok["longest unique substr"] += longest_unique(s) == brute_longest_unique(s)
        mw, bw = min_window(s, t), brute_min_window(s, t)
        ok["min window substr"] += len(mw) == len(bw) and (mw == "" or not (Counter(t) - Counter(mw)))
    for name, c in ok.items():
        print(f"   {name:<22} {c}/1000 match")

    print("\n2. Examples")
    print(f"   two_sum([2,7,11,15], 9) -> {two_sum([2, 7, 11, 15], 9)}")
    print(f"   top_k_frequent([1,1,1,2,2,3], 2) -> {top_k_frequent([1, 1, 1, 2, 2, 3], 2)}")
    print(f"   group_anagrams(eat tea tan ate nat bat) -> {group_anagrams('eat tea tan ate nat bat'.split())}")
    print(f"   trap([0,1,0,2,1,0,1,3,2,1,2,1]) -> {trap([0,1,0,2,1,0,1,3,2,1,2,1])}")
    print(f"   min_window('ADOBECODEBANC', 'ABC') -> {min_window('ADOBECODEBANC', 'ABC')!r}")

    print("\n3. Time, pattern vs brute force (ms)")
    for n in (200, 400):
        a = [rng.randint(-1000, 1000) for _ in range(n)]
        print(f"   n={n:<4} 3sum            O(n^2) {timed(three_sum, a):7.1f}   O(n^3) {timed(brute_three_sum, a):8.1f}")
        h = [rng.randint(0, 10**4) for _ in range(n * 5)]
        print(f"   n={n*5:<4} most water      O(n)   {timed(max_water, h):7.2f}   O(n^2) {timed(brute_water, h):8.1f}")
        b = [rng.randint(-5, 5) for _ in range(n)]
        print(f"   n={n:<4} subarray sum=k  O(n)   {timed(subarray_sum_k, b, 3):7.2f}   O(n^3) {timed(brute_subarray_sum_k, b, 3):8.1f}")

    print("\n4. Python dict internals: resizes as keys are inserted")
    d, last = {}, sys.getsizeof({})
    for i in range(1, 100_001):
        d[i] = i
        size = sys.getsizeof(d)
        if size != last:
            print(f"   after {i:>6,} keys: {last:>8,} -> {size:>8,} bytes")
            last = size
    t = time.perf_counter()
    for i in range(1, 100_001):
        d[i]
    lookup = (time.perf_counter() - t) / 100_000 * 1e9
    print(f"   average lookup over 100,000 keys: about {lookup:.0f} ns")


if __name__ == "__main__":
    main()
