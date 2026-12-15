"""Binary search on the answer, monotonic stack and monotonic deque.

Each technique is checked against a brute-force version on random inputs,
then timed against it so you can see the complexity difference.
Pure standard library. Run: python3 bs_mono.py  (about 2 seconds)
"""
import random
import time
from collections import deque


# ---------- 1. Binary search on the answer ----------

def first_true(lo, hi, ok):
    """Smallest x in [lo, hi] with ok(x) True. ok must be monotone:
    False ... False True ... True. Returns hi + 1 if none."""
    while lo <= hi:
        mid = (lo + hi) // 2
        if ok(mid):
            hi = mid - 1
        else:
            lo = mid + 1
    return lo


def min_eating_speed(piles, h):
    """Koko: smallest integer speed k so all piles are eaten in <= h hours."""
    hours = lambda k: sum((p + k - 1) // k for p in piles)
    return first_true(1, max(piles), lambda k: hours(k) <= h)


def ship_within_days(weights, days):
    """Smallest ship capacity that ships the weights, in order, in <= days."""
    def ok(cap):
        need, load = 1, 0
        for w in weights:
            if load + w > cap:
                need, load = need + 1, 0
            load += w
        return need <= days
    return first_true(max(weights), sum(weights), ok)


def brute_ship(weights, days):
    cap = max(weights)
    while True:
        need, load = 1, 0
        for w in weights:
            if load + w > cap:
                need, load = need + 1, 0
            load += w
        if need <= days:
            return cap
        cap += 1


def sqrt_real(x, eps=1e-12):
    """Binary search on a real-valued answer: fixed iteration count."""
    lo, hi = 0.0, max(1.0, x)
    for _ in range(100):
        mid = (lo + hi) / 2
        if mid * mid >= x:
            hi = mid
        else:
            lo = mid
    return hi


# ---------- 2. Monotonic stack ----------

def next_greater(a):
    """For each i, index of the next element strictly greater, else -1."""
    res, st = [-1] * len(a), []          # st holds indices, values decreasing
    for i, x in enumerate(a):
        while st and a[st[-1]] < x:
            res[st.pop()] = i
        st.append(i)
    return res


def brute_next_greater(a):
    res = []
    for i in range(len(a)):
        j = next((j for j in range(i + 1, len(a)) if a[j] > a[i]), -1)
        res.append(j)
    return res


def largest_rectangle(h):
    """Largest rectangle in a histogram, O(n) with an increasing stack."""
    best, st = 0, []
    for i, x in enumerate(h + [0]):      # sentinel 0 flushes the stack
        start = i
        while st and st[-1][1] >= x:
            j, height = st.pop()
            best = max(best, height * (i - j))
            start = j
        st.append((start, x))
    return best


def brute_rectangle(h):
    best = 0
    for i in range(len(h)):
        m = h[i]
        for j in range(i, len(h)):
            m = min(m, h[j])
            best = max(best, m * (j - i + 1))
    return best


# ---------- 3. Monotonic deque ----------

def window_max(a, k):
    """Max of every length-k window, O(n): deque of indices, values decreasing."""
    dq, out = deque(), []
    for i, x in enumerate(a):
        while dq and a[dq[-1]] <= x:
            dq.pop()
        dq.append(i)
        if dq[0] <= i - k:
            dq.popleft()
        if i >= k - 1:
            out.append(a[dq[0]])
    return out


def brute_window_max(a, k):
    return [max(a[i:i + k]) for i in range(len(a) - k + 1)]


def timed(f, *args):
    t = time.perf_counter()
    f(*args)
    return (time.perf_counter() - t) * 1000


def main():
    rng = random.Random(42)

    print("1. Correctness: fast vs brute force on 2,000 random inputs each")
    checks = {"ship capacity": 0, "next greater": 0, "largest rectangle": 0, "window max": 0}
    for _ in range(2000):
        n = rng.randint(1, 30)
        a = [rng.randint(1, 50) for _ in range(n)]
        d = rng.randint(1, n)
        k = rng.randint(1, n)
        checks["ship capacity"] += ship_within_days(a, d) == brute_ship(a, d)
        checks["next greater"] += next_greater(a) == brute_next_greater(a)
        checks["largest rectangle"] += largest_rectangle(a) == brute_rectangle(a)
        checks["window max"] += window_max(a, k) == brute_window_max(a, k)
    for name, c in checks.items():
        print(f"   {name:<18} {c}/2000 match")

    print("\n2. Binary search on the answer")
    piles = [3, 6, 7, 11]
    print(f"   Koko piles={piles} h=8 -> speed {min_eating_speed(piles, 8)}")
    w = list(range(1, 11))
    print(f"   ship weights 1..10 in 5 days -> capacity {ship_within_days(w, 5)}")
    big = [rng.randint(1, 10**9) for _ in range(10**5)]
    probes = [0]
    def counting(k):
        probes[0] += 1
        return sum((p + k - 1) // k for p in big) <= 2 * 10**5
    t = time.perf_counter()
    k = first_true(1, max(big), counting)
    ms = (time.perf_counter() - t) * 1000
    print(f"   Koko n=100,000, answers up to 1e9: speed {k}, {probes[0]} feasibility checks, {ms:.0f} ms")
    print(f"   sqrt(2) by bisection, 100 iterations: {sqrt_real(2):.12f}")

    print("\n3. Time, fast vs brute force (ms)")
    for n in (1000, 4000):
        a = [rng.randint(1, 10**6) for _ in range(n)]
        print(f"   n={n:<5} next greater   O(n) {timed(next_greater, a):7.2f}   O(n^2) {timed(brute_next_greater, a):8.1f}")
        print(f"   n={n:<5} histogram      O(n) {timed(largest_rectangle, a):7.2f}   O(n^2) {timed(brute_rectangle, a):8.1f}")
        dec = sorted(a, reverse=True)
        print(f"   n={n:<5} next greater, decreasing input (brute worst case) O(n) {timed(next_greater, dec):5.2f}   O(n^2) {timed(brute_next_greater, dec):8.1f}")
        print(f"   n={n:<5} window max k=n/4 O(n) {timed(window_max, a, n // 4):5.2f}   O(nk) {timed(brute_window_max, a, n // 4):8.1f}")

    print("\n4. Amortised work: every index is pushed once and popped at most once")
    a = [rng.randint(1, 10**6) for _ in range(10**6)]
    pops, st = 0, []
    for i, x in enumerate(a):
        while st and a[st[-1]] < x:
            st.pop()
            pops += 1
        st.append(i)
    print(f"   n=1,000,000: pushes 1,000,000, pops {pops:,}, left on stack {len(st)}")


if __name__ == "__main__":
    main()
