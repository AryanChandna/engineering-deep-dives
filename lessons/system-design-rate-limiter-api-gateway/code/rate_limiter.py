"""Rate limiting algorithms, compared on the same traffic with a simulated clock.
Run: python3 rate_limiter.py   (Python 3.9+, standard library only)
"""
import math, random
from collections import deque

# Every limiter answers allow(t) -> bool, where t is time in seconds.
# Policy for all: 10 requests per 1-second window (rate 10/s), burst 10.

class FixedWindow:
    def __init__(self, limit, window):
        self.limit, self.window = limit, window
        self.win_start, self.count = None, 0
    def allow(self, t):
        w = math.floor(t / self.window)
        if w != self.win_start:
            self.win_start, self.count = w, 0
        if self.count < self.limit:
            self.count += 1
            return True
        return False

class SlidingLog:
    """Exact, but stores one timestamp per accepted request: O(limit) memory per key."""
    def __init__(self, limit, window):
        self.limit, self.window, self.log = limit, window, deque()
    def allow(self, t):
        while self.log and self.log[0] <= t - self.window:
            self.log.popleft()
        if len(self.log) < self.limit:
            self.log.append(t)
            return True
        return False

class SlidingWindowCounter:
    """Two counters; weights the previous window by its overlap. O(1) memory, approximate."""
    def __init__(self, limit, window):
        self.limit, self.window = limit, window
        self.cur_w, self.cur, self.prev = None, 0, 0
    def allow(self, t):
        w = math.floor(t / self.window)
        if w != self.cur_w:
            self.prev = self.cur if self.cur_w is not None and w == self.cur_w + 1 else 0
            self.cur_w, self.cur = w, 0
        elapsed = (t / self.window) - w            # fraction of current window elapsed
        est = self.prev * (1 - elapsed) + self.cur
        if est < self.limit:
            self.cur += 1
            return True
        return False

class TokenBucket:
    """Capacity B tokens, refilled at r tokens/s. Allows bursts up to B, long-run rate r."""
    def __init__(self, rate, capacity):
        self.rate, self.cap = rate, capacity
        self.tokens, self.last = capacity, 0.0
    def allow(self, t, cost=1):
        self.tokens = min(self.cap, self.tokens + (t - self.last) * self.rate)  # lazy refill
        self.last = t
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False

class GCRA:
    """Generic cell rate algorithm: token bucket stored as ONE timestamp (TAT).
    Used by e.g. redis-cell and many gateways because state is a single number."""
    def __init__(self, rate, burst):
        self.T = 1.0 / rate                  # emission interval
        self.tau = self.T * (burst - 1)       # tolerance
        self.tat = 0.0                       # theoretical arrival time
    def allow(self, t):
        tat = max(self.tat, t)
        if tat - t <= self.tau:
            self.tat = tat + self.T
            return True
        return False

class LeakyBucketQueue:
    """Leaky bucket as a queue: requests wait and drain at a fixed rate (traffic shaping).
    Returns the delay a request would wait, or None if the queue is full."""
    def __init__(self, rate, queue_size):
        self.T, self.size = 1.0 / rate, queue_size
        self.next_free = 0.0
    def admit(self, t):
        start = max(t, self.next_free)
        if (start - t) / self.T >= self.size:
            return None
        self.next_free = start + self.T
        return start - t

def make_limiters():
    return {
        "fixed window": FixedWindow(10, 1.0),
        "sliding log": SlidingLog(10, 1.0),
        "sliding counter": SlidingWindowCounter(10, 1.0),
        "token bucket": TokenBucket(10, 10),
        "GCRA": GCRA(10, 10),
    }

def max_in_any_window(times, window=1.0):
    best, j = 0, 0
    for i in range(len(times)):
        while times[i] - times[j] >= window:
            j += 1
        best = max(best, i - j + 1)
    return best

if __name__ == "__main__":
    print("Policy: 10 requests/second, burst 10\n")

    print("== 1. Boundary burst: 10 requests at t=0.99s and 10 more at t=1.01s ==")
    burst = [0.99] * 10 + [1.01] * 10
    for name, lim in make_limiters().items():
        acc = [t for t in burst if lim.allow(t)]
        print(f"  {name:16s} accepted {len(acc):2d}/20, max in any 1s window = {max_in_any_window(acc)}")

    print("\n== 2. Steady overload: 30 req/s Poisson for 60 s ==")
    random.seed(42)
    t, arrivals = 0.0, []
    while t < 60:
        t += random.expovariate(30)
        arrivals.append(t)
    for name, lim in make_limiters().items():
        acc = [a for a in arrivals if lim.allow(a)]
        print(f"  {name:16s} accepted {len(acc):4d}/{len(arrivals)} = {len(acc)/60:5.2f}/s, "
              f"worst 1s window = {max_in_any_window(acc)}")

    print("\n== 3. Leaky bucket as a queue (shaping): 20 requests arrive at once ==")
    lb = LeakyBucketQueue(rate=10, queue_size=12)
    res = [lb.admit(0.0) for _ in range(20)]
    ok = [d for d in res if d is not None]
    print(f"  queued {len(ok)}, rejected {res.count(None)}, added latency 0 .. {max(ok)*1000:.0f} ms")

    print("\n== 4. Distributed: 4 gateway nodes, global limit 100/s, uneven traffic ==")
    # Strategy A: each node enforces limit/N locally. Strategy B: shared counter (exact).
    share = [0.70, 0.10, 0.10, 0.10]            # one hot node gets 70% of traffic
    offered = 200                                # req/s total, for 10 s
    local_limit = 100 / 4
    a_ok = sum(min(offered * s, local_limit) for s in share)
    print(f"  A) local limit/N: admits {a_ok:.0f}/s of a 100/s budget (hot node throttled at 25/s)")
    print(f"  B) shared Redis counter: admits 100/s, costs 1 network round trip per request")
    # Strategy C: local buckets that sync to a central store every S seconds (eventual).
    for sync in (0.1, 1.0):
        overshoot = 4 * 100 * sync  # worst case: every node spends the full budget before seeing others
        print(f"  C) sync every {sync:>3}s: worst-case overshoot up to ~{overshoot:.0f} extra requests per sync")

    print("\n== 5. Memory per key at 1,000,000 active keys ==")
    for name, bytes_ in [("sliding log (limit 100, 8B ts)", 100 * 8),
                         ("sliding counter (2 counters + window)", 24),
                         ("token bucket (tokens + last)", 16),
                         ("GCRA (one timestamp)", 8)]:
        print(f"  {name:40s} ~{bytes_ * 1_000_000 / 1e6:6.0f} MB raw (before Redis overhead)")
