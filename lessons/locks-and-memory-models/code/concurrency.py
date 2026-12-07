"""Races, locks, deadlocks and lock-free CAS in Python. Stdlib only."""
import sys, threading, time

# 1) A lost-update race: read-modify-write is not atomic, even with the GIL
sys.setswitchinterval(1e-6)                      # switch threads very often to expose the race
class Account:
    def __init__(self): self.balance, self.lock = 0, threading.Lock()
    def deposit_unsafe(self):
        b = self.balance                         # read
        time.sleep(0)                            # yield: any context switch here loses updates
        self.balance = b + 1                     # write (another thread may have written in between)
    def deposit_safe(self):
        with self.lock: self.balance += 1

def hammer(fn, n=4, each=5_000):
    acct = Account(); m = getattr(acct, fn)
    ts = [threading.Thread(target=lambda: [m() for _ in range(each)]) for _ in range(n)]
    [t.start() for t in ts]; [t.join() for t in ts]
    return acct.balance, n * each

print("unsafe deposits: %d of %d (lost updates)" % hammer("deposit_unsafe"))
print("locked deposits: %d of %d" % hammer("deposit_safe"))
sys.setswitchinterval(0.005)

# 2) Deadlock: two threads take the same two locks in opposite order
a, b = threading.Lock(), threading.Lock()
def transfer(first, second, name, out):
    with first:
        time.sleep(0.05)                          # widen the window
        if second.acquire(timeout=0.5):           # a timeout turns a hang into a detectable failure
            second.release(); out.append(f"{name}: ok")
        else:
            out.append(f"{name}: gave up waiting -> deadlock")
def run(order_fix):
    out = []
    pairs = [(a, b, "T1"), (a, b, "T2")] if order_fix else [(a, b, "T1"), (b, a, "T2")]
    ts = [threading.Thread(target=transfer, args=(*p, out)) for p in pairs]
    [t.start() for t in ts]; [t.join() for t in ts]
    return sorted(out)
print("opposite lock order:", run(False))
print("global lock order:  ", run(True))

# 3) Lock-free stack with compare-and-swap, and the ABA problem
class Ref:                                        # a cell with an atomic CAS (simulated with a lock)
    def __init__(self, v): self.v, self._l = v, threading.Lock()
    def get(self): return self.v
    def cas(self, expected, new):
        with self._l:
            if self.v is expected: self.v = new; return True
            return False
class Node:
    def __init__(self, val, nxt): self.val, self.next = val, nxt
class Stack:                                      # Treiber stack: retry loop around CAS on the head
    def __init__(self): self.head = Ref(None)
    def push(self, v):
        while True:
            h = self.head.get()
            if self.head.cas(h, Node(v, h)): return
    def pop(self, pause=None):
        while True:
            h = self.head.get()
            if h is None: return None
            nxt = h.next
            if pause: pause()                     # simulate being descheduled between read and CAS
            if self.head.cas(h, nxt): return h.val

s = Stack()
for v in "CBA": s.push(v)                         # stack: A -> B -> C
nodeA = s.head.get()
def interloper():                                 # another thread pops A and B, then pushes A's node back
    s.head.cas(nodeA, nodeA.next)                 # pop A
    nodeB = s.head.get(); s.head.cas(nodeB, nodeB.next)   # pop B (now freed / reused elsewhere)
    nodeA.next = s.head.get(); s.head.cas(s.head.get(), nodeA)  # push the same node A again
popped = s.pop(pause=interloper)
rest = []
n = s.head.get()
while n: rest.append(n.val); n = n.next
print(f"ABA: popped {popped!r}, stack now {rest} (B was already removed, but the stale CAS succeeded)")
