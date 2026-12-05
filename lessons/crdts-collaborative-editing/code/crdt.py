"""CRDTs from scratch: state-based counters and sets, plus an operation-based
sequence CRDT (RGA) for collaborative text. Stdlib only. Run it: every replica
converges no matter the delivery order."""
import random, itertools

# ---------- State-based CRDTs: merge must be commutative, associative, idempotent ----------
class GCounter:                       # grow-only counter: one slot per replica, merge = element-wise max
    def __init__(self, rid): self.rid, self.p = rid, {}
    def inc(self, n=1): self.p[self.rid] = self.p.get(self.rid, 0) + n
    def value(self): return sum(self.p.values())
    def merge(self, o):
        for r, v in o.p.items(): self.p[r] = max(self.p.get(r, 0), v)

class PNCounter:                      # increments and decrements = two G-Counters
    def __init__(self, rid): self.P, self.N = GCounter(rid), GCounter(rid)
    def inc(self, n=1): self.P.inc(n)
    def dec(self, n=1): self.N.inc(n)
    def value(self): return self.P.value() - self.N.value()
    def merge(self, o): self.P.merge(o.P); self.N.merge(o.N)

class ORSet:                          # observed-remove set: add wins over a concurrent remove
    def __init__(self, rid): self.rid, self.adds, self.removes, self.n = rid, set(), set(), 0
    def add(self, x):
        self.n += 1; self.adds.add((x, (self.rid, self.n)))          # unique tag per add
    def remove(self, x):                                              # remove only the tags we have observed
        self.removes |= {(e, t) for e, t in self.adds if e == x}
    def value(self): return {e for e, t in self.adds - self.removes}
    def merge(self, o): self.adds |= o.adds; self.removes |= o.removes

# ---------- Operation-based sequence CRDT: RGA (Replicated Growable Array) ----------
class RGA:
    """Each character has a unique id (counter, replica). An insert says 'put me after id X'.
    Siblings inserted after the same id are ordered by descending id, so every replica
    makes the same choice. Deletes leave tombstones so later inserts can still anchor."""
    HEAD = (0, "")
    def __init__(self, rid):
        self.rid, self.clock = rid, 0
        self.after = {self.HEAD: []}          # id -> child ids inserted directly after it
        self.char, self.dead = {}, set()
        self.pending = []                     # ops whose anchor hasn't arrived yet (causal buffer)

    def _visible_ids(self):
        out, stack = [], list(reversed(self.after[self.HEAD]))
        while stack:                          # pre-order walk; children kept sorted newest-first
            i = stack.pop(); out.append(i)
            stack.extend(reversed(self.after[i]))
        return [i for i in out if i not in self.dead]

    def text(self): return "".join(self.char[i] for i in self._visible_ids())

    def insert(self, pos, ch):                # local op -> returns the op to broadcast
        ids = self._visible_ids()
        ref = self.HEAD if pos == 0 else ids[pos - 1]
        self.clock += 1
        op = ("ins", (self.clock, self.rid), ref, ch)
        self.apply(op); return op

    def delete(self, pos):
        op = ("del", self._visible_ids()[pos]); self.apply(op); return op

    def apply(self, op):
        if op[0] == "ins":
            _, oid, ref, ch = op
            if oid in self.char: return                      # idempotent
            if ref not in self.after: self.pending.append(op); return
            self.clock = max(self.clock, oid[0])             # Lamport clock keeps new ids larger
            self.char[oid], self.after[oid] = ch, []
            sib = self.after[ref]; sib.append(oid); sib.sort(reverse=True)
        else:
            if op[1] not in self.char: self.pending.append(op); return
            self.dead.add(op[1])
        ready, self.pending = self.pending, []
        for p in ready: self.apply(p)                        # retry anything now unblocked

def demo():
    # Counters and sets: merge in any order, any number of times
    a, b = PNCounter("a"), PNCounter("b")
    a.inc(5); b.inc(3); b.dec(1); a.merge(b); b.merge(a); a.merge(b)
    print("PN-Counter:", a.value(), b.value())
    s1, s2 = ORSet("1"), ORSet("2")
    s1.add("milk"); s2.merge(s1); s2.remove("milk"); s1.add("milk")   # concurrent re-add
    s1.merge(s2); s2.merge(s1)
    print("OR-Set (add wins):", s1.value(), s2.value())

    # Two users edit "cat" concurrently while offline
    base = RGA("base"); ops0 = [base.insert(i, c) for i, c in enumerate("cat")]
    alice, bob = RGA("alice"), RGA("bob")
    for r in (alice, bob):
        for op in ops0: r.apply(op)
    ops_a = [alice.insert(0, "T"), alice.delete(1)]           # "Tat"... alice turns c->T
    ops_b = [bob.insert(3, "s"), bob.insert(1, "h")]          # "chats"
    print("alice local:", alice.text(), "| bob local:", bob.text())
    for op in ops_b: alice.apply(op)
    for op in reversed(ops_a): bob.apply(op)                  # deliberately out of order: buffered
    print("after sync:", alice.text(), "|", bob.text())

    # Fuzz: 3 replicas, random concurrent edits, shuffled delivery -> must converge
    random.seed(7); worst = 0
    for trial in range(200):
        reps = [RGA(f"r{i}") for i in range(3)]; log = []
        for _ in range(30):
            r = random.choice(reps)
            if r.text() and random.random() < 0.3: log.append(r.delete(random.randrange(len(r.text()))))
            else: log.append(r.insert(random.randint(0, len(r.text())), random.choice("abcde")))
        for r in reps:
            shuffled = log[:]; random.shuffle(shuffled)
            for op in shuffled: r.apply(op)
        assert len({r.text() for r in reps}) == 1, "diverged!"
        worst = max(worst, len(reps[0].char) - len(reps[0].text()))
    print("fuzz: 200 trials x 3 replicas converged; max tombstones kept:", worst)

if __name__ == "__main__":
    demo()
