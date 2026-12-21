"""Backpropagation and optimizers from first principles. Pure Python stdlib.
Run: python3 backprop.py
1. A reverse-mode autodiff engine (scalar Value graph, topological backward pass)
2. Gradient check against central finite differences
3. Train the same small MLP on two-moons with SGD, SGD+momentum, Adam
4. Learning-rate schedule: linear warmup + cosine decay
5. Initialization: activation std through a 20-layer tanh / ReLU net
"""
import math, random

# ---------- 1. reverse-mode autodiff ----------
class Value:
    __slots__ = ("data", "grad", "_prev", "_back")
    def __init__(self, data, prev=()):
        self.data, self.grad, self._prev, self._back = data, 0.0, prev, None
    def __add__(self, o):
        o = o if isinstance(o, Value) else Value(o)
        out = Value(self.data + o.data, (self, o))
        def back():
            self.grad += out.grad; o.grad += out.grad
        out._back = back; return out
    def __mul__(self, o):
        o = o if isinstance(o, Value) else Value(o)
        out = Value(self.data * o.data, (self, o))
        def back():
            self.grad += o.data * out.grad; o.grad += self.data * out.grad
        out._back = back; return out
    def tanh(self):
        t = math.tanh(self.data); out = Value(t, (self,))
        def back(): self.grad += (1 - t * t) * out.grad
        out._back = back; return out
    def relu(self):
        out = Value(max(0.0, self.data), (self,))
        def back(): self.grad += (self.data > 0) * out.grad
        out._back = back; return out
    def log(self):
        out = Value(math.log(self.data), (self,))
        def back(): self.grad += out.grad / self.data
        out._back = back; return out
    def exp(self):
        e = math.exp(self.data); out = Value(e, (self,))
        def back(): self.grad += e * out.grad
        out._back = back; return out
    def __neg__(self): return self * -1
    def __sub__(self, o): return self + (-o if isinstance(o, Value) else -o)
    __radd__ = __add__; __rmul__ = __mul__
    def backward(self):
        order, seen = [], set()
        def visit(v):
            if id(v) not in seen:
                seen.add(id(v))
                for p in v._prev: visit(p)
                order.append(v)
        visit(self)
        self.grad = 1.0
        for v in reversed(order):
            if v._back: v._back()

def sigmoid_bce(logit, y):
    # numerically stable: log(1+e^z) - y*z, written with Values for z in a sane range
    return (Value(1.0) + logit.exp()).log() - logit * y

# ---------- model ----------
class MLP:
    def __init__(self, sizes, rng):
        self.layers = []
        for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
            s = math.sqrt(1.0 / a)                      # Xavier-ish for tanh
            W = [[Value(rng.gauss(0, s)) for _ in range(a)] for _ in range(b)]
            bias = [Value(0.0) for _ in range(b)]
            self.layers.append((W, bias))
    def params(self):
        return [p for W, b in self.layers for row in W for p in row] + [p for _, b in self.layers for p in b]
    def __call__(self, x):
        h = [Value(v) for v in x]
        for li, (W, b) in enumerate(self.layers):
            z = [sum((w * xi for w, xi in zip(row, h)), bi) for row, bi in zip(W, b)]
            h = z if li == len(self.layers) - 1 else [v.tanh() for v in z]
        return h[0]

def moons(n, rng, noise=0.15):
    pts = []
    for i in range(n):
        t = math.pi * rng.random()
        if i % 2 == 0: x, y, c = math.cos(t), math.sin(t), 0
        else: x, y, c = 1 - math.cos(t), 0.5 - math.sin(t), 1
        pts.append(((x + rng.gauss(0, noise) - 0.5, y + rng.gauss(0, noise) - 0.25), c))
    return pts

# ---------- 2. gradient check ----------
def grad_check():
    rng = random.Random(1)
    m = MLP([2, 4, 1], rng)
    x, y = (0.3, -0.7), 1
    loss = sigmoid_bce(m(x), y); loss.backward()
    ps = m.params(); worst = 0.0; eps = 1e-6
    for p in ps:
        old = p.data
        p.data = old + eps; lp = sigmoid_bce(m(x), y).data
        p.data = old - eps; lm = sigmoid_bce(m(x), y).data
        p.data = old
        num = (lp - lm) / (2 * eps)
        rel = abs(num - p.grad) / max(1e-12, abs(num) + abs(p.grad))
        worst = max(worst, rel)
    return len(ps), worst

# ---------- 3. optimizers ----------
class SGD:
    def __init__(self, ps, lr, momentum=0.0):
        self.ps, self.lr, self.mu = ps, lr, momentum; self.v = [0.0] * len(ps)
    def step(self, lr):
        for i, p in enumerate(self.ps):
            self.v[i] = self.mu * self.v[i] + p.grad
            p.data -= lr * self.v[i]

class Adam:
    def __init__(self, ps, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.ps, self.lr, self.b1, self.b2, self.eps = ps, lr, b1, b2, eps
        self.m = [0.0] * len(ps); self.s = [0.0] * len(ps); self.t = 0
    def step(self, lr):
        self.t += 1
        for i, p in enumerate(self.ps):
            g = p.grad
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.s[i] = self.b2 * self.s[i] + (1 - self.b2) * g * g
            mh = self.m[i] / (1 - self.b1 ** self.t); sh = self.s[i] / (1 - self.b2 ** self.t)
            p.data -= lr * mh / (math.sqrt(sh) + self.eps)

def schedule(step, total, base, warmup):
    if step < warmup: return base * (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * prog))

def train(opt_name, lr, steps=150, batch=16, sched=False, seed=0):
    rng = random.Random(seed)
    data = moons(200, random.Random(42))
    m = MLP([2, 12, 12, 1], rng); ps = m.params()
    opt = Adam(ps, lr) if opt_name == "adam" else SGD(ps, lr, 0.9 if opt_name == "momentum" else 0.0)
    curve = []
    for s in range(steps):
        b = rng.sample(data, batch)
        for p in ps: p.grad = 0.0
        loss = sum((sigmoid_bce(m(x), y) for x, y in b), Value(0.0)) * (1.0 / batch)
        loss.backward()
        opt.step(schedule(s, steps, lr, 15) if sched else lr)
        if s % 30 == 29 or s == steps - 1: curve.append(loss.data)
    acc = sum((m(x).data > 0) == (y == 1) for x, y in data) / len(data)
    full = sum(sigmoid_bce(m(x), y).data for x, y in data) / len(data)
    return curve, full, acc

# ---------- 5. initialization ----------
def init_study(depth=20, width=100, act="tanh", scale="xavier", seed=3):
    rng = random.Random(seed)
    h = [rng.gauss(0, 1) for _ in range(width)]
    stds = []
    for _ in range(depth):
        s = {"small": 0.01, "xavier": math.sqrt(1 / width), "he": math.sqrt(2 / width), "big": 1.0}[scale]
        z = [sum(rng.gauss(0, s) * v for v in h) for _ in range(width)]
        h = [math.tanh(v) for v in z] if act == "tanh" else [max(0.0, v) for v in z]
        stds.append(math.sqrt(sum(v * v for v in h) / width))
    return stds

if __name__ == "__main__":
    print("1-2. Autodiff gradient check (MLP 2-4-1, central differences, eps=1e-6)")
    n, worst = grad_check()
    print(f"   {n} parameters, worst relative error {worst:.2e}  ({'PASS' if worst < 1e-6 else 'FAIL'})")
    print()
    print("3. Two-moons, MLP 2-12-12-1 tanh, 150 steps, batch 16 (loss at steps 30/60/90/120/150)")
    for name, lr in [("sgd", 0.1), ("sgd", 1.0), ("momentum", 0.1), ("adam", 0.01), ("adam", 0.5)]:
        curve, full, acc = train(name, lr)
        print(f"   {name:9s} lr={lr:<5} " + " ".join(f"{c:.3f}" for c in curve) + f"   full-data loss {full:.3f}  accuracy {acc*100:.1f}%")
    print()
    print("4. Adam lr=0.03 constant vs warmup(15)+cosine")
    for sc in (False, True):
        curve, full, acc = train("adam", 0.03, sched=sc)
        print(f"   {'warmup+cosine' if sc else 'constant':14s} " + " ".join(f"{c:.3f}" for c in curve) + f"   full-data loss {full:.3f}  accuracy {acc*100:.1f}%")
    print("   schedule samples (base 0.03, 150 steps): " + ", ".join(f"step {s}: {schedule(s,150,0.03,15):.4f}" for s in (0, 7, 14, 50, 100, 149)))
    print()
    print("5. Activation std after layers 1/5/10/20 (width 100, unit-Gaussian input)")
    for act, sc in [("tanh", "small"), ("tanh", "xavier"), ("tanh", "big"), ("relu", "xavier"), ("relu", "he")]:
        s = init_study(act=act, scale=sc)
        print(f"   {act:4s} {sc:7s} " + "  ".join(f"{s[i]:.3g}" for i in (0, 4, 9, 19)))
