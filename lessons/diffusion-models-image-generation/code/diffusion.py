"""diffusion.py - DDPM, DDIM and classifier-free guidance on a 2D toy dataset.

Standard library only. Instead of training a network, it uses the *exact*
denoiser for a Gaussian-mixture dataset. That is precisely the function a
perfectly trained epsilon-prediction network would learn, so every sampler
here behaves like the real thing with a flawless model, and you can see the
effect of the sampler, the number of steps and the guidance scale in isolation.

Run: python3 diffusion.py   (about 2 minutes; pure Python)
"""
import math
import random

random.seed(0)

# ---------------------------------------------------------------- data
# 8 tight Gaussian blobs on a ring of radius 4. Blobs 0-3 (right half) are
# class "A", blobs 4-7 (left half) are class "B".
K, R, S = 8, 4.0, 0.25
ANG = [2 * math.pi * (k + 0.5) / K - math.pi / 2 for k in range(K)]
MU = [(R * math.cos(a), R * math.sin(a)) for a in ANG]
CLASS = ["A" if mx > 0 else "B" for mx, _ in MU]


def sample_data(n):
    out = []
    for _ in range(n):
        k = random.randrange(K)
        out.append((MU[k][0] + S * random.gauss(0, 1), MU[k][1] + S * random.gauss(0, 1)))
    return out


# ---------------------------------------------------------------- schedules
T = 1000


def linear_schedule(T=T, b0=1e-4, b1=0.02):
    betas = [b0 + (b1 - b0) * t / (T - 1) for t in range(T)]
    ab, p = [], 1.0
    for b in betas:
        p *= 1 - b
        ab.append(p)
    return betas, ab


def cosine_alpha_bar(T=T, s=0.008):
    f = lambda t: math.cos((t / T + s) / (1 + s) * math.pi / 2) ** 2
    return [f(t + 1) / f(0) for t in range(T)]


BETAS, AB = linear_schedule()


# ---------------------------------------------------------------- exact denoiser
def eps_hat(x, ab, comps):
    """Exact E[noise | x_t] when x_0 is drawn from the mixture restricted to `comps`.

    Given component k, x_t ~ N(sqrt(ab)*mu_k, (ab*S^2 + 1 - ab) I), so the posterior
    over components is a softmax, and E[x_0 | x_t, k] is a linear shrinkage.
    """
    a = math.sqrt(ab)
    var = ab * S * S + (1 - ab)
    logs = []
    for k in comps:
        dx, dy = x[0] - a * MU[k][0], x[1] - a * MU[k][1]
        logs.append(-(dx * dx + dy * dy) / (2 * var))
    m = max(logs)
    w = [math.exp(l - m) for l in logs]
    z = sum(w)
    g = a * S * S / var  # shrinkage gain toward the data
    x0x = x0y = 0.0
    for wk, k in zip(w, comps):
        x0x += wk / z * (MU[k][0] + g * (x[0] - a * MU[k][0]))
        x0y += wk / z * (MU[k][1] + g * (x[1] - a * MU[k][1]))
    s1 = math.sqrt(1 - ab)
    return ((x[0] - a * x0x) / s1, (x[1] - a * x0y) / s1)


ALL = list(range(K))
COND = {"A": [k for k in ALL if CLASS[k] == "A"], "B": [k for k in ALL if CLASS[k] == "B"]}


def guided_eps(x, ab, label, w):
    """Classifier-free guidance: eps = eps_uncond + w * (eps_cond - eps_uncond)."""
    eu = eps_hat(x, ab, ALL)
    if label is None or w == 0:
        return eu
    ec = eps_hat(x, ab, COND[label])
    return (eu[0] + w * (ec[0] - eu[0]), eu[1] + w * (ec[1] - eu[1]))


# ---------------------------------------------------------------- samplers
def ddpm(n, label=None, w=0.0):
    xs = [(random.gauss(0, 1), random.gauss(0, 1)) for _ in range(n)]
    for t in reversed(range(T)):
        b, ab = BETAS[t], AB[t]
        c = b / math.sqrt(1 - ab)
        new = []
        for x in xs:
            e = guided_eps(x, ab, label, w)
            mx = (x[0] - c * e[0]) / math.sqrt(1 - b)
            my = (x[1] - c * e[1]) / math.sqrt(1 - b)
            sd = math.sqrt(b) if t > 0 else 0.0
            new.append((mx + sd * random.gauss(0, 1), my + sd * random.gauss(0, 1)))
        xs = new
    return xs


def ddim(n, steps, label=None, w=0.0):
    ts = [round(i * (T - 1) / (steps - 1)) for i in range(steps)][::-1]
    xs = [(random.gauss(0, 1), random.gauss(0, 1)) for _ in range(n)]
    for i, t in enumerate(ts):
        ab = AB[t]
        ab_prev = AB[ts[i + 1]] if i + 1 < len(ts) else 1.0
        new = []
        for x in xs:
            e = guided_eps(x, ab, label, w)
            x0 = ((x[0] - math.sqrt(1 - ab) * e[0]) / math.sqrt(ab),
                  (x[1] - math.sqrt(1 - ab) * e[1]) / math.sqrt(ab))
            new.append((math.sqrt(ab_prev) * x0[0] + math.sqrt(1 - ab_prev) * e[0],
                        math.sqrt(ab_prev) * x0[1] + math.sqrt(1 - ab_prev) * e[1]))
        xs = new
    return xs


# ---------------------------------------------------------------- metrics
def nearest(p):
    d = [math.hypot(p[0] - m[0], p[1] - m[1]) for m in MU]
    k = min(range(K), key=d.__getitem__)
    return k, d[k]


def report(name, xs, label=None):
    near = [nearest(p) for p in xs]
    on = sum(1 for _, d in near if d < 3 * S) / len(xs)
    counts = [0] * K
    for k, _ in near:
        counts[k] += 1
    covered = sum(1 for c in counts if c >= 0.02 * len(xs))
    mean_d = sum(d for _, d in near) / len(xs)
    extra = ""
    if label:
        pure = sum(1 for k, _ in near if CLASS[k] == label) / len(xs)
        extra = f"  class-{label} purity {pure:6.1%}"
    print(f"   {name:<26} on-mode {on:6.1%}  modes covered {covered}/8  mean dist {mean_d:4.2f}{extra}")


def main():
    print("1. Forward process: closed form q(x_t | x_0) vs noising step by step")
    x0 = sample_data(4000)
    for t in (99, 499, 999):
        iter_xs = []
        for p in x0[:1000]:
            x = list(p)
            for s in range(t + 1):
                b = BETAS[s]
                x = [math.sqrt(1 - b) * x[0] + math.sqrt(b) * random.gauss(0, 1),
                     math.sqrt(1 - b) * x[1] + math.sqrt(b) * random.gauss(0, 1)]
            iter_xs.append(x)
        a = math.sqrt(AB[t])
        closed = [(a * p[0] + math.sqrt(1 - AB[t]) * random.gauss(0, 1)) for p in x0]
        v_iter = sum(x[0] ** 2 for x in iter_xs) / len(iter_xs)
        v_closed = sum(c * c for c in closed) / len(closed)
        print(f"   t={t + 1:4d}  alpha_bar={AB[t]:.5f}  SNR={AB[t] / (1 - AB[t]):9.4f}"
              f"  E[x^2] closed {v_closed:5.2f} vs iterated {v_iter:5.2f}")

    print("\n2. Schedules: how much signal is left (alpha_bar) at each fraction of T")
    cos = cosine_alpha_bar()
    for f in (0.1, 0.25, 0.5, 0.75, 0.9):
        t = int(f * T) - 1
        print(f"   t/T={f:4.2f}  linear {AB[t]:.4f}   cosine {cos[t]:.4f}")

    print("\n3. Samplers with a perfect denoiser (1000 samples each)")
    report("data (reference)", sample_data(1000))
    report("noise x_T (no denoising)", [(random.gauss(0, 1), random.gauss(0, 1)) for _ in range(1000)])
    report("DDPM, 1000 steps", ddpm(1000))
    for steps in (50, 10, 4, 2):
        report(f"DDIM, {steps} steps", ddim(1000, steps))

    print("\n4. Classifier-free guidance, class A, DDIM 50 steps")
    for w in (0.0, 1.0, 3.0, 7.0):
        report(f"guidance w={w:<4}", ddim(1000, 50, "A", w), "A")


if __name__ == "__main__":
    main()
