"""Two tools staff engineers actually use: Monte Carlo project estimation from
three-point estimates, and SLO error-budget / burn-rate maths. Stdlib only."""
import random, statistics

# ---------- 1) Estimation: three-point estimates -> a probability distribution ----------
TASKS = [  # (task, optimistic, most likely, pessimistic) in engineer-days
    ("API design + review",        2, 3, 6),
    ("Data model + migrations",    3, 5, 10),
    ("Core service logic",         5, 8, 16),
    ("Third-party integration",    3, 5, 15),   # long tail: someone else's API
    ("Load testing + fixes",       2, 4, 9),
    ("Rollout, dashboards, docs",  2, 3, 5),
]

def pert(o, m, p):                       # classic PERT mean
    return (o + 4 * m + p) / 6

def sample(o, m, p):                     # triangular distribution is a simple, honest stand-in
    return random.triangular(o, p, m)

def simulate(tasks, runs=20_000, seed=42, interrupt_tax=0.2):
    random.seed(seed)
    totals = []
    for _ in range(runs):
        t = sum(sample(o, m, p) for _, o, m, p in tasks)
        totals.append(t * (1 + interrupt_tax))   # meetings, on-call, reviews: work is never 100% focus
    totals.sort()
    pct = lambda q: totals[int(q * (runs - 1))]
    return pct(0.5), pct(0.8), pct(0.95), totals

naive = sum(m for _, o, m, p in TASKS)
pert_sum = sum(pert(o, m, p) for _, o, m, p in TASKS)
p50, p80, p95, _ = simulate(TASKS)
print(f"Sum of 'most likely' estimates: {naive:.0f} days  <- what people usually promise")
print(f"Sum of PERT means:              {pert_sum:.1f} days")
print(f"Monte Carlo (+20% interrupts):  P50 {p50:.1f} | P80 {p80:.1f} | P95 {p95:.1f} days")
print(f"Chance of hitting the naive {naive}-day promise: "
      f"{sum(t <= naive for t in simulate(TASKS)[3]) / 20_000:.1%}")

# ---------- 2) SLOs: error budget and multi-window burn-rate alerts ----------
def error_budget_minutes(slo, days=30):
    return (1 - slo) * days * 24 * 60

for slo in (0.99, 0.999, 0.9999):
    print(f"SLO {slo:.2%}: error budget {error_budget_minutes(slo):7.1f} min per 30 days")

def burn_rate(bad_ratio, slo):
    """How many times faster than 'exactly exhaust the budget in the window' we're burning."""
    return round(bad_ratio / (1 - slo), 6)       # round away float noise (0.006/0.001 = 5.9999...)

slo = 0.999
for errors_pct in (0.1, 0.6, 1.44, 5.0):
    br = burn_rate(errors_pct / 100, slo)
    hours_left = 30 * 24 / br
    page = "PAGE" if br >= 14.4 else ("ticket" if br >= 6 else "ok")
    print(f"error rate {errors_pct:4.2f}% vs {slo:.1%} SLO -> burn rate {br:5.1f}x, "
          f"budget gone in {hours_left:6.1f} h -> {page}")
