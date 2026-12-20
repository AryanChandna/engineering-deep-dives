"""LLM inference serving, from first principles.

KV-cache arithmetic, the memory-bandwidth roofline for decoding, static vs
continuous batching, contiguous vs paged KV allocation, speculative decoding,
and int8/int4 weight quantization. Pure standard library; every simulation is
seeded so the numbers are reproducible. Run: python3 llm_serving.py (a few seconds)
"""
import math
import random
import statistics

GIB = 1024 ** 3

# Public architecture numbers (Meta Llama 3 model cards / configs)
MODELS = {
    "Llama-3-8B":  dict(params=8.03e9, layers=32, kv_heads=8, head_dim=128),
    "Llama-3-70B": dict(params=70.6e9, layers=80, kv_heads=8, head_dim=128),
}


def kv_bytes_per_token(m, dtype_bytes=2):
    # K and V, per layer, per KV head, per head dim
    return 2 * m["layers"] * m["kv_heads"] * m["head_dim"] * dtype_bytes


def section1():
    print("1. KV cache size (fp16)")
    for name, m in MODELS.items():
        per_tok = kv_bytes_per_token(m)
        mha = per_tok * 4 if name.endswith("8B") else per_tok * 8   # 32 or 64 query heads without GQA
        print(f"   {name:<12} {per_tok / 1024:6.0f} KiB/token   8k context: {per_tok * 8192 / GIB:5.2f} GiB per sequence"
              f"   (without GQA: {mha / 1024:5.0f} KiB/token)")


def section2():
    print("\n2. Decode roofline: every token must stream all weights from HBM")
    gpus = {"A100 80GB": 2.0e12, "H100 SXM": 3.35e12}
    for name, m in MODELS.items():
        for bits, label in ((16, "fp16"), (8, "int8"), (4, "int4")):
            wbytes = m["params"] * bits / 8
            row = "   ".join(f"{g} {bw / wbytes:6.0f} tok/s" for g, bw in gpus.items())
            print(f"   {name:<12} {label}: weights {wbytes / GIB:6.1f} GiB   batch-1 ceiling  {row}")
    m = MODELS["Llama-3-8B"]
    w, kv = m["params"] * 2, kv_bytes_per_token(m)
    print("   Llama-3-8B fp16 on H100, 1k-token contexts: bytes read per step = weights + batch x KV")
    for b in (1, 8, 32, 128):
        step = (w + b * 1024 * kv) / 3.35e12
        print(f"     batch {b:>3}: {step * 1e3:5.1f} ms/step -> {b / step:7.0f} tok/s total, {1 / step:4.0f} tok/s per user")


def simulate_batching(policy, reqs, max_batch=32, base_ms=12.0, per_seq_ms=0.25):
    """Decode-step cost = base + per_seq * batch (memory-bound). Returns throughput and latency."""
    queue, active, t, done, lat = list(reqs), [], 0.0, 0, []
    queue.sort(key=lambda r: r["arrive"])
    while queue or active:
        if policy == "continuous" or not active:
            while queue and len(active) < max_batch and queue[0]["arrive"] <= t:
                active.append(dict(queue.pop(0)))
        if not active:
            t = queue[0]["arrive"]
            continue
        t += base_ms + per_seq_ms * len(active)
        for r in active:
            r["left"] -= 1
        for r in [r for r in active if r["left"] == 0]:
            lat.append(t - r["arrive"])
            done += r["out"]
        if policy == "continuous":
            active = [r for r in active if r["left"] > 0]
        elif all(r["left"] <= 0 for r in active):          # static: wait for the longest
            active = []
        else:
            for r in active:
                r["left"] = max(r["left"], 0) if r["left"] > 0 else -10**9  # finished slots stay idle
    return done / (t / 1000), statistics.mean(lat), sorted(lat)[int(0.99 * len(lat))]


def section3():
    print("\n3. Static vs continuous batching (1,000 requests, output 20-1,000 tokens)")
    rng = random.Random(1)
    reqs, t = [], 0.0
    for _ in range(1000):
        t += rng.expovariate(1 / 40)               # one request every 40 ms on average
        out = int(min(1000, 20 + rng.expovariate(1 / 180)))
        reqs.append(dict(arrive=t, out=out, left=out))
    for policy in ("static", "continuous"):
        thr, mean, p99 = simulate_batching(policy, reqs)
        print(f"   {policy:<11} {thr:7.0f} tok/s   mean latency {mean / 1000:6.1f} s   p99 {p99 / 1000:6.1f} s")


def section4():
    print("\n4. KV memory: reserve max length per request vs paged 16-token blocks")
    m = MODELS["Llama-3-8B"]
    budget = 40 * GIB                                  # KV space left on an 80 GB GPU after weights
    per_tok = kv_bytes_per_token(m)
    rng = random.Random(2)
    lengths = [min(8192, int(200 + rng.expovariate(1 / 700))) for _ in range(5000)]
    used = sum(lengths) / len(lengths)
    contiguous = budget // (8192 * per_tok)
    block = 16
    paged_tokens = sum(math.ceil(n / block) * block for n in lengths) / len(lengths)
    paged = budget // (paged_tokens * per_tok)
    print(f"   mean sequence {used:.0f} tokens, max allowed 8,192")
    print(f"   contiguous max-length reservation: {contiguous:4.0f} concurrent sequences, {used / 8192 * 100:4.1f}% of reserved KV memory holds tokens")
    print(f"   paged, 16-token blocks:            {paged:4.0f} concurrent sequences, {used / paged_tokens * 100:4.1f}% utilisation (waste only in each last block)")


def section5():
    print("\n5. Speculative decoding: draft k tokens, verify in one target pass")
    rng = random.Random(3)
    for alpha in (0.6, 0.8, 0.9):
        for k in (2, 4, 8):
            theory = (1 - alpha ** (k + 1)) / (1 - alpha)
            sims = []
            for _ in range(20000):
                n = 0
                while n < k and rng.random() < alpha:
                    n += 1
                sims.append(n + 1)                      # accepted drafts + 1 token from the target
            emp = statistics.mean(sims)
            c = 0.05                                    # draft step costs 5% of a target step
            speed = emp / (1 + k * c)
            print(f"   accept {alpha:.1f}, k={k}: {emp:4.2f} tokens per target pass (theory {theory:4.2f}), speedup about {speed:4.2f}x")


def quantize(row, bits):
    qmax = 2 ** (bits - 1) - 1
    scale = max(abs(x) for x in row) / qmax or 1.0
    return [max(-qmax - 1, min(qmax, round(x / scale))) * scale for x in row]


def quantize_grouped(row, bits, g=128):
    out = []
    for i in range(0, len(row), g):
        out += quantize(row[i:i + g], bits)
    return out


def section6():
    print("\n6. Weight quantization: symmetric int8 / int4, 256x1024 layer")
    rng = random.Random(4)
    rows, cols = 256, 1024
    W = [[rng.gauss(0, 0.02) for _ in range(cols)] for _ in range(rows)]
    for r in range(0, rows, 32):                        # a few outlier weights, as in real LLMs
        W[r][rng.randrange(cols)] = 0.6
    x = [rng.gauss(0, 1) for _ in range(cols)]
    ref = [sum(w * v for w, v in zip(row, x)) for row in W]
    for bits, grp in ((8, None), (4, None), (4, 128)):
        Q = [quantize(row, bits) if grp is None else quantize_grouped(row, bits, grp) for row in W]
        out = [sum(w * v for w, v in zip(row, x)) for row in Q]
        err = math.sqrt(sum((a - b) ** 2 for a, b in zip(ref, out)) / sum(a * a for a in ref))
        clean = [i for i in range(rows) if i % 32]
        err_clean = math.sqrt(sum((ref[i] - out[i]) ** 2 for i in clean) / sum(ref[i] ** 2 for i in clean))
        out_rows = [i for i in range(rows) if i % 32 == 0]
        err_out = math.sqrt(sum((ref[i] - out[i]) ** 2 for i in out_rows) / sum(ref[i] ** 2 for i in out_rows))
        label = f"int{bits}" + (f", groups of {grp}" if grp else ", one scale per row")
        print(f"   {label:<24} {bits / 16 * 100:3.0f}% of fp16 size, output relative error {err * 100:5.2f}%"
              f"  (rows without outliers {err_clean * 100:5.2f}%, rows with an outlier {err_out * 100:5.2f}%)")


if __name__ == "__main__":
    section1()
    section2()
    section3()
    section4()
    section5()
    section6()
