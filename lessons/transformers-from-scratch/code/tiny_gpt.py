import numpy as np
rng = np.random.default_rng(0)
V, D, H, L, T = 50, 64, 4, 2, 10          # vocab, d_model, heads, layers, seq len
Dh = D // H

def init():
    p = {"wte": rng.normal(0, .02, (V, D))}
    for l in range(L):
        p[l] = dict(wqkv=rng.normal(0, .02, (D, 3*D)), wo=rng.normal(0, .02, (D, D)),
                    w1=rng.normal(0, .02, (D, 4*D)), w2=rng.normal(0, .02, (4*D, D)))
    return p

def rmsnorm(x): return x / np.sqrt((x**2).mean(-1, keepdims=True) + 1e-6)

def rope(x, pos):                          # x: (H, T, Dh), pos: (T,)
    half = Dh // 2
    freqs = 10000 ** (-np.arange(half) / half)
    ang = pos[:, None] * freqs[None, :]    # (T, half)
    cos, sin = np.cos(ang), np.sin(ang)
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1*cos - x2*sin, x1*sin + x2*cos], -1)

def softmax(z):
    z = z - z.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)

def block(x, w, pos, cache=None):
    T_new = x.shape[0]
    qkv = rmsnorm(x) @ w["wqkv"]                          # (T, 3D)
    q, k, v = [a.reshape(T_new, H, Dh).transpose(1, 0, 2) for a in np.split(qkv, 3, -1)]
    q, k = rope(q, pos), rope(k, pos)
    if cache is not None:                                  # append new K,V to the cache
        if "k" in cache:
            k = np.concatenate([cache["k"], k], 1); v = np.concatenate([cache["v"], v], 1)
        cache["k"], cache["v"] = k, v
    T_all = k.shape[1]
    s = q @ k.transpose(0, 2, 1) / np.sqrt(Dh)             # (H, T_new, T_all)
    # causal mask: query at absolute position pos[i] may see keys 0..pos[i]
    mask = np.arange(T_all)[None, :] > pos[:, None]
    s = np.where(mask[None], -np.inf, s)
    a = softmax(s) @ v                                     # (H, T_new, Dh)
    x = x + a.transpose(1, 0, 2).reshape(T_new, D) @ w["wo"]
    h = rmsnorm(x) @ w["w1"]
    return x + (h * (1 / (1 + np.exp(-h)))) @ w["w2"]      # SiLU MLP

def forward(p, ids, pos, caches=None):
    x = p["wte"][ids]
    for l in range(L):
        x = block(x, p[l], pos, None if caches is None else caches[l])
    return rmsnorm(x) @ p["wte"].T                         # tied output head

p = init()
ids = rng.integers(0, V, T)
full = forward(p, ids, np.arange(T))                       # one pass, no cache
caches = [dict() for _ in range(L)]
forward(p, ids[:6], np.arange(6), caches)                  # prefill 6 tokens
steps = [forward(p, ids[t:t+1], np.array([t]), caches) for t in range(6, T)]  # decode 1 at a time
inc = np.concatenate(steps)
print("max |full - cached| for last 4 positions:", np.abs(full[6:] - inc).max())
print("cache K shape per layer (heads, tokens, head_dim):", caches[0]["k"].shape)
