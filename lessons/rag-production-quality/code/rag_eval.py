"""RAG retrieval at production quality, from scratch. Pure Python stdlib.
Run: python3 rag_eval.py
Corpus: a fictional SaaS company's help-centre docs, plus labelled queries.
1. Chunking: fixed-size vs fixed-size with overlap vs sentence-aware
2. Retrievers: BM25 (lexical), a toy dense encoder, hybrid via Reciprocal Rank Fusion
3. Reranking the top 20 with a toy cross-scorer
4. Metrics: recall@k, MRR, nDCG@5, per query type
The dense encoder (hashed character trigrams + a small synonym table) stands in for a learned
embedding model so the file runs anywhere; it reproduces the qualitative behaviour only.
"""
import math, re, collections

DOCS = {
 "billing-refunds": "Refund policy. Annual plans can be refunded within 30 days of purchase. Monthly plans are not refundable, but you can cancel any time and keep access until the end of the billing period. Refunds are returned to the original payment method within 5 to 10 business days.",
 "billing-invoices": "Invoices. Every charge generates an invoice that admins can download as PDF from Settings, Billing. To add a VAT or GST number, edit the billing profile before the next renewal; past invoices cannot be reissued with a tax ID.",
 "sso-saml": "Single sign-on. Enterprise workspaces can enable SAML 2.0 SSO with Okta, Azure AD or Google Workspace. Once SSO is enforced, password login is disabled for all members except the workspace owner, who keeps a break-glass password.",
 "api-rate-limits": "API rate limits. The REST API allows 600 requests per minute per workspace token. Exceeding the limit returns HTTP 429 with a Retry-After header. Bulk endpoints count as one request per 100 records.",
 "api-errors": "Error codes. ERR-4012 means the webhook signing secret does not match. ERR-5003 means an upstream timeout; retry with exponential backoff. ERR-4090 means a conflicting update; fetch the latest version and retry.",
 "data-export": "Exporting data. Admins can export all workspace data as CSV or JSON from Settings, Data. Exports over 2 GB are split into parts and the download link expires after 7 days.",
 "data-retention": "Data retention. Deleted projects stay in the trash for 30 days and can be restored by an admin. After 30 days they are permanently purged from primary storage, and from backups after a further 35 days.",
 "security-encryption": "Encryption. All data is encrypted in transit with TLS 1.2 or higher and at rest with AES-256. Enterprise customers can bring their own key managed in AWS KMS.",
 "seats-pricing": "Seats and pricing. The Team plan costs 12 dollars per seat per month billed annually or 15 billed monthly. Adding a seat mid-cycle is prorated; removing a seat takes effect at renewal.",
 "webhooks": "Webhooks. Each webhook delivery is signed with HMAC-SHA256 using the endpoint's signing secret in the X-Signature header. Failed deliveries are retried up to 8 times over 24 hours with backoff.",
 "mobile-offline": "Mobile offline mode. The iOS and Android apps cache the last 14 days of projects for offline viewing. Edits made offline sync automatically when the device reconnects; conflicting edits keep both versions.",
 "audit-log": "Audit log. Enterprise admins can view an audit log of sign-ins, permission changes and exports for the last 365 days, and stream it to a SIEM such as Splunk or Datadog.",
}

# (query, gold doc, type): keyword = exact identifiers; paraphrase = different words; multi = needs one fact
QUERIES = [
 ("ERR-4012", "api-errors", "keyword"),
 ("what does error 5003 mean", "api-errors", "keyword"),
 ("HTTP 429", "api-rate-limits", "keyword"),
 ("AES-256 at rest", "security-encryption", "keyword"),
 ("HMAC-SHA256 signature header", "webhooks", "keyword"),
 ("can I get my money back on a yearly subscription", "billing-refunds", "paraphrase"),
 ("how many calls can my integration make each minute", "api-rate-limits", "paraphrase"),
 ("log in with company identity provider", "sso-saml", "paraphrase"),
 ("recover a project I removed by mistake", "data-retention", "paraphrase"),
 ("download everything we have stored", "data-export", "paraphrase"),
 ("use the phone app without internet", "mobile-offline", "paraphrase"),
 ("who changed permissions last month", "audit-log", "paraphrase"),
 ("cost per user on the team tier", "seats-pricing", "paraphrase"),
 ("add tax number to bill", "billing-invoices", "paraphrase"),
 ("how long until a refund reaches my card", "billing-refunds", "multi"),
 ("how long does the export download link last", "data-export", "multi"),
 ("how many times is a failed webhook retried", "webhooks", "multi"),
 ("when are deleted projects removed from backups", "data-retention", "multi"),
]

SYN = {  # stands in for what a learned embedding knows; deliberately incomplete
 "money": "refund", "back": "refund", "yearly": "annual", "subscription": "plan", "calls": "requests",
 "minute": "minute", "integration": "api", "identity": "sso", "provider": "okta", "company": "enterprise",
 "removed": "deleted", "recover": "restored", "mistake": "trash", "everything": "all", "stored": "data",
 "download": "export", "app": "apps", "user": "seat", "tier": "plan", "bill": "invoice",
 "error": "err", "signature": "signed",
}
STOP = set("a an the is are be to of and or in on for with my we i can does do what how when who long until each by it at as from".split())

def toks(s): return [t for t in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", s.lower())]
def content(s): return [t for t in toks(s) if t not in STOP]
def stem(t): return t[:-1] if len(t) > 4 and t.endswith("s") else t

# ---------- 1. chunking ----------
def words_of(text): return text.split()
def chunk_fixed(text, size, overlap=0):
    w = words_of(text); step = size - overlap; out = []
    for i in range(0, max(1, len(w) - overlap), step):
        out.append(" ".join(w[i:i + size]))
        if i + size >= len(w): break
    return out
def chunk_sentences(text, max_words):
    sents = re.split(r"(?<=[.;])\s+", text); out, cur = [], []
    for s in sents:
        if cur and len(" ".join(cur + [s]).split()) > max_words: out.append(" ".join(cur)); cur = []
        cur.append(s)
    if cur: out.append(" ".join(cur))
    return out

def build(chunker):
    chunks = []
    for doc, text in DOCS.items():
        title = text.split(".")[0]
        for c in chunker(text):
            chunks.append((doc, c if c.startswith(title) else title + ". " + c))  # prepend title (contextual chunking)
    return chunks

# ---------- 2. retrievers ----------
class BM25:
    def __init__(self, texts, k1=1.2, b=0.75):
        self.docs = [[stem(t) for t in content(x)] for x in texts]
        self.N = len(texts); self.avg = sum(map(len, self.docs)) / self.N; self.k1, self.b = k1, b
        df = collections.Counter(t for d in self.docs for t in set(d))
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        self.tf = [collections.Counter(d) for d in self.docs]
    def scores(self, q):
        qt = [stem(t) for t in content(q)]; out = []
        for d, tf in zip(self.docs, self.tf):
            s = 0.0
            for t in qt:
                f = tf.get(t, 0)
                if f: s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
            out.append(s)
        return out

DIM = 512
def embed(text):
    v = [0.0] * DIM
    for t in content(text):
        t = stem(SYN.get(t, t))
        g = f"#{t}#"
        for i in range(len(g) - 2):
            v[hash_(g[i:i + 3]) % DIM] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]
def hash_(s):  # deterministic (Python's hash() is salted per process)
    h = 2166136261
    for ch in s: h = ((h ^ ord(ch)) * 16777619) & 0xFFFFFFFF
    return h

class Dense:
    def __init__(self, texts): self.E = [embed(t) for t in texts]
    def scores(self, q):
        e = embed(q); return [sum(a * b for a, b in zip(e, d)) for d in self.E]

def rank(scores): return sorted(range(len(scores)), key=lambda i: -scores[i])
def rrf(rankings, k=60):
    s = collections.defaultdict(float)
    for r in rankings:
        for pos, i in enumerate(r): s[i] += 1.0 / (k + pos + 1)
    return sorted(s, key=lambda i: -s[i])

# ---------- 3. reranker ----------
def rerank(q, cand, texts):
    qt = {stem(SYN.get(t, t)) for t in content(q)} | {stem(t) for t in content(q)}
    def score(i):
        ct = [stem(t) for t in content(texts[i])]; cs = set(ct)
        cover = sum(1 for t in qt if t in cs) / max(1, len(qt))
        pos = [j for j, t in enumerate(ct) if t in qt]
        prox = 1.0 / (1 + (max(pos) - min(pos))) if len(pos) > 1 else 0.0
        return cover + 0.5 * prox
    return sorted(cand, key=lambda i: -score(i))

# ---------- 4. metrics (doc-level: first chunk of the gold doc counts) ----------
def doc_ranking(chunk_rank, chunks):
    seen, out = set(), []
    for i in chunk_rank:
        d = chunks[i][0]
        if d not in seen: seen.add(d); out.append(d)
    return out
def metrics(ranked_docs, gold):
    pos = ranked_docs.index(gold) + 1 if gold in ranked_docs else 999
    return {"r1": pos <= 1, "r3": pos <= 3, "r5": pos <= 5, "mrr": 1 / pos if pos < 999 else 0.0,
            "ndcg5": 1 / math.log2(pos + 1) if pos <= 5 else 0.0}

def evaluate(chunks, method):
    texts = [c for _, c in chunks]; bm, de = BM25(texts), Dense(texts)
    agg = collections.defaultdict(lambda: collections.defaultdict(float)); cnt = collections.Counter()
    for q, gold, typ in QUERIES:
        rb, rd = rank(bm.scores(q)), rank(de.scores(q))
        r = {"bm25": rb, "dense": rd, "hybrid": rrf([rb, rd])}.get(method)
        if method == "hybrid+rerank": r = rerank(q, rrf([rb, rd])[:20], texts)
        m = metrics(doc_ranking(r, chunks), gold)
        for key in ("all", typ):
            cnt[key] += 1
            for k, v in m.items(): agg[key][k] += v
    return {k: {m: v / cnt[k] for m, v in d.items()} for k, d in agg.items()}

if __name__ == "__main__":
    print(f"Corpus: {len(DOCS)} docs, {sum(len(t.split()) for t in DOCS.values())} words; {len(QUERIES)} labelled queries "
          f"({sum(t=='keyword' for *_, t in QUERIES)} keyword, {sum(t=='paraphrase' for *_, t in QUERIES)} paraphrase, {sum(t=='multi' for *_, t in QUERIES)} specific-fact)")
    print()
    print("1. Chunking (hybrid retrieval, recall@1 / MRR)")
    for name, ch in [("fixed 20 words, no overlap", lambda t: chunk_fixed(t, 20)),
                     ("fixed 20 words, 5 overlap", lambda t: chunk_fixed(t, 20, 5)),
                     ("sentence-aware, max 30 words", lambda t: chunk_sentences(t, 30)),
                     ("whole document", lambda t: [t])]:
        chunks = build(ch); r = evaluate(chunks, "hybrid")["all"]
        print(f"   {name:30s} {len(chunks):3d} chunks   recall@1 {r['r1']:.2f}   MRR {r['mrr']:.3f}")
    print()
    chunks = build(lambda t: chunk_sentences(t, 30))
    print("2-3. Retrievers on sentence-aware chunks")
    print(f"   {'method':15s} {'R@1':>5s} {'R@3':>5s} {'R@5':>5s} {'MRR':>6s} {'nDCG@5':>7s}   R@1 keyword / paraphrase / fact")
    for meth in ("bm25", "dense", "hybrid", "hybrid+rerank"):
        r = evaluate(chunks, meth); a = r["all"]
        print(f"   {meth:15s} {a['r1']:5.2f} {a['r3']:5.2f} {a['r5']:5.2f} {a['mrr']:6.3f} {a['ndcg5']:7.3f}   "
              f"{r['keyword']['r1']:.2f} / {r['paraphrase']['r1']:.2f} / {r['multi']['r1']:.2f}")
    print()
    print("4. Failure probes")
    texts = [c for _, c in chunks]; bm, de = BM25(texts), Dense(texts)
    for q in ("ERR-4090", "my integration keeps getting throttled"):
        rb, rd = rank(bm.scores(q)), rank(de.scores(q))
        print(f"   {q!r}: bm25 top = {chunks[rb[0]][0]} (score {bm.scores(q)[rb[0]]:.2f}), dense top = {chunks[rd[0]][0]}")
    print("   RRF weights: rank 1 adds 1/61 = 0.0164, rank 10 adds 1/70 = 0.0143: fusion rewards agreement, not score scale")
