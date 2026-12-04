"""A tiny search engine: analysis, positional inverted index, varint delta
compression, BM25 with top-k via a heap, phrase queries, and nDCG. Stdlib only."""
import math, re, heapq
from collections import defaultdict, Counter

STOP = {"the", "a", "an", "of", "and", "to", "in", "is", "for", "on", "with"}

def analyze(text):
    """lowercase -> tokenize -> drop stopwords -> crude suffix stemming"""
    out = []
    for t in re.findall(r"[a-z0-9]+", text.lower()):
        if t in STOP: continue
        for suf in ("ing", "es", "s"):
            if t.endswith(suf) and len(t) > len(suf) + 2:
                t = t[: -len(suf)]; break
        out.append(t)
    return out

class Index:
    def __init__(self):
        self.postings = defaultdict(list)   # term -> [(doc_id, [positions])], doc_ids ascending
        self.doc_len, self.docs = [], []

    def add(self, text):
        doc_id = len(self.docs); self.docs.append(text)
        toks = analyze(text); self.doc_len.append(len(toks))
        pos = defaultdict(list)
        for i, t in enumerate(toks): pos[t].append(i)
        for t, p in pos.items(): self.postings[t].append((doc_id, p))

    # --- BM25 (Lucene-style IDF, never negative) ---
    def bm25(self, query, k=3, k1=1.2, b=0.75):
        N = len(self.docs); avgdl = sum(self.doc_len) / N
        scores = Counter()
        for term in set(analyze(query)):
            plist = self.postings.get(term, [])
            if not plist: continue
            idf = math.log(1 + (N - len(plist) + 0.5) / (len(plist) + 0.5))
            for d, positions in plist:
                tf = len(positions)
                norm = tf + k1 * (1 - b + b * self.doc_len[d] / avgdl)
                scores[d] += idf * tf * (k1 + 1) / norm
        return heapq.nlargest(k, scores.items(), key=lambda x: x[1])   # O(n log k), not a full sort

    # --- phrase query: intersect postings, then check consecutive positions ---
    def phrase(self, text):
        terms = analyze(text)
        lists = [dict(self.postings.get(t, [])) for t in terms]
        if not lists or not all(lists): return []
        common = set(lists[0]).intersection(*lists[1:])
        hits = []
        for d in sorted(common):
            starts = set(lists[0][d])
            for i in range(1, len(terms)):
                starts &= {p - i for p in lists[i][d]}
            if starts: hits.append(d)
        return hits

# --- postings compression: delta-encode doc ids, then variable-byte encode ---
def vbyte(nums):
    out = bytearray()
    for n in nums:
        while n >= 128: out.append((n & 127) | 128); n >>= 7
        out.append(n)
    return bytes(out)

def unvbyte(data):
    nums, n, shift = [], 0, 0
    for byte in data:
        n |= (byte & 127) << shift
        if byte & 128: shift += 7
        else: nums.append(n); n, shift = 0, 0
    return nums

def ndcg(ranked, rel, k):
    dcg = sum((2 ** rel.get(d, 0) - 1) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg else 0.0

if __name__ == "__main__":
    idx = Index()
    for text in [
        "Kafka stores messages in partitioned logs",
        "The inverted index maps each term to a postings list",
        "BM25 ranks documents using term frequency and inverse document frequency",
        "Postings lists are compressed with delta encoding and variable byte codes",
        "Elasticsearch builds on Lucene segments and an inverted index",
        "Ranking documents with learning to rank uses click data",
    ]:
        idx.add(text)
    print("analyze:", analyze("Ranking the Postings lists"))
    for q in ["inverted index", "ranking documents"]:
        print(f"BM25 {q!r}:", [(d, round(s, 3)) for d, s in idx.bm25(q)])
    print("phrase 'inverted index':", idx.phrase("inverted index"))
    print("phrase 'index inverted':", idx.phrase("index inverted"))

    ids = [3, 7, 21, 150, 151, 100000, 100003]
    gaps = [ids[0]] + [b - a for a, b in zip(ids, ids[1:])]
    enc = vbyte(gaps)
    dec = unvbyte(enc); restored = [sum(dec[: i + 1]) for i in range(len(dec))]
    print(f"doc ids {ids} -> gaps {gaps} -> {len(enc)} bytes (vs {4 * len(ids)} as int32); roundtrip ok: {restored == ids}")

    ranked = [d for d, _ in idx.bm25("ranking documents", k=5)]
    print("nDCG@3:", round(ndcg(ranked, {5: 3, 2: 2}, 3), 3))
