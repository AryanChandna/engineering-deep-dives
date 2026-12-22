# Engineering Deep Dives

One topic, one page, enough depth to answer any interview question on it from junior to staff level.

Each lesson is a single self-contained HTML page with:

1. **Mental model**: why the topic exists and the first-principles picture
2. **Deep mechanics**: internals, diagrams and real numbers
3. **Trade-offs and failure modes** seen in production
4. **Runnable code** you can execute and modify (in each lesson's `code/` folder)
5. **Interview gauntlet**: 15-20 questions from junior to staff, answers hidden until you open them
6. **Common traps**: the wrong answers interviewers listen for
7. **Self-quiz** (scored in the page) and hands-on exercises
8. **Further reading**: the canonical papers, docs and posts

## Read online

Browse the lessons at **https://aryanchandna.github.io/engineering-deep-dives/**, or open any `lessons/<topic>/index.html` locally in a browser.

## Lessons

| # | Topic | Area | Code |
|---|---|---|---|
| 1 | [Transformers from scratch](lessons/transformers-from-scratch/index.html): attention, RoPE, the KV cache, why decoding is memory-bound | AI/ML systems | [`tiny_gpt.py`](lessons/transformers-from-scratch/code/tiny_gpt.py) (NumPy) |
| 2 | [Designing a payments system](lessons/payments-system-design/index.html): ledgers, double-entry, idempotency, state machines, reconciliation | System design | [`ledger.py`](lessons/payments-system-design/code/ledger.py) (stdlib) |
| 3 | [How search engines work](lessons/search-engines/index.html): inverted indexes, BM25, top-k with WAND, Lucene segments, learning to rank, hybrid retrieval | Search and retrieval | [`search_engine.py`](lessons/search-engines/code/search_engine.py) (stdlib) |
| 4 | [CRDTs and collaborative editing](lessons/crdts-collaborative-editing/index.html): OT vs CRDTs, counters, OR-Sets, sequence CRDTs (RGA, YATA, Fugue), clocks, tombstones, how Google Docs and Figma do it | Distributed systems | [`crdt.py`](lessons/crdts-collaborative-editing/code/crdt.py) (stdlib) |
| 5 | [Event loops, libuv and the GIL](lessons/event-loops-and-the-gil/index.html): Node's event loop phases, microtasks, the libuv thread pool, the Python GIL, asyncio internals, free-threaded Python | Runtimes and concurrency | [`event_loop_order.js`](lessons/event-loops-and-the-gil/code/event_loop_order.js), [`gil_asyncio.py`](lessons/event-loops-and-the-gil/code/gil_asyncio.py) |
| 6 | [Locks, deadlocks, lock-free code and memory models](lessons/locks-and-memory-models/index.html): races, mutexes, condition variables, Coffman conditions, CAS and ABA, acquire/release, x86-TSO vs ARM | Concurrency | [`concurrency.py`](lessons/locks-and-memory-models/code/concurrency.py), [`store_buffer.c`](lessons/locks-and-memory-models/code/store_buffer.c) |
| 7 | [Engineering leadership: estimation, design docs, incidents and influence](lessons/engineering-leadership/index.html): Monte Carlo estimates, design docs and ADRs, incident command, blameless postmortems, SLOs and burn rates, influencing without authority | Leadership | [`leadership_tools.py`](lessons/engineering-leadership/code/leadership_tools.py) (stdlib) |
| 8 | [Graphs I: BFS, DFS, topological sort, cycle detection and union-find](lessons/dsa-graphs-1-traversal-union-find/index.html): BFS layers and variants, DFS colours and edge types, Kahn vs DFS topo sort, every cycle-detection case, union-find with path compression, SCCs, pattern map | DSA | [`graphs.py`](lessons/dsa-graphs-1-traversal-union-find/code/graphs.py) (stdlib) |
| 9 | [Design a rate limiter and API gateway](lessons/system-design-rate-limiter-api-gateway/index.html): fixed and sliding windows, token bucket, leaky bucket, GCRA, distributed limiting with Redis, gateway architecture, capacity maths, failure modes | System design | [`rate_limiter.py`](lessons/system-design-rate-limiter-api-gateway/code/rate_limiter.py) (stdlib) |
| 10 | [CPU performance: caches, branches, SIMD and false sharing](lessons/cpu-performance-caches-branches-simd-false-sharing/index.html): memory hierarchy, cache lines and associativity, TLBs, MESI, out-of-order execution, branch prediction, SIMD and auto-vectorization, false sharing, perf and top-down profiling | Systems | [`cpu_perf.c`](lessons/cpu-performance-caches-branches-simd-false-sharing/code/cpu_perf.c) (C, pthreads) |
| 11 | [Diffusion models and image generation, end to end](lessons/diffusion-models-image-generation/index.html): forward process and schedules, noise prediction and score matching, DDPM vs DDIM vs ODE solvers, U-Net and DiT, latent diffusion, classifier-free guidance, ControlNet and LoRA, flow matching and distillation | AI/ML | [`diffusion.py`](lessons/diffusion-models-image-generation/code/diffusion.py) (stdlib) |
| 12 | [Binary search on the answer, monotonic stacks and queues](lessons/binary-search-monotonic-stack-queue/index.html): the first-true template, feasibility predicates, next greater/smaller, largest rectangle, sliding window max, deque-optimised DP, amortised analysis | DSA | [`bs_mono.py`](lessons/binary-search-monotonic-stack-queue/code/bs_mono.py) (stdlib) |
| 13 | [Arrays and hashing, two pointers, sliding window](lessons/arrays-hashing-two-pointers-sliding-window/index.html): hash table internals and hash flooding, prefix sums with a hash map, opposite-end and fast/slow pointers, variable and fixed windows, the at-most-K trick, 25 classic problems mapped | DSA | [`arrays_ptrs.py`](lessons/arrays-hashing-two-pointers-sliding-window/code/arrays_ptrs.py) (stdlib) |
| 14 | [WebAssembly, V8 and the JavaScript runtime model](lessons/v8-webassembly-javascript-runtime/index.html): event loop tasks and microtasks, Node phases and nextTick, Ignition/Sparkplug/Maglev/TurboFan, hidden classes and inline caches, elements kinds, Orinoco GC, Wasm binary format and linear memory | Runtimes | [`v8_wasm.ts`](lessons/v8-webassembly-javascript-runtime/code/v8_wasm.ts) (Node 22.6+) |
| 15 | [LLM inference serving](lessons/llm-inference-serving/index.html): prefill vs decode, KV cache sizing and GQA, the bandwidth roofline, continuous batching, PagedAttention, prefix caching, speculative decoding, int8/int4/FP8 quantization, parallelism | AI/ML | [`llm_serving.py`](lessons/llm-inference-serving/code/llm_serving.py) (stdlib) |
| 16 | [Backpropagation and optimizers](lessons/backpropagation-optimizers/index.html): reverse-mode autodiff, backward cost and memory, SGD, momentum, Adam/AdamW, warmup and cosine schedules, Xavier/He initialisation | AI/ML | [`backprop.py`](lessons/backpropagation-optimizers/code/backprop.py) (stdlib) |
| 17 | [RAG at production quality](lessons/rag-production-quality/index.html): ingestion, chunking, BM25 vs dense, hybrid search with RRF, reranking, citations, retrieval and faithfulness evals, failure modes | AI/ML | [`rag_eval.py`](lessons/rag-production-quality/code/rag_eval.py) (stdlib) |

New lessons are added regularly. See [ROADMAP.md](ROADMAP.md) for what's coming.

## Running the code

```bash
pip install numpy                                   # only needed for the transformers lesson
python3 lessons/transformers-from-scratch/code/tiny_gpt.py
python3 lessons/payments-system-design/code/ledger.py
python3 lessons/search-engines/code/search_engine.py
python3 lessons/crdts-collaborative-editing/code/crdt.py
node lessons/event-loops-and-the-gil/code/event_loop_order.js
python3 lessons/event-loops-and-the-gil/code/gil_asyncio.py
python3 lessons/locks-and-memory-models/code/concurrency.py
cc -O2 -pthread lessons/locks-and-memory-models/code/store_buffer.c -o sb && ./sb
python3 lessons/engineering-leadership/code/leadership_tools.py
python3 lessons/dsa-graphs-1-traversal-union-find/code/graphs.py
python3 lessons/system-design-rate-limiter-api-gateway/code/rate_limiter.py
cc -O2 -pthread lessons/cpu-performance-caches-branches-simd-false-sharing/code/cpu_perf.c -o cpu_perf && ./cpu_perf
python3 lessons/diffusion-models-image-generation/code/diffusion.py
python3 lessons/binary-search-monotonic-stack-queue/code/bs_mono.py
python3 lessons/arrays-hashing-two-pointers-sliding-window/code/arrays_ptrs.py
node --allow-natives-syntax --experimental-strip-types lessons/v8-webassembly-javascript-runtime/code/v8_wasm.ts
python3 lessons/llm-inference-serving/code/llm_serving.py
python3 lessons/backpropagation-optimizers/code/backprop.py
python3 lessons/rag-production-quality/code/rag_eval.py
```

## Contributing

Found an error, a better explanation or a missing interview question? Open an issue or a pull request. Corrections with a source are especially welcome.
