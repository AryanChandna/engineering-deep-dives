// V8 and WebAssembly, measured.
// Hidden classes, inline caches, elements kinds, the event loop, GC,
// and a hand-assembled WebAssembly module (no toolchain, just bytes).
//
// Run (Node 22.6+):
//   node --allow-natives-syntax --experimental-strip-types v8_wasm.ts
// The %-functions are V8 internals exposed only with --allow-natives-syntax.

import { PerformanceObserver } from "node:perf_hooks";
import { execFileSync } from "node:child_process";

const natives = (src: string): ((...a: unknown[]) => unknown) | null => {
  try { return new Function("...a", src) as (...a: unknown[]) => unknown; } catch { return null; }
};
const sameMap = natives("return %HaveSameMap(a[0], a[1]);");

function ms(f: () => void): number {
  const t = performance.now(); f(); return performance.now() - t;
}

// ---------- 1. Hidden classes (maps) ----------
function hiddenClasses(): void {
  console.log("1. Hidden classes: objects share a map only if built the same way");
  if (!sameMap) { console.log("   (run with --allow-natives-syntax to see map checks)"); return; }
  const a: any = { x: 1, y: 2 };
  const b: any = { x: 3, y: 4 };
  const c: any = { y: 5, x: 6 };
  const d: any = { x: 7, y: 8 }; delete d.y; d.y = 8;
  const e: any = { x: 9, y: 10 }; e.z = 11; delete e.z;
  console.log(`   {x,y} vs {x,y}                 same map: ${sameMap(a, b)}`);
  console.log(`   {x,y} vs {y,x}                 same map: ${sameMap(a, c)}`);
  console.log(`   {x,y} vs delete y then re-add  same map: ${sameMap(a, d)}`);
  console.log(`   {x,y} vs add z then delete z   same map: ${sameMap(a, e)}`);
}

// ---------- 2. Inline caches: monomorphic vs megamorphic ----------
function inlineCaches(): void {
  console.log("\n2. Inline caches: one property read, objects of 1, 4 or 16 shapes");
  const N = 2_000_000;
  for (const shapes of [1, 4, 16]) {
    const objs: any[] = [];
    for (let i = 0; i < 64; i++) {
      const o: any = {};
      o["k" + (i % shapes)] = 0;          // a different first key per shape
      o.x = i;
      objs.push(o);
    }
    const getX = new Function("o", "return o.x;") as (o: any) => number; // fresh IC per run
    let s = 0;
    for (let i = 0; i < 200_000; i++) s += getX(objs[i & 63]);           // warm up
    const t = ms(() => { for (let i = 0; i < N; i++) s += getX(objs[i & 63]); });
    const kind = shapes === 1 ? "monomorphic" : shapes <= 4 ? "polymorphic" : "megamorphic";
    console.log(`   ${String(shapes).padStart(2)} shape(s), ${kind.padEnd(12)} ${(t / N * 1e6).toFixed(1).padStart(5)} ns per read` + (s < 0 ? "!" : ""));
  }
}

// ---------- 3. Elements kinds ----------
function elementsKinds(): void {
  console.log("\n3. Elements kinds: summing 1,000,000 numbers stored four ways");
  const n = 1_000_000;
  const smi: number[] = []; for (let i = 0; i < n; i++) smi.push(i & 1023);
  const dbl: number[] = smi.slice(); dbl[0] = 0.5;               // PACKED_DOUBLE
  const holey: number[] = new Array(n); for (let i = 0; i < n; i++) holey[i] = i & 1023; // HOLEY_SMI
  const mixed: any[] = smi.slice(); mixed[0] = "x";               // PACKED_ELEMENTS (generic)
  const sum = (a: any[]) => { let s = 0; for (let i = 1; i < a.length; i++) s += a[i]; return s; };
  for (const [name, arr] of [["PACKED_SMI", smi], ["PACKED_DOUBLE", dbl], ["HOLEY_SMI", holey], ["PACKED_ELEMENTS", mixed]] as const) {
    for (let r = 0; r < 5; r++) sum(arr as any[]);
    const best = Math.min(...[0, 1, 2, 3, 4].map(() => ms(() => sum(arr as any[]))));
    console.log(`   ${name.padEnd(16)} ${best.toFixed(2).padStart(6)} ms`);
  }
}

// ---------- 4. Event loop ordering ----------
async function eventLoop(): Promise<void> {
  console.log("\n4. Event loop: order in which queued callbacks run");
  const out: string[] = [];
  await new Promise<void>((done) => {
    setTimeout(() => out.push("setTimeout 0"), 0);
    setImmediate(() => { out.push("setImmediate"); setTimeout(done, 5); });
    Promise.resolve().then(() => out.push("promise.then"));
    queueMicrotask(() => out.push("queueMicrotask"));
    process.nextTick(() => out.push("process.nextTick"));
    out.push("synchronous code");
  });
  console.log("   inside this ES module (top-level code already runs as a microtask):");
  out.forEach((s, i) => console.log(`     ${i + 1}. ${s}`));
  const cjs = `const o=[];setTimeout(()=>o.push("setTimeout 0"),0);setImmediate(()=>{o.push("setImmediate");setTimeout(()=>console.log(o.join("|")),5)});Promise.resolve().then(()=>o.push("promise.then"));queueMicrotask(()=>o.push("queueMicrotask"));process.nextTick(()=>o.push("process.nextTick"));o.push("synchronous code");`;
  const order = execFileSync(process.execPath, ["-e", cjs]).toString().trim().split("|");
  console.log("   same code as a CommonJS script (node -e):");
  order.forEach((s, i) => console.log(`     ${i + 1}. ${s}`));
}

// ---------- 5. Garbage collection ----------
async function gc(): Promise<void> {
  console.log("\n5. Garbage collection while allocating 2,000,000 short-lived objects");
  const kinds: Record<number, string> = { 1: "minor (scavenge)", 2: "major (mark-compact)", 4: "incremental", 8: "weak callbacks" };
  const seen: Record<string, { n: number; ms: number }> = {};
  const obs = new PerformanceObserver((list) => {
    for (const e of list.getEntries() as any[]) {
      const k = kinds[e.detail?.kind ?? e.kind] ?? "other";
      seen[k] = seen[k] ?? { n: 0, ms: 0 };
      seen[k].n++; seen[k].ms += e.duration;
    }
  });
  obs.observe({ entryTypes: ["gc"] });
  let keep = 0;
  const t = ms(() => {
    for (let i = 0; i < 2_000_000; i++) { const o = { a: i, b: [i, i + 1] }; keep += o.b.length; }
  });
  await new Promise((r) => setTimeout(r, 50));
  obs.disconnect();
  console.log(`   allocation loop: ${t.toFixed(0)} ms`);
  for (const [k, v] of Object.entries(seen)) console.log(`   ${k.padEnd(22)} ${String(v.n).padStart(3)} pauses, ${v.ms.toFixed(1)} ms total, ${(v.ms / v.n).toFixed(2)} ms average`);
}

// ---------- 6. WebAssembly by hand ----------
const u = (n: number): number[] => { const b: number[] = []; do { let x = n & 0x7f; n >>>= 7; if (n) x |= 0x80; b.push(x); } while (n); return b; };
const vec = (items: number[][]): number[] => [...u(items.length), ...items.flat()];
const section = (id: number, body: number[]): number[] => [id, ...u(body.length), ...body];
const name = (s: string): number[] => [...u(s.length), ...[...s].map((c) => c.charCodeAt(0))];
const I32 = 0x7f;

function buildModule(): Uint8Array {
  const types = vec([
    [0x60, 1, I32, 1, I32],          // type 0: (i32) -> i32       fib
    [0x60, 2, I32, I32, 1, I32],     // type 1: (i32, i32) -> i32  sum
  ]);
  const funcs = vec([[0], [1]]);
  const memory = vec([[0x00, 1]]);  // 1 page = 64 KiB, no maximum
  const exports = vec([
    [...name("fib"), 0x00, 0],
    [...name("sum"), 0x00, 1],
    [...name("mem"), 0x02, 0],
  ]);
  const fib = [0x00,                 // no extra locals
    0x20, 0, 0x41, 2, 0x48,          // n < 2
    0x04, I32,                       // if (result i32)
    0x20, 0,                         //   n
    0x05,                            // else
    0x20, 0, 0x41, 1, 0x6b, 0x10, 0, //   fib(n - 1)
    0x20, 0, 0x41, 2, 0x6b, 0x10, 0, //   fib(n - 2)
    0x6a,                            //   add
    0x0b, 0x0b];
  const sum = [0x01, 2, I32,         // locals: i (2), acc (3)
    0x02, 0x40, 0x03, 0x40,          // block, loop
    0x20, 2, 0x20, 1, 0x4f, 0x0d, 1, // if i >= len: break
    0x20, 3, 0x20, 0, 0x20, 2, 0x41, 4, 0x6c, 0x6a, 0x28, 2, 0, 0x6a, 0x21, 3, // acc += mem[ptr + 4i]
    0x20, 2, 0x41, 1, 0x6a, 0x21, 2, // i++
    0x0c, 0, 0x0b, 0x0b,             // continue; end loop; end block
    0x20, 3, 0x0b];                  // return acc
  const code = vec([[...u(fib.length), ...fib], [...u(sum.length), ...sum]]);
  return new Uint8Array([0x00, 0x61, 0x73, 0x6d, 1, 0, 0, 0,
    ...section(1, types), ...section(3, funcs), ...section(5, memory), ...section(7, exports), ...section(10, code)]);
}

async function wasm(): Promise<void> {
  console.log("\n6. WebAssembly module assembled from bytes");
  const bytes = buildModule();
  console.log(`   module size: ${bytes.length} bytes; header ${[...bytes.slice(0, 8)].map((b) => b.toString(16).padStart(2, "0")).join(" ")}`);
  const { instance } = await WebAssembly.instantiate(bytes);
  const ex = instance.exports as any;
  const jsFib = (n: number): number => (n < 2 ? n : jsFib(n - 1) + jsFib(n - 2));
  console.log(`   wasm fib(25) = ${ex.fib(25)}, JS fib(25) = ${jsFib(25)}`);
  jsFib(25); ex.fib(25);
  const tw = Math.min(...[0, 1, 2].map(() => ms(() => ex.fib(32))));
  const tj = Math.min(...[0, 1, 2].map(() => ms(() => jsFib(32))));
  console.log(`   fib(32), 7 million calls: wasm ${tw.toFixed(0)} ms, JS ${tj.toFixed(0)} ms`);

  const mem = new Int32Array(ex.mem.buffer);
  for (let i = 0; i < 1000; i++) mem[i] = i;                 // JS writes straight into wasm memory
  console.log(`   linear memory: ${ex.mem.buffer.byteLength} bytes; sum of 0..999 written by JS, read by wasm = ${ex.sum(0, 1000)}`);
  const N = 200_000;
  const crossings = ms(() => { let s = 0; for (let i = 0; i < N; i++) s += ex.fib(1); });
  console.log(`   200,000 tiny JS->wasm calls: ${(crossings / N * 1e6).toFixed(0)} ns each`);
  try { new Int32Array(ex.mem.buffer)[16384] = 1; console.log("   out-of-bounds typed-array write: silently ignored by JS"); } catch { /* */ }
  try { ex.sum(65536 - 8, 4); } catch (err) { console.log(`   out-of-bounds wasm load: ${(err as Error).constructor.name}: ${(err as Error).message}`); }
}

hiddenClasses();
inlineCaches();
elementsKinds();
await eventLoop();
await gc();
await wasm();
