"""Python concurrency internals: the GIL, a toy event loop built on generators
and selectors, and what happens when you block asyncio. Stdlib only."""
import asyncio, selectors, socket, sys, threading, time
from concurrent.futures import ProcessPoolExecutor

def cpu(n=20_000_000):
    s = 0
    for i in range(n): s += i * i
    return s

def bench_gil():
    t = time.perf_counter(); cpu(); cpu(); serial = time.perf_counter() - t
    t = time.perf_counter()
    th = [threading.Thread(target=cpu) for _ in range(2)]
    [x.start() for x in th]; [x.join() for x in th]
    threaded = time.perf_counter() - t
    t = time.perf_counter()
    with ProcessPoolExecutor(2) as ex: list(ex.map(cpu, [20_000_000] * 2))
    procs = time.perf_counter() - t
    gil = getattr(sys, "_is_gil_enabled", lambda: True)()
    print(f"GIL enabled: {gil}; switch interval: {sys.getswitchinterval() * 1000:.0f} ms")
    print(f"2x CPU task  serial {serial:.2f}s | 2 threads {threaded:.2f}s | 2 processes {procs:.2f}s")

# ---- A toy event loop: generators as coroutines + a selector, the core idea behind asyncio ----
class Loop:
    def __init__(self): self.ready, self.sel = [], selectors.DefaultSelector()
    def spawn(self, gen): self.ready.append((gen, None))
    def run(self):
        while self.ready or self.sel.get_map():
            if not self.ready:                                  # nothing runnable: block in the OS until I/O is ready
                for key, _ in self.sel.select():
                    self.sel.unregister(key.fileobj); self.ready.append((key.data, None))
            gen, val = self.ready.pop(0)
            try:
                op, sock = gen.send(val)                         # coroutine yields what it is waiting for
                self.sel.register(sock, selectors.EVENT_READ if op == "read" else selectors.EVENT_WRITE, gen)
            except StopIteration:
                pass

def echo_pair(loop, name, msg):
    a, b = socket.socketpair(); a.setblocking(False); b.setblocking(False)
    def writer():
        yield ("write", a); a.send(msg.encode())
    def reader():
        yield ("read", b); print(f"toy loop: {name} received {b.recv(100).decode()!r}")
        a.close(); b.close()
    loop.spawn(reader()); loop.spawn(writer())

# ---- asyncio: a blocking call freezes every task; offloading it keeps the loop responsive ----
async def heartbeat(stamps, stop):
    while not stop.is_set():
        stamps.append(time.perf_counter()); await asyncio.sleep(0.01)

async def measure(blocking):
    stamps, stop = [], asyncio.Event()
    hb = asyncio.create_task(heartbeat(stamps, stop))
    await asyncio.sleep(0.05)
    if blocking: time.sleep(0.3)                                 # blocks the event loop thread
    else: await asyncio.to_thread(time.sleep, 0.3)               # runs in a worker thread
    await asyncio.sleep(0.05); stop.set(); await hb
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    return max(gaps) * 1000

if __name__ == "__main__":
    bench_gil()
    loop = Loop()
    for i, m in enumerate(["ping", "pong", "hello"]): echo_pair(loop, f"pair{i}", m)
    loop.run()
    print(f"asyncio heartbeat worst gap with time.sleep(0.3) inside a task: {asyncio.run(measure(True)):.0f} ms")
    print(f"asyncio heartbeat worst gap with asyncio.to_thread(...):        {asyncio.run(measure(False)):.0f} ms")
