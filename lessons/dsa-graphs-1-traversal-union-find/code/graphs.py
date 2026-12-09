"""Graphs I: BFS, DFS, topological sort, cycle detection, union-find.
Run: python3 graphs.py   (Python 3.9+, standard library only)
"""
from collections import deque, defaultdict
import random, time, sys

# ---------- representations ----------
def adj_list(n, edges, directed=True):
    g = [[] for _ in range(n)]
    for u, v in edges:
        g[u].append(v)
        if not directed:
            g[v].append(u)
    return g

# ---------- BFS: shortest path in an unweighted graph ----------
def bfs(g, src):
    dist = [-1] * len(g)
    parent = [-1] * len(g)
    dist[src] = 0
    q = deque([src])
    while q:
        u = q.popleft()
        for v in g[u]:
            if dist[v] == -1:          # mark when ENQUEUED, not when popped
                dist[v] = dist[u] + 1
                parent[v] = u
                q.append(v)
    return dist, parent

def path(parent, t):
    out = []
    while t != -1:
        out.append(t)
        t = parent[t]
    return out[::-1]

# Multi-source BFS on a grid: distance from every cell to the nearest '0'
def grid_bfs(grid):
    R, C = len(grid), len(grid[0])
    d = [[-1] * C for _ in range(R)]
    q = deque()
    for r in range(R):
        for c in range(C):
            if grid[r][c] == 0:
                d[r][c] = 0
                q.append((r, c))
    while q:
        r, c = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C and d[nr][nc] == -1:
                d[nr][nc] = d[r][c] + 1
                q.append((nr, nc))
    return d

# ---------- DFS: iterative, three colours, directed cycle detection ----------
WHITE, GREY, BLACK = 0, 1, 2

def find_cycle_directed(g):
    """Return one directed cycle as a list of nodes, or None. Iterative (no recursion limit)."""
    n = len(g)
    color = [WHITE] * n
    parent = [-1] * n
    for s in range(n):
        if color[s] != WHITE:
            continue
        stack = [(s, 0)]              # (node, index of next neighbour to try)
        color[s] = GREY
        while stack:
            u, i = stack[-1]
            if i < len(g[u]):
                stack[-1] = (u, i + 1)
                v = g[u][i]
                if color[v] == WHITE:
                    parent[v] = u
                    color[v] = GREY
                    stack.append((v, 0))
                elif color[v] == GREY:  # back edge -> cycle
                    cyc = [v]
                    x = u
                    while x != v:
                        cyc.append(x)
                        x = parent[x]
                    cyc.append(v)
                    return cyc[::-1]
            else:
                color[u] = BLACK
                stack.pop()
    return None

# ---------- topological sort ----------
def topo_kahn(n, edges):
    g = adj_list(n, edges)
    indeg = [0] * n
    for _, v in edges:
        indeg[v] += 1
    q = deque(i for i in range(n) if indeg[i] == 0)
    order = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in g[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return order if len(order) == n else None   # None => cycle

def topo_dfs(n, edges):
    """Reverse post-order. Returns None on a cycle."""
    g = adj_list(n, edges)
    color = [WHITE] * n
    post = []
    for s in range(n):
        if color[s]:
            continue
        stack = [(s, 0)]
        color[s] = GREY
        while stack:
            u, i = stack[-1]
            if i < len(g[u]):
                stack[-1] = (u, i + 1)
                v = g[u][i]
                if color[v] == GREY:
                    return None
                if color[v] == WHITE:
                    color[v] = GREY
                    stack.append((v, 0))
            else:
                color[u] = BLACK
                post.append(u)
                stack.pop()
    return post[::-1]

# ---------- bipartite (2-colouring) with BFS ----------
def is_bipartite(g):
    side = [-1] * len(g)
    for s in range(len(g)):
        if side[s] != -1:
            continue
        side[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for v in g[u]:
                if side[v] == -1:
                    side[v] = side[u] ^ 1
                    q.append(v)
                elif side[v] == side[u]:
                    return False
    return True

# ---------- union-find (disjoint set union) ----------
class DSU:
    def __init__(self, n):
        self.p = list(range(n))
        self.sz = [1] * n
        self.sets = n

    def find(self, x):                 # iterative path halving
        p = self.p
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a, b):             # union by size
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False               # already connected -> this edge closes a cycle
        if self.sz[ra] < self.sz[rb]:
            ra, rb = rb, ra
        self.p[rb] = ra
        self.sz[ra] += self.sz[rb]
        self.sets -= 1
        return True

class NaiveDSU(DSU):                   # no rank, no compression: for the benchmark
    def find(self, x):
        while self.p[x] != x:
            x = self.p[x]
        return x
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        self.p[ra] = rb                # always hang left under right
        self.sets -= 1
        return True

def redundant_edge(n, edges):
    d = DSU(n)
    for u, v in edges:
        if not d.union(u, v):
            return (u, v)
    return None

# ---------- strongly connected components (Kosaraju, iterative) ----------
def scc(n, edges):
    g = adj_list(n, edges)
    rg = adj_list(n, [(v, u) for u, v in edges])
    seen, order = [False] * n, []
    for s in range(n):
        if seen[s]:
            continue
        seen[s] = True
        st = [(s, 0)]
        while st:
            u, i = st[-1]
            if i < len(g[u]):
                st[-1] = (u, i + 1)
                v = g[u][i]
                if not seen[v]:
                    seen[v] = True
                    st.append((v, 0))
            else:
                order.append(u)
                st.pop()
    comp = [-1] * n
    c = 0
    for s in reversed(order):
        if comp[s] != -1:
            continue
        comp[s] = c
        st = [s]
        while st:
            u = st.pop()
            for v in rg[u]:
                if comp[v] == -1:
                    comp[v] = c
                    st.append(v)
        c += 1
    return c, comp

# ---------- demo ----------
if __name__ == "__main__":
    print("== BFS shortest path (unweighted) ==")
    g = adj_list(7, [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (4, 5), (2, 6), (6, 5)], directed=False)
    dist, par = bfs(g, 0)
    print("dist from 0:", dist)
    print("path 0->5:", path(par, 5))

    print("\n== multi-source grid BFS (distance to nearest 0) ==")
    for row in grid_bfs([[0, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 0]]):
        print(" ", row)

    print("\n== topological sort: course schedule ==")
    courses = ["intro", "ds", "algos", "os", "db", "distsys"]
    prereq = [(0, 1), (1, 2), (0, 3), (1, 4), (3, 5), (4, 5), (2, 5)]
    print("Kahn:", [courses[i] for i in topo_kahn(6, prereq)])
    print("DFS :", [courses[i] for i in topo_dfs(6, prereq)])
    bad = prereq + [(5, 1)]
    print("with distsys -> ds added, Kahn returns:", topo_kahn(6, bad))
    print("cycle found by 3-colour DFS:", [courses[i] for i in find_cycle_directed(adj_list(6, bad))])

    print("\n== bipartite ==")
    print("even cycle C4:", is_bipartite(adj_list(4, [(0, 1), (1, 2), (2, 3), (3, 0)], False)))
    print("odd cycle C5 :", is_bipartite(adj_list(5, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)], False)))

    print("\n== union-find: redundant connection ==")
    print("edge that closes a cycle:", redundant_edge(5, [(0, 1), (1, 2), (2, 3), (1, 3), (3, 4)]))

    print("\n== SCC (Kosaraju) ==")
    k, comp = scc(8, [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 3), (6, 5), (6, 7), (7, 6)])
    print(k, "components:", comp)

    print("\n== benchmark: DSU with vs without path compression + union by size ==")
    n = 20000
    ops = [(i, i + 1) for i in range(n - 1)]          # chain unions: worst case for naive
    random.seed(7)
    queries = [(random.randrange(n), random.randrange(n)) for _ in range(20000)]
    for cls in (NaiveDSU, DSU):
        d = cls(n)
        t = time.perf_counter()
        for a, b in ops:
            d.union(a, b)
        for a, b in queries:
            d.find(a) == d.find(b)
        print(f"  {cls.__name__:8s} {time.perf_counter() - t:7.3f} s  sets={d.sets}")

    print("\n== recursion trap ==")
    deep = adj_list(200000, [(i, i + 1) for i in range(199999)])
    print("  default recursion limit:", sys.getrecursionlimit())
    print("  iterative DFS on a 200,000-node path finds cycle:", find_cycle_directed(deep))
