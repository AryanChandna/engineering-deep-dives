// cpu_perf.c - five micro-benchmarks that make CPU performance visible.
// Build: cc -O2 -pthread cpu_perf.c -o cpu_perf && ./cpu_perf
// Each test prints a time per element/operation so the effect is obvious.
// Numbers vary by machine; the ratios are the lesson.
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static uint64_t rng = 88172645463325252ull;
static uint64_t xr(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

// ---------------------------------------------------------------------------
// 1. Memory hierarchy: dependent pointer chasing through a random cycle.
// Every load needs the previous load's result, so the CPU cannot overlap
// them: time per hop is the load-to-use latency of whichever level holds
// the working set.
static void chase(void) {
    for (volatile long w = 0; w < 300000000; w++) {}  // spin so the core reaches full clock
    puts("1. Pointer-chase latency vs working set (random cycle, 64-byte nodes)");
    size_t sizes_kb[] = {16, 64, 256, 1024, 4096, 16384, 65536, 262144};
    for (size_t s = 0; s < sizeof sizes_kb / sizeof *sizes_kb; s++) {
        size_t bytes = sizes_kb[s] * 1024, n = bytes / 64;
        size_t *mem = aligned_alloc(128, n * 64);
        size_t *perm = malloc(n * sizeof *perm);
        for (size_t i = 0; i < n; i++) perm[i] = i;
        for (size_t i = n - 1; i > 0; i--) { size_t j = xr() % (i + 1), t = perm[i]; perm[i] = perm[j]; perm[j] = t; }
        for (size_t i = 0; i < n; i++) mem[perm[i] * 8] = perm[(i + 1) % n] * 8;  // one cycle through all nodes
        size_t p = 0, hops = 4000000;
        for (size_t i = 0; i < n; i++) p = mem[p];  // warm up
        double ns = 1e9;
        for (int rep = 0; rep < 5; rep++) {  // best of 5 hides clock ramp-up and noise
            double t0 = now();
            for (size_t i = 0; i < hops; i++) p = mem[p];
            double t = (now() - t0) * 1e9 / hops;
            if (t < ns) ns = t;
        }
        printf("   %8zu KB : %6.2f ns per load%s\n", sizes_kb[s], ns, p == 1 ? "!" : "");
        free(mem); free(perm);
    }
}

// ---------------------------------------------------------------------------
// 2. Spatial locality: same additions, different traversal order.
#define N 4096
static void traversal(void) {
    puts("\n2. Summing a 4096x4096 int matrix (64 MB): row-major vs column-major");
    int *m = malloc(sizeof(int) * N * N);
    for (size_t i = 0; i < (size_t)N * N; i++) m[i] = (int)(i & 7);
    long s1 = 0, s2 = 0;
    double t0 = now();
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) s1 += m[(size_t)i * N + j];
    double row = now() - t0;
    t0 = now();
    for (int j = 0; j < N; j++) for (int i = 0; i < N; i++) s2 += m[(size_t)i * N + j];
    double col = now() - t0;
    printf("   row-major    %7.1f ms (%.2f ns/elem)\n", row * 1e3, row * 1e9 / ((double)N * N));
    printf("   column-major %7.1f ms (%.2f ns/elem)  -> %.1fx slower, same sum: %s\n",
           col * 1e3, col * 1e9 / ((double)N * N), col / row, s1 == s2 ? "yes" : "no");
    free(m);
}

// ---------------------------------------------------------------------------
// 3. Branch prediction: identical work on sorted vs shuffled data.
#define BN (1 << 24)
static int cmp(const void *a, const void *b) { return *(const uint8_t *)a - *(const uint8_t *)b; }
__attribute__((noinline)) static long branchy(const uint8_t *d) {
    long s = 0;
    for (int i = 0; i < BN; i++) {
        if (d[i] >= 128) { s += d[i]; __asm__ volatile("" ::: "memory"); }  // barrier keeps a real branch
    }
    return s;
}
__attribute__((noinline)) static long branchless(const uint8_t *d) {
    long s = 0;
    for (int i = 0; i < BN; i++) { long v = d[i]; s += v & -(long)(v >= 128); }
    return s;
}
static void branches(void) {
    puts("\n3. Branch prediction: sum values >= 128 over 16M random bytes");
    uint8_t *d = malloc(BN);
    for (int i = 0; i < BN; i++) d[i] = (uint8_t)xr();
    double t0 = now(); long a = branchy(d); double shuf = now() - t0;
    t0 = now(); long c = branchless(d); double bl = now() - t0;
    qsort(d, BN, 1, cmp);
    t0 = now(); long b = branchy(d); double sorted = now() - t0;
    printf("   shuffled, branchy   %6.2f ns/elem\n", shuf * 1e9 / BN);
    printf("   sorted,   branchy   %6.2f ns/elem  -> %.1fx faster when the branch is predictable\n", sorted * 1e9 / BN, shuf / sorted);
    printf("   shuffled, branchless%6.2f ns/elem  (sums equal: %s)\n", bl * 1e9 / BN, a == b && b == c ? "yes" : "no");
    free(d);
}

// ---------------------------------------------------------------------------
// 4. SIMD: the same loop with auto-vectorization disabled and enabled.
#define VN (1 << 20)
__attribute__((noinline)) static void saxpy_scalar(float *y, const float *x, float a) {
#pragma clang loop vectorize(disable) interleave(disable)
    for (int i = 0; i < VN; i++) y[i] = a * x[i] + y[i];
}
__attribute__((noinline)) static void saxpy_simd(float *y, const float *x, float a) {
#pragma clang loop vectorize(enable) interleave(enable)
    for (int i = 0; i < VN; i++) y[i] = a * x[i] + y[i];
}
static void simd(void) {
    puts("\n4. SIMD: y = a*x + y over 1M floats (4 MB each, fits in L2), 200 reps");
    float *x = aligned_alloc(64, VN * 4), *y = aligned_alloc(64, VN * 4);
    for (int i = 0; i < VN; i++) { x[i] = (float)(i % 13); y[i] = 1.0f; }
    double t0 = now();
    for (int r = 0; r < 200; r++) saxpy_scalar(y, x, 0.5f);
    double sc = now() - t0;
    t0 = now();
    for (int r = 0; r < 200; r++) saxpy_simd(y, x, 0.5f);
    double ve = now() - t0;
    double ops = 2.0 * VN * 200;  // one multiply + one add per element
    printf("   scalar     %6.1f ms  %5.1f GFLOP/s\n", sc * 1e3, ops / sc / 1e9);
    printf("   vectorized %6.1f ms  %5.1f GFLOP/s  -> %.1fx  (y[7]=%.0f)\n", ve * 1e3, ops / ve / 1e9, sc / ve, y[7]);
    free(x); free(y);
}

// ---------------------------------------------------------------------------
// 5. False sharing: 4 threads each increment their own counter.
#define THREADS 4
#define ITERS 50000000L
struct packed { volatile long c[THREADS]; };                       // all counters in one cache line
struct padded { struct { volatile long c; char pad[120]; } s[THREADS]; };  // one 128-byte line each
static struct packed P __attribute__((aligned(128)));
static struct padded Q __attribute__((aligned(128)));
static void *work_packed(void *a) { long i = (long)a; for (long k = 0; k < ITERS; k++) P.c[i]++; return 0; }
static void *work_padded(void *a) { long i = (long)a; for (long k = 0; k < ITERS; k++) Q.s[i].c++; return 0; }
static double run(void *(*f)(void *)) {
    pthread_t t[THREADS];
    double t0 = now();
    for (long i = 0; i < THREADS; i++) pthread_create(&t[i], 0, f, (void *)i);
    for (int i = 0; i < THREADS; i++) pthread_join(t[i], 0);
    return now() - t0;
}
static void false_sharing(void) {
    puts("\n5. False sharing: 4 threads x 50M increments of their OWN counter");
    double a = run(work_packed), b = run(work_padded);
    printf("   counters in one cache line  %6.0f ms\n", a * 1e3);
    printf("   one counter per cache line  %6.0f ms  -> %.1fx faster with padding\n", b * 1e3, a / b);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    chase();
    traversal();
    branches();
    simd();
    false_sharing();
    return 0;
}
