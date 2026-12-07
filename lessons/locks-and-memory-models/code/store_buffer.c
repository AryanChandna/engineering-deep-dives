// Store-buffering litmus test: can both threads read 0?
// Build: cc -O2 -pthread store_buffer.c -o sb && ./sb
// Under sequential consistency r1 == 0 && r2 == 0 is impossible.
// With relaxed atomics, CPUs with store buffers (x86 and ARM alike) allow it.
#include <stdatomic.h>
#include <pthread.h>
#include <stdio.h>

#define ITER 200000
static atomic_int x, y, r1, r2;
static atomic_int go1, go2, done1, done2;
static int relaxed_mode;

static void *t1(void *_) {
    for (int i = 0; i < ITER; i++) {
        while (atomic_load(&go1) != i + 1) ;                       // wait for round i
        if (relaxed_mode) {
            atomic_store_explicit(&x, 1, memory_order_relaxed);
            atomic_store_explicit(&r1, atomic_load_explicit(&y, memory_order_relaxed), memory_order_relaxed);
        } else {
            atomic_store(&x, 1);                                    // seq_cst store
            atomic_store(&r1, atomic_load(&y));                     // seq_cst load
        }
        atomic_store(&done1, i + 1);
    }
    return 0;
}
static void *t2(void *_) {
    for (int i = 0; i < ITER; i++) {
        while (atomic_load(&go2) != i + 1) ;
        if (relaxed_mode) {
            atomic_store_explicit(&y, 1, memory_order_relaxed);
            atomic_store_explicit(&r2, atomic_load_explicit(&x, memory_order_relaxed), memory_order_relaxed);
        } else {
            atomic_store(&y, 1);
            atomic_store(&r2, atomic_load(&x));
        }
        atomic_store(&done2, i + 1);
    }
    return 0;
}
static int run(int relaxed) {
    relaxed_mode = relaxed; atomic_store(&go1, 0); atomic_store(&go2, 0);
    atomic_store(&done1, 0); atomic_store(&done2, 0);
    pthread_t a, b; pthread_create(&a, 0, t1, 0); pthread_create(&b, 0, t2, 0);
    int both_zero = 0;
    for (int i = 0; i < ITER; i++) {
        atomic_store(&x, 0); atomic_store(&y, 0);
        atomic_store(&go1, i + 1); atomic_store(&go2, i + 1);       // release both threads together
        while (atomic_load(&done1) != i + 1 || atomic_load(&done2) != i + 1) ;
        if (atomic_load(&r1) == 0 && atomic_load(&r2) == 0) both_zero++;
    }
    pthread_join(a, 0); pthread_join(b, 0);
    return both_zero;
}
int main(void) {
    printf("relaxed atomics: r1==0 && r2==0 in %d of %d runs\n", run(1), ITER);
    printf("seq_cst atomics: r1==0 && r2==0 in %d of %d runs\n", run(0), ITER);
    return 0;
}
