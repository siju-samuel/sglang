// CPU-only: cost of getting the CPU output c from the CPU-expert process into other processes' own memory, as a
// pull design on this stack would need (each rank's GPU can read only its own process's host allocations).
// Writer (process A, core WA): writes c (B bytes) into a shared segment, then a sequence word (release).
// Each copier k (own process, core CK): spins on the word, copies c into a private buffer, stores its own done word.
// Reports, per size, the median and p90 time from A's release to the LAST copier's done word (TSC, ns).
#define _GNU_SOURCE
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <x86intrin.h>
#include <immintrin.h>

static void pin(int c) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(c, &s); if (sched_setaffinity(0, sizeof s, &s)) { perror("pin"); exit(1); } }
static int cmp(const void* a, const void* b) { uint64_t x = *(const uint64_t*)a, y = *(const uint64_t*)b; return x < y ? -1 : x > y; }
#define MAXK 8
struct ctl { _Alignas(64) atomic_uint_fast64_t seq; _Alignas(64) atomic_uint_fast64_t done[MAXK][8]; _Alignas(64) uint64_t t1[MAXK][8]; };

int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: pullcopy GHZ WRITER_CORE COPIER_CORE[,..] [nt]\n"); return 1; }
  const int nt = argc > 4 && strcmp(argv[4], "nt") == 0;  // writer stores c with non-temporal stores (to DRAM)
  double ghz = atof(argv[1]); int wa = atoi(argv[2]);
  int ck[MAXK], nk = 0; for (char* t = strtok(argv[3], ","); t && nk < MAXK; t = strtok(NULL, ",")) ck[nk++] = atoi(t);
  const size_t sizes[] = {4096, 16384, 65536};  // 2*T*H bytes for T = 1, 4, 16 tokens, H = 2048, BF16
  const int iters = 20000;
  struct ctl* c = mmap(NULL, sizeof *c, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  uint8_t* seg = mmap(NULL, 65536, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  memset(c, 0, sizeof *c); memset(seg, 1, 65536);
  for (int si = 0; si < 3; ++si) {
    size_t B = sizes[si];
    atomic_store(&c->seq, 0);
    for (int k = 0; k < nk; ++k) atomic_store(&c->done[k][0], 0);
    pid_t pids[MAXK];
    for (int k = 0; k < nk; ++k) {
      if ((pids[k] = fork()) == 0) {
        pin(ck[k]);
        uint8_t* priv = aligned_alloc(64, 65536); memset(priv, 0, 65536);
        for (uint64_t s = 1; s <= (uint64_t)iters; ++s) {
          while (atomic_load_explicit(&c->seq, memory_order_acquire) < s) _mm_pause();
          memcpy(priv, seg, B);
          c->t1[k][0] = __rdtsc();
          atomic_store_explicit(&c->done[k][0], s, memory_order_release);
        }
        _exit(priv[B - 1] == 255);
      }
    }
    pin(wa);
    uint64_t* lat = malloc(sizeof(uint64_t) * iters);
    for (uint64_t s = 1; s <= (uint64_t)iters; ++s) {
      if (nt) {  // non-temporal: c goes to memory, not into the writer's cache
        __m512i v = _mm512_set1_epi8((char)(s & 0x7f));
        for (size_t o = 0; o < B; o += 64) _mm512_stream_si512((__m512i*)(seg + o), v);
      } else {
        memset(seg, (int)(s & 0x7f), B);  // the CPU step's output lands in the segment (cache-hot on A's side)
      }
      _mm_sfence();
      uint64_t t0 = __rdtsc();
      atomic_store_explicit(&c->seq, s, memory_order_release);
      uint64_t tl = 0;
      for (int k = 0; k < nk; ++k) {
        while (atomic_load_explicit(&c->done[k][0], memory_order_acquire) < s) _mm_pause();
        if (c->t1[k][0] > tl) tl = c->t1[k][0];
      }
      lat[s - 1] = tl - t0;
      uint64_t w = __rdtsc(); while (__rdtsc() - w < (uint64_t)(20000 * ghz)) _mm_pause();  // 20 us between layers
    }
    for (int k = 0; k < nk; ++k) waitpid(pids[k], NULL, 0);
    qsort(lat + 1000, iters - 1000, sizeof(uint64_t), cmp);
    uint64_t* l = lat + 1000; int n = iters - 1000;
    printf("bytes=%zu copiers=%d med_ns=%.0f p10_ns=%.0f p90_ns=%.0f\n", B, nk, l[n / 2] / ghz, l[n / 10] / ghz, l[9 * n / 10] / ghz);
    free(lat);
  }
  return 0;
}
