// What a laptop's graphics card and processor could do together for Qwen4-35B-A3B: the dense int8 matrices on the
// card, the routed experts (4 bits) on the processor. Sizes are the model's; the numbers in them are not.
#define _GNU_SOURCE
#include <cuda.h>
#include <nvrtc.h>
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#define CK(x) do { int e_ = (x); if (e_) { printf("%s: error %d (line %d)\n", #x, e_, __LINE__); exit(1); } } while (0)
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static const char *SRC =
"static inline __device__ int dp(int a,int b,int c){int d;asm(\"dp4a.s32.s32 %0,%1,%2,%3;\":\"=r\"(d):\"r\"(a),\"r\"(b),\"r\"(c));return d;}\n"
// one vector: a thread a row; weights lie [4 columns][row]
"extern \"C\" __global__ void mv(const int*W,const int*x,float*y,int rows,int words){\n"
" int r=blockIdx.x*blockDim.x+threadIdx.x; if(r>=rows)return; int a=0; const int*w=W+r;\n"
" for(int c=0;c<words;c+=4){a=dp(w[0],x[c],a);a=dp(w[rows],x[c+1],a);a=dp(w[2*rows],x[c+2],a);a=dp(w[3*rows],x[c+3],a);w+=4*rows;}\n"
" y[r]=a*1e-6f;}\n"
// the recurrent state: read and written once
"extern \"C\" __global__ void st(float*s,const float*v,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;for(;i<n;i+=gridDim.x*blockDim.x)s[i]=s[i]*0.99f+v[i&2047]*1e-3f;}\n"
// many vectors: a block makes 64 rows x 64 tokens, a thread 8 x 8 of them; W is [row][words], X [token][words]
"#define K 16\n"
"extern \"C\" __global__ void mm(const int*W,const int*X,float*Y,int rows,int words,int n){\n"
" __shared__ int w[K][64],x[K][64]; int t=threadIdx.x,r0=blockIdx.x*64,v0=blockIdx.y*64,ri=(t&7)*8,vi=(t>>3)*8; int a[8][8];\n"
" #pragma unroll\n for(int i=0;i<8;i++)\n#pragma unroll\n for(int j=0;j<8;j++)a[i][j]=0;\n"
" for(int c=0;c<words;c+=K){\n"
"  #pragma unroll\n  for(int k=0;k<K;k++){w[k][t]=W[(r0+t)*words+c+k];x[k][t]=X[(v0+t)*words+c+k];}\n"
"  __syncthreads();\n"
"  #pragma unroll\n  for(int k=0;k<K;k++){int p[8],q[8];\n"
"   #pragma unroll\n   for(int i=0;i<8;i++){p[i]=w[k][ri+i];q[i]=x[k][vi+i];}\n"
"   #pragma unroll\n   for(int i=0;i<8;i++)\n#pragma unroll\n    for(int j=0;j<8;j++)a[i][j]=dp(p[i],q[j],a[i][j]);}\n"
"  __syncthreads();}\n"
" #pragma unroll\n for(int i=0;i<8;i++)\n#pragma unroll\n for(int j=0;j<8;j++)Y[(v0+vi+j)*rows+r0+ri+i]=a[i][j]*1e-6f;}\n";
static CUfunction mv, st, mm; static CUstream S;
static void go(CUfunction f, int gx, int gy, int b, void **a) { CK(cuLaunchKernel(f, gx, gy, 1, b, 1, 1, 0, S, a, 0)); }
static void domv(CUdeviceptr W, CUdeviceptr x, CUdeviceptr y, int rows, int cols) { int w = cols / 4; void *a[] = {&W, &x, &y, &rows, &w}; go(mv, (rows + 127) / 128, 1, 128, a); }
static void domm(CUdeviceptr W, CUdeviceptr x, CUdeviceptr y, int rows, int cols, int n) { int w = cols / 4; void *a[] = {&W, &x, &y, &rows, &w, &n}; go(mm, rows / 64, n / 64, 64, a); }

// the processor's side
enum { MAXT = 6 }; static int NT = 6;
#define EXP (2048L * 1024 / 2 * 2)      // an expert's 3.1M weights at about 5.2 bits: 2 MB
static unsigned char *ram; static long nexp;
static atomic_int job, done; static int kind; static unsigned seed; static atomic_int quit; static long reps; static float sink[MAXT * 16];
static inline __m256i step(__m256i a, __m256i w, __m256i x) { return _mm256_add_epi16(a, _mm256_maddubs_epi16(w, x)); }
// one token's 8 experts of a layer, straight from memory
static void one(int id, unsigned s) {
    const __m256i f = _mm256_set1_epi8(15), on = _mm256_set1_epi16(1); __m256i x = _mm256_set1_epi8(3), t = _mm256_setzero_si256();
    for (int e = 0; e < 8; e++) {
        s = s * 1664525u + 1013904223u;
        const unsigned char *p = ram + (s >> 8) % nexp * EXP + EXP / NT / 64 * 64 * id;
        for (long i = 0; i < EXP / NT / 256; i++, p += 256) {
            __m256i a = _mm256_setzero_si256(), b = a;
            for (int k = 0; k < 8; k++) { __m256i v = _mm256_load_si256((const __m256i *)(p + k * 32)); a = step(a, _mm256_and_si256(v, f), x); b = step(b, _mm256_and_si256(_mm256_srli_epi16(v, 4), f), x); }
            t = _mm256_add_epi32(t, _mm256_add_epi32(_mm256_madd_epi16(a, on), _mm256_madd_epi16(b, on)));
        }
    }
    _mm256_storeu_ps(sink + id * 16, _mm256_cvtepi32_ps(t));
}
// a piece of 16 rows x 512 columns, unpacked once and used for 16 tokens: returns products done
static long many(int id, long i) {
    static __thread unsigned char u[8192] __attribute__((aligned(64))); static __thread signed char x[16][512] __attribute__((aligned(64))); static __thread int set;
    if (!set) { for (int v = 0; v < 16; v++) for (int c = 0; c < 512; c++) x[v][c] = (v * 31 + c * 7) % 255 - 127; set = 1; }
    const __m256i f = _mm256_set1_epi8(15), on = _mm256_set1_epi16(1);
    const unsigned char *p = ram + (i * 5120 + id * (nexp / NT) * EXP) % (nexp * EXP - 8192) / 64 * 64;
    for (int k = 0; k < 4096; k += 32) { __m256i v = _mm256_load_si256((const __m256i *)(p + k)); _mm256_store_si256((__m256i *)(u + k * 2), _mm256_and_si256(v, f)); _mm256_store_si256((__m256i *)(u + k * 2 + 32), _mm256_and_si256(_mm256_srli_epi16(v, 4), f)); }
    for (int v = 0; v < 16; v += 4) {
        __m256i t[4][2]; memset(t, 0, sizeof t);
        for (int c = 0; c < 128; c += 4) {
            __m256i a[4][2]; memset(a, 0, sizeof a);
            for (int k = 0; k < 4; k++) { __m256i w0 = _mm256_load_si256((__m256i *)(u + (c + k) * 64)), w1 = _mm256_load_si256((__m256i *)(u + (c + k) * 64 + 32));
                for (int j = 0; j < 4; j++) { __m256i y = _mm256_set1_epi32(*(int *)(x[v + j] + (c + k) * 4)); a[j][0] = step(a[j][0], w0, y); a[j][1] = step(a[j][1], w1, y); } }
            for (int j = 0; j < 4; j++) for (int k = 0; k < 2; k++) t[j][k] = _mm256_add_epi32(t[j][k], _mm256_madd_epi16(a[j][k], on));
        }
        for (int j = 0; j < 4; j++) _mm256_storeu_ps(sink + id * 16, _mm256_cvtepi32_ps(_mm256_add_epi32(t[j][0], t[j][1])));
    }
    return 16L * 512 * 16;
}
static atomic_long prods;
static void *worker(void *v) {
    int id = (long)v, seen = 0; cpu_set_t c; CPU_ZERO(&c); CPU_SET(id, &c); sched_setaffinity(0, sizeof c, &c);
    for (;;) {
        while (atomic_load_explicit(&job, memory_order_acquire) == seen) _mm_pause();
        seen++;
        if (kind == 0) one(id, seed);
        else { long n = 0; for (long i = 0; !atomic_load_explicit(&quit, memory_order_relaxed); i++) n += many(id, i); atomic_fetch_add(&prods, n); }
        atomic_fetch_add_explicit(&done, 1, memory_order_release);
        if (id == 0) return 0;
    }
}
static void start(int k) { kind = k; atomic_store(&done, 0); atomic_fetch_add_explicit(&job, 1, memory_order_release); }
static void experts(unsigned s) { seed = s; start(0); one(0, s); while (atomic_load_explicit(&done, memory_order_acquire) != NT - 1) _mm_pause(); }

enum { L = 40, R1 = 12352, D = 2048, R3 = 5824 };   // recurrent products; its output (2048 x 4096); mixers and shared expert
int main(int argc, char **argv) {
    double secs = argc > 1 ? atof(argv[1]) : 10; const char *what = argc > 2 ? argv[2] : "wcr"; NT = argc > 3 ? atoi(argv[3]) : 6; int from = argc > 4 ? atoi(argv[4]) : 0; setvbuf(stdout, 0, _IOLBF, 0);
    CUdevice d; CUcontext c; CK(cuInit(0)); CK(cuDeviceGet(&d, 0)); CK(cuCtxCreate(&c, CU_CTX_SCHED_SPIN, d));
    nvrtcProgram p; CK(nvrtcCreateProgram(&p, SRC, "k.cu", 0, 0, 0)); const char *o[] = {"--gpu-architecture=compute_75"};
    if (nvrtcCompileProgram(p, 1, o)) { size_t n; nvrtcGetProgramLogSize(p, &n); char *l = malloc(n); nvrtcGetProgramLog(p, l); puts(l); return 1; }
    size_t n; CK(nvrtcGetPTXSize(p, &n)); char *x = malloc(n); CK(nvrtcGetPTX(p, x)); CUmodule m; CK(cuModuleLoadData(&m, x));
    CK(cuModuleGetFunction(&mv, m, "mv")); CK(cuModuleGetFunction(&st, m, "st")); CK(cuModuleGetFunction(&mm, m, "mm")); CK(cuStreamCreate(&S, 0));
    long per = (long)R1 * D + 2L * D * D + (long)R3 * D, out = 248320L * D;
    CUdeviceptr W, O, s, X, Y; CK(cuMemAlloc(&W, per * L)); CK(cuMemAlloc(&O, out)); CK(cuMemAlloc(&s, 30L << 21));
    CK(cuMemAlloc(&X, 512L * 4096)); CK(cuMemAlloc(&Y, 512L * (R1 + 64) * 4));
    CK(cuMemsetD32(W, 0x01020304, per * L / 4)); CK(cuMemsetD32(O, 0x01020304, out / 4)); CK(cuMemsetD32(s, 0, 30L << 19)); CK(cuMemsetD32(X, 0x03030303, 512L * 1024));
    size_t fr, to; cuMemGetInfo(&fr, &to); printf("on the card: %.2f GB of weights, %.2f GB still free\n", (per * L + out) / 1e9, fr / 1e9);
    nexp = (5L << 30) / EXP; ram = mmap(0, nexp * EXP + (2 << 20), 3, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); ram = (void *)(((long)ram + (2 << 20) - 1) & -(2L << 20)); madvise(ram, nexp * EXP, 14);
    memset(ram, 0x35, nexp * EXP);
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(0, &cs); sched_setaffinity(0, sizeof cs, &cs);
    pthread_t th; for (long i = 1; i < NT; i++) pthread_create(&th, 0, worker, (void *)i);
    float *h; CK(cuMemHostAlloc((void **)&h, 8 << 20, 0));
    // handovers alone
    double t = now(); for (int i = 0; i < 4000; i++) { CK(cuMemcpyHtoDAsync(X, h, 8192, S)); CK(cuMemcpyDtoHAsync(h + 4096, Y, 8192, S)); CK(cuStreamSynchronize(S)); }
    printf("a handover there and back (8 KB each way): %.1f us\n", (now() - t) / 4000 * 1e6);
    t = now(); for (int i = 0; i < 40; i++) CK(cuMemcpyHtoDAsync(Y, h, 8 << 20, S)); CK(cuStreamSynchronize(S)); printf("bulk to the card: %.1f GB/s\n", 40 * 8.39e6 / (now() - t) / 1e9);
    // writing, one token a pass
    if (strchr(what, 'w')) for (int mode = from; mode < 3; mode++) {
        double g = 0, e = 0, t0 = now(), mark = t0, lim = mode == 2 ? secs : 4; long k = 0, km = 0; unsigned r = 1;
        while (now() - t0 < lim) {
            for (int l = 0; l < L; l++) {
                double a = now();
                if (mode != 1) {
                    CUdeviceptr w = W + per * l; CK(cuMemcpyHtoDAsync(X, h, 8192, S));
                    domv(w + (long)(R1 + 2 * D) * D, X, Y, R3, D); domv(w, X, Y, R1, D);
                    if (l % 4 != 3) { CUdeviceptr q = s + (long)(l / 4 * 3 + l % 4) * (2 << 20); int z = 1 << 19; void *v[] = {&q, &Y, &z}; go(st, 256, 1, 128, v); }
                    domv(w + (long)R1 * D, X, Y, D, 2 * D);
                    CK(cuMemcpyDtoHAsync(h + 4096, Y, 8192 * 2, S)); CK(cuStreamSynchronize(S));
                }
                double b = now(); g += b - a;
                if (mode != 0) { experts(r += 77777); e += now() - b; }
            }
            if (mode != 1) { double a = now(); domv(O, X, Y, 248320, D); CK(cuMemcpyDtoHAsync(h, Y, 248320 * 4, S)); CK(cuStreamSynchronize(S)); g += now() - a; }
            k++; km++;
            if (now() - mark > 15) { printf("  %3.0f s: %.1f passes/s\n", now() - t0, km / (now() - mark)); mark = now(); km = 0; }
        }
        double q = now() - t0; printf("writing, %s: %.1f ms a pass = %.1f/s (card %.1f ms = %.0f GB/s, processor %.1f ms = %.0f GB/s)\n", mode == 0 ? "card only" : mode == 1 ? "processor only" : "both in turn", q / k * 1e3, k / q, g / k * 1e3, g > 0 ? (per * L + out) / (g / k) / 1e9 : 0, e / k * 1e3, e > 0 ? 8. * L * EXP / (e / k) / 1e9 : 0);
    }
    // reading, 512 tokens a pass: each side's speed alone, then at once
    if (strchr(what, 'r')) for (int mode = from; mode < 3; mode++) {
        if (mode > 0 && !strchr(what, 'c')) break;
        double lim = mode == 2 ? secs : 5, t0 = now(), g = 0, mark = t0; long k = 0, km = 0; atomic_store(&quit, 0); atomic_store(&prods, 0);
        if (mode != 0) start(1);
        while (now() - t0 < lim) {
            if (mode == 1) { struct timespec z = {0, 1000000}; nanosleep(&z, 0); continue; }
            double a = now(); CUdeviceptr w = W + per * (k % L);
            CK(cuMemcpyHtoDAsync(Y, h, 4 << 20, S)); domm(w, X, Y, R1 / 64 * 64, D, 512); domm(w + (long)R1 * D, X, Y, D, 2 * D, 512); domm(w + (long)(R1 + 2 * D) * D, X, Y, R3, D, 512);
            CK(cuMemcpyDtoHAsync(h, Y, 4 << 20, S)); CK(cuStreamSynchronize(S)); g += now() - a; k++; km++;
            if (now() - mark > 15) { printf("  %3.0f s: card %.2f ms a token\n", now() - t0, (now() - mark) / km * L / 512 * 1e3); mark = now(); km = 0; }
        }
        double q = now() - t0; atomic_store(&quit, 1); if (mode != 0) while (atomic_load(&done) != NT - 1) _mm_pause();
        printf("reading, %s:", mode == 0 ? "card only" : mode == 1 ? "processor only" : "both at once");
        if (mode != 1) printf(" card %.2f ms a token (%.0f G products/s)", g / k * L / 512 * 1e3, per * 512. * k / g / 1e9);
        if (mode != 0) { double f = prods / q; printf(" processor %.2f ms a token (%.0f G products/s)", 8. * L * 3145728 / f * 1e3, f / 1e9); }
        puts("");
    }
    return 0;
}
