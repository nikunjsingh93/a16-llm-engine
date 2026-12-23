// Mistral 5 Nano's kernels for an NVIDIA card (the pass is in nano.rs here and in ../nano.rs); scripts/ptx.sh makes nano.ptx of them.
//
// Weights lie as [4 columns][row], 4 int8 in a word, with an f16 scale for every 32 columns of a row as [32 columns][row];
// activations as plain rows, a scale for every 32 columns too. A block of 32 columns gives an exact integer; the blocks are
// added in f32 in order, for each row and token by itself, so the bits do not depend on how many tokens go together.
typedef signed char i8;
typedef unsigned short u16;
#define DV static __device__ __forceinline__
#define G extern "C" __global__
#define R_ __restrict__
#define FOR(i, n) _Pragma("unroll") for (int i = 0; i < (n); i++)
// width, streams; DeltaProduct: heads, steps a token, channels of the convolution, a token's row of products; experts
enum { D = 3072, S = 3, H = 24, R = 3, C = 16896, Y = C + 1536 + 128, NE = 512 };
DV int dp(int a, int b, int c) { int d; asm("dp4a.s32.s32 %0,%1,%2,%3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
DV float half(u16 h) { float f; asm("cvt.f32.f16 %0,%1;" : "=f"(f) : "h"(h)); return f; }
DV float sig(float x) { return 1.f / (1.f + expf(-x)); }
// Over all threads of the block (WP warps of 32): the sums of the M values.
template <int M, int WP> DV void sum(float *v, float (*sh)[M]) {
    FOR(m, M) for (int d = 16; d; d >>= 1) v[m] += __shfl_xor_sync(~0u, v[m], d);
    if (WP == 1) return;
    if ((threadIdx.x & 31) == 0) FOR(m, M) sh[threadIdx.x >> 5][m] = v[m];
    __syncthreads();
    FOR(m, M) { float a = sh[0][m]; for (int w = 1; w < WP; w++) a += sh[w][m]; v[m] = a; }
    __syncthreads();
}
// 32 numbers of one thread as int8, and their scale
DV void put(const float *x, int *q, float *s) {
    float m = 0; FOR(i, 32) m = fmaxf(m, fabsf(x[i]));
    const float k = m > 0 ? 127.f / m : 0.f;
    FOR(i, 8) { int w = 0; FOR(j, 4) w |= ((int)rintf(x[i * 4 + j] * k) & 255) << (8 * j); q[i] = w; }
    *s = m / 127.f;
}

// ---- products ----
// Few tokens: a thread a row.
template <int T> DV void mvt(const int *R_ W, const u16 *R_ ws, const int *R_ X, const float *R_ xs, float *R_ O, int rows, int words, int ys) {
    const int r = blockIdx.x * 256 + threadIdx.x, ns = words / 8;
    if (r >= rows) return;
    float y[T]; FOR(t, T) y[t] = 0;
    const int *w = W + r;
    for (int g = 0; g < ns; g++) {
        int a[T]; FOR(t, T) a[t] = 0;
        FOR(k, 8) { const int z = *w; w += rows; FOR(t, T) a[t] = dp(z, X[t * words + g * 8 + k], a[t]); }
        const float u = half(ws[(size_t)g * rows + r]);
        FOR(t, T) y[t] = fmaf((float)a[t], __fmul_rn(u, xs[t * ns + g]), y[t]);
    }
    FOR(t, T) O[t * ys + r] = y[t];
}
#define MV(T) G void nv_##T(const int *W, const u16 *ws, const int *X, const float *xs, float *O, int rows, int words, int ys) { mvt<T>(W, ws, X, xs, O, rows, words, ys); }
MV(1) MV(2) MV(3) MV(4)
// Many: a block makes 64 rows x 64 tokens, a thread 4 x 4 of them.
G void nm(const int *R_ W, const u16 *R_ ws, const int *R_ X, const float *R_ xs, float *R_ O, int rows, int words, int ys, int n) {
    enum { NR = 64, NT = 64, RR = 4, TT = 4, N = 256 };
    __shared__ int w[8][NR], x[8][NT]; __shared__ float u[NR], v[NT];
    const int id = threadIdx.x, ir = id % 16, it = id / 16, r0 = blockIdx.x * NR, t0 = blockIdx.y * NT, ns = words / 8;
    float y[RR][TT]; FOR(i, RR) FOR(j, TT) y[i][j] = 0;
    for (int g = 0; g < ns; g++) {
        FOR(i, 2) {
            const int j = i * N + id, k = j / 64, c = g * 8 + k, t = t0 + id % 64, r = r0 + id % 64;
            w[k][id % 64] = r < rows ? W[(size_t)c * rows + r] : 0; x[k][id % 64] = t < n ? X[(size_t)t * words + c] : 0;
        }
        if (id < 64) { const int t = t0 + id, r = r0 + id; u[id] = r < rows ? half(ws[(size_t)g * rows + r]) : 0; v[id] = t < n ? xs[t * ns + g] : 0; }
        __syncthreads();
        int a[RR][TT]; FOR(i, RR) FOR(j, TT) a[i][j] = 0;
        FOR(k, 8) {
            int p[RR], q[TT]; FOR(i, RR) p[i] = w[k][ir * RR + i]; FOR(j, TT) q[j] = x[k][it * TT + j];
            FOR(i, RR) FOR(j, TT) a[i][j] = dp(p[i], q[j], a[i][j]);
        }
        FOR(i, RR) FOR(j, TT) y[i][j] = fmaf((float)a[i][j], __fmul_rn(u[ir * RR + i], v[it * TT + j]), y[i][j]);
        __syncthreads();
    }
    FOR(i, RR) FOR(j, TT) { const int r = r0 + ir * RR + i, t = t0 + it * TT + j; if (r < rows && t < n) O[(size_t)t * ys + r] = y[i][j]; }
}
// the router's 512 products (f32): a block has 64 rows and 4 tokens
G void nrt(const float *R_ W, const float *R_ x, float *R_ y, int n) {
    __shared__ float s[64][4];
    const int id = threadIdx.x, r = blockIdx.x * 64 + id, t0 = blockIdx.y * 4; float a[4]; FOR(t, 4) a[t] = 0;
    for (int c = 0; c < D; c += 64) {
        FOR(t, 4) s[id][t] = t0 + t < n ? x[(size_t)(t0 + t) * D + c + id] : 0;
        __syncthreads();
        FOR(k, 64) { const float w = W[(size_t)(c + k) * NE + r]; FOR(t, 4) a[t] = fmaf(w, s[k][t], a[t]); }
        __syncthreads();
    }
    FOR(t, 4) if (t0 + t < n) y[(t0 + t) * NE + r] = a[t];
}

// ---- the streams, [token][stream][D] ----
// q = the streams' sum, weighted, then normed, as int8 (and o, as it is). 96 threads.
G void nread(const float *R_ x, const float *R_ w, const float *R_ norm, float *R_ o, int *R_ q, float *R_ qs) {
    __shared__ float sh[3][1];
    const int t = blockIdx.x, id = threadIdx.x; float v[32], m[1] = {0};
    FOR(i, 32) { const int c = id * 32 + i; float a = 0; FOR(s, S) a = fmaf(x[((size_t)t * S + s) * D + c], w[s], a); v[i] = a; m[0] += a * a; }
    sum<1, 3>(m, sh);
    const float k = 1.f / sqrtf(m[0] / D + 1e-5f);
    FOR(i, 32) { const int c = id * 32 + i; v[i] = v[i] * k * norm[c]; if (o) o[(size_t)t * D + c] = v[i]; }
    put(v, q + (size_t)t * (D / 4) + id * 8, qs + t * (D / 32) + id);
}
// The streams mixed among themselves (w: the 3 x 3 weights, then u's three), plus u (and u2) by each one's weight. 256 threads.
G void nwrite(float *R_ x, const float *R_ w, const float *R_ u, const float *R_ u2) {
    const int t = blockIdx.x, id = threadIdx.x; float *b = x + (size_t)t * S * D;
    FOR(j, 12) {
        const int c = j * 256 + id; float z = u[(size_t)t * D + c], v[S]; if (u2) z += u2[(size_t)t * D + c];
        FOR(s, S) v[s] = b[s * D + c];
        FOR(s, S) { float y = z * w[S * S + s]; FOR(i, S) y = fmaf(v[i], w[s * S + i], y); b[s * D + c] = y; }
    }
}
// q = max(0, 16 tanh(x / 16))^2 as int8: a block of 128 threads has 4096 of a token's `cols`
G void nact(const float *R_ x, int *R_ q, float *R_ qs, int cols) {
    const int g = blockIdx.y * 128 + threadIdx.x; const size_t t = blockIdx.x; float v[32];
    FOR(i, 32) { const float a = 16.f * tanhf(fmaxf(x[t * cols + g * 32 + i], 0.f) * 0.0625f); v[i] = a * a; }
    put(v, q + t * (cols / 4) + g * 8, qs + t * (cols / 32) + g);
}

// ---- Gated DeltaProduct ----
// The causal convolution and SiLU; the query and the three keys of a head of length 1, the last key times the query, the
// values, betas and the first step's alpha. past: the rows of the last three positions p, at p % 3. 128 threads.
G void nconv(const float *R_ big, const float *R_ past, const float *R_ conv, const float *R_ dt, const float *R_ ka, float *R_ QK, float *R_ KQ, float *R_ V, float *R_ AB, int pos0) {
    __shared__ float sh[4][5];
    const int t = blockIdx.x, h = blockIdx.y, id = threadIdx.x; const float *row[4];
    FOR(i, 4) { const int k = t + i - 3; row[i] = k < 0 ? past + (size_t)((pos0 + k + 3) % 3) * C : big + (size_t)k * Y; }
#define CONV(c) ({ float a_ = 0; FOR(i_, 4) a_ += row[i_][c] * conv[(size_t)i_ * C + (c)]; a_ * sig(a_); })
    float z[4], v[5];
    FOR(i, 4) { z[i] = CONV(i * D + h * 128 + id); v[i] = z[i] * z[i]; }
    v[4] = z[0] * z[R];
    sum<5, 4>(v, sh);
    FOR(i, 4) { v[i] = 1.f / sqrtf(v[i] + 1e-6f); QK[(((size_t)t * H + h) * 4 + i) * 128 + id] = z[i] * v[i]; }
    if (id < 64) FOR(j, R) V[(((size_t)t * H + h) * R + j) * 64 + id] = CONV(4 * D + j * 1536 + h * 64 + id);
    if (id == 0) {
        const float *b = big + (size_t)t * Y + C + 1536; float *o = AB + (t * H + h) * 4;
        FOR(j, R) o[j] = sig(b[j * H + h]);
        const float x = b[R * H + h] + dt[h]; o[3] = expf((x > 20 ? x : log1pf(expf(x))) * ka[h]);
        KQ[t * H + h] = v[4] * v[0] * v[R];
    }
}
// S = a S + b (v - a S k) k' three times a token (a is 1 but for the first), then o = S q / sqrt(128). 2 threads a row of S,
// which stays in registers. 128 threads.
G void ndelta(float4 *R_ S0, const float4 *R_ QK, const float *R_ KQ, const float *R_ V, const float *R_ AB, float *R_ O, int n) {
    enum { C4 = 16 };
    __shared__ float4 qk[4][32]; __shared__ float v[R][64];
    const int id = threadIdx.x, h = blockIdx.x, r = id / 2, p = id % 2; float4 *at = S0 + ((size_t)(h * 64 + r) * 2 + p) * C4;
    float4 s[C4]; FOR(i, C4) s[i] = at[i];
    for (int t = 0; t < n; t++) {
        const int th = t * H + h;
        qk[id / 32][id % 32] = QK[(size_t)th * 128 + id];
        FOR(i, 2) { const int j = i * 128 + id; if (j < R * 64) v[j / 64][j % 64] = V[(size_t)th * R * 64 + j]; }
        __syncthreads();
        float e = 0;
        FOR(j, R) {
            float4 k[C4]; float sk = 0;
            FOR(i, C4) { k[i] = qk[1 + j][p * C4 + i]; sk += s[i].x * k[i].x + s[i].y * k[i].y + s[i].z * k[i].z + s[i].w * k[i].w; }
            sk += __shfl_xor_sync(~0u, sk, 1);
            const float al = j ? 1.f : AB[th * 4 + 3];
            e = (v[j][r] - al * sk) * AB[th * 4 + j];
            FOR(i, C4) { s[i].x = al * s[i].x + e * k[i].x; s[i].y = al * s[i].y + e * k[i].y; s[i].z = al * s[i].z + e * k[i].z; s[i].w = al * s[i].w + e * k[i].w; }
        }
        float sq = 0; FOR(i, C4) { const float4 q = qk[0][p * C4 + i]; sq += s[i].x * q.x + s[i].y * q.y + s[i].z * q.z + s[i].w * q.w; }
        sq += __shfl_xor_sync(~0u, sq, 1);
        if (p == 0) O[(size_t)t * 1536 + h * 64 + r] = sq * 0.08838834764831845f;
        __syncthreads();
    }
    FOR(i, C4) at[i] = s[i];
}
// the heads times their gate's SiLU, normed, as int8. 64 threads: a warp makes 32 columns, which share a scale.
G void nout(const float *R_ O, const float *R_ big, const float *R_ norm, i8 *R_ q, float *R_ qs) {
    __shared__ float sh[2][1];
    const int t = blockIdx.x, h = blockIdx.y, id = threadIdx.x, c = h * 64 + id; const float g = big[(size_t)t * Y + C + c];
    float x = O[(size_t)t * 1536 + c] * (g * sig(g)), v[1] = {x * x};
    sum<1, 2>(v, sh);
    x *= norm[c] / sqrtf(v[0] / 64 + 1e-5f);
    float m = fabsf(x); for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, d));
    q[(size_t)t * 1536 + c] = (i8)(int)rintf(x * (m > 0 ? 127.f / m : 0.f));
    if (id % 32 == 0) qs[t * 48 + c / 32] = m / 127.f;
}
