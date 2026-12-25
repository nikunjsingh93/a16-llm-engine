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
enum { D = 3072, S = 3, R = 3, NE = 512, HD = 256, TOP = 2048, PART = 256 };
// what a card with H of the 24 heads has of a token's channels, and of the products they come from
template <int H> struct N { enum { C = H * 704, GA = H * 64, Y = C + GA + (H == 24 ? 128 : 64) }; };
DV int dp(int a, int b, int c) { int d; asm("dp4a.s32.s32 %0,%1,%2,%3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
// A sum of products that starts with ZERO is a number between 2^23 and 2^24 when its bits are read as a float, as long as it stays below
// 2^22: so it becomes one by a subtraction. (The card has few units that turn whole numbers into floats.)
enum { ZERO = 0x4b400000 };
DV float whole(int a) { return __int_as_float(a) - 12582912.f; }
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
// Many: a block makes 64 rows x 16 TT tokens, a thread 4 x TT of them.
template <int TT> DV void mm(const int *R_ W, const u16 *R_ ws, const int *R_ X, const float *R_ xs, float *R_ O, int rows, int words, int ys, int n) {
    enum { NR = 64, NT = 16 * TT, RR = 4, N = 256 };
    __shared__ int w[8][NR], x[8][NT]; __shared__ float u[NR], v[NT];
    const int id = threadIdx.x, ir = id % 16, it = id / 16, r0 = blockIdx.x * NR, t0 = blockIdx.y * NT, ns = words / 8;
    float y[RR][TT]; FOR(i, RR) FOR(j, TT) y[i][j] = 0;
    for (int g = 0; g < ns; g++) {
        FOR(i, 2) { const int j = i * N + id, c = g * 8 + j / NR, r = r0 + j % NR; w[j / NR][j % NR] = r < rows ? W[(size_t)c * rows + r] : 0; }
        FOR(i, TT / 2) { const int j = i * N + id, c = g * 8 + j % 8, t = t0 + j / 8; x[j % 8][j / 8] = t < n ? X[(size_t)t * words + c] : 0; }
        if (id < NR) { const int r = r0 + id; u[id] = r < rows ? half(ws[(size_t)g * rows + r]) : 0; }
        if (id < NT) { const int t = t0 + id; v[id] = t < n ? xs[t * ns + g] : 0; }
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
G void nm_64(const int *W, const u16 *ws, const int *X, const float *xs, float *O, int rows, int words, int ys, int n) { mm<4>(W, ws, X, xs, O, rows, words, ys, n); }
G void nm_128(const int *W, const u16 *ws, const int *X, const float *xs, float *O, int rows, int words, int ys, int n) { mm<8>(W, ws, X, xs, O, rows, words, ys, n); }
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
// The streams mixed among themselves (w: the 3 x 3 weights, then u's three), plus u (and ub, the other card's part, and u2)
// by each one's weight. 256 threads.
G void nwrite(float *R_ x, const float *R_ w, const float *R_ u, const float *R_ ub, const float *R_ u2) {
    const int t = blockIdx.x, id = threadIdx.x; float *b = x + (size_t)t * S * D;
    FOR(j, 12) {
        const int c = j * 256 + id; float z = u[(size_t)t * D + c], v[S]; if (ub) z += ub[(size_t)t * D + c]; if (u2) z += u2[(size_t)t * D + c];
        FOR(s, S) v[s] = b[s * D + c];
        FOR(s, S) { float y = z * w[S * S + s]; FOR(i, S) y = fmaf(v[i], w[s * S + i], y); b[s * D + c] = y; }
    }
}
// u += b, n rows
G void nplus(float *R_ u, const float *R_ b) { const int t = blockIdx.x; for (int c = threadIdx.x; c < D; c += 256) u[(size_t)t * D + c] += b[(size_t)t * D + c]; }
// one stream of x = the rows of u
G void nseed(float *R_ x, const float *R_ u, int s) { const int t = blockIdx.x; for (int c = threadIdx.x; c < D; c += 256) x[((size_t)t * S + s) * D + c] = u[(size_t)t * D + c]; }
// q = max(0, 16 tanh(x / 16))^2 as int8: a block of 64 threads has 2048 of a token's `cols`
G void nact(const float *R_ x, int *R_ q, float *R_ qs, int cols) {
    const int g = blockIdx.y * 64 + threadIdx.x; const size_t t = blockIdx.x; float v[32];
    FOR(i, 32) { const float a = 16.f * tanhf(fmaxf(x[t * cols + g * 32 + i], 0.f) * 0.0625f); v[i] = a * a; }
    put(v, q + t * (cols / 4) + g * 8, qs + t * (cols / 32) + g);
}

// ---- Gated DeltaProduct ----
// The causal convolution and SiLU; the query and the three keys of a head of length 1, the
// values, betas and the first step's alpha. past: the rows of the last positions p, at p % 8. 128 threads.
template <int H> DV void conv_(const float *R_ big, const float *R_ past, const float *R_ conv, const float *R_ dt, const float *R_ ka, float *R_ QK, float *R_ V, float *R_ AB, int pos0) {
    enum { C = N<H>::C, Y = N<H>::Y, G_ = N<H>::GA };
    __shared__ float sh[4][4];
    const int t = blockIdx.x, h = blockIdx.y, id = threadIdx.x; const float *row[4];
    FOR(i, 4) { const int k = t + i - 3; row[i] = k < 0 ? past + (size_t)((pos0 + k + 8) % 8) * C : big + (size_t)k * Y; }
#define CONV(c) ({ float a_ = 0; FOR(i_, 4) a_ += row[i_][c] * conv[(size_t)i_ * C + (c)]; a_ * sig(a_); })
    float z[4], v[4];
    FOR(i, 4) { z[i] = CONV((i * H + h) * 128 + id); v[i] = z[i] * z[i]; }
    sum<4, 4>(v, sh);
    FOR(i, 4) { v[i] = 1.f / sqrtf(v[i] + 1e-6f); QK[(((size_t)t * H + h) * 4 + i) * 128 + id] = z[i] * v[i]; }
    if (id < 64) FOR(j, R) V[(((size_t)t * H + h) * R + j) * 64 + id] = CONV((4 * H) * 128 + (j * H + h) * 64 + id);
    if (id == 0) {
        const float *b = big + (size_t)t * Y + C + G_; float *o = AB + (t * H + h) * 4;
        FOR(j, R) o[j] = sig(b[j * H + h]);
        const float x = b[R * H + h] + dt[h]; o[3] = expf((x > 20 ? x : log1pf(expf(x))) * ka[h]);
    }
}
// S = a S + b (v - a S k) k' three times a token (a is 1 but for the first), then o = S q / sqrt(128). 2 threads a row of S,
// which stays in registers. 128 threads.
template <int H> DV void delta_(float4 *R_ S0, const float4 *R_ QK, const float *R_ V, const float *R_ AB, float *R_ O, int n, float4 *R_ SN) {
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
        if (p == 0) O[(size_t)t * N<H>::GA + h * 64 + r] = sq * 0.08838834764831845f;
        // (as it is after each token but the last, to come back to)
        if (SN && t < n - 1) { float4 *b = SN + (size_t)t * H * 64 * 2 * C4 + ((size_t)(h * 64 + r) * 2 + p) * C4; FOR(i, C4) b[i] = s[i]; }
        __syncthreads();
    }
    FOR(i, C4) at[i] = s[i];
}
// the heads times their gate's SiLU, normed, as int8. 64 threads: a warp makes 32 columns, which share a scale.
template <int H> DV void out_(const float *R_ O, const float *R_ big, const float *R_ norm, i8 *R_ q, float *R_ qs) {
    enum { C = N<H>::C, Y = N<H>::Y, G_ = N<H>::GA };
    __shared__ float sh[2][1];
    const int t = blockIdx.x, h = blockIdx.y, id = threadIdx.x, c = h * 64 + id; const float g = big[(size_t)t * Y + C + c];
    float x = O[(size_t)t * G_ + c] * (g * sig(g)), v[1] = {x * x};
    sum<1, 2>(v, sh);
    x *= norm[c] / sqrtf(v[0] / 64 + 1e-5f);
    float m = fabsf(x); for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, d));
    q[(size_t)t * G_ + c] = (i8)(int)rintf(x * (m > 0 ? 127.f / m : 0.f));
    if (id % 32 == 0) qs[t * (G_ / 32) + c / 32] = m / 127.f;
}
#define GDP(H) \
G void nconv_##H(const float *big, const float *past, const float *conv, const float *dt, const float *ka, float *QK, float *V, float *AB, int pos0) { conv_<H>(big, past, conv, dt, ka, QK, V, AB, pos0); } \
G void ndelta_##H(float4 *S0, const float4 *QK, const float *V, const float *AB, float *O, int n, float4 *SN) { delta_<H>(S0, QK, V, AB, O, n, SN); } \
G void nout_##H(const float *O, const float *big, const float *norm, i8 *q, float *qs) { out_<H>(O, big, norm, q, qs); }
GDP(24) GDP(12)

// ---- attention, 8 query heads and the key/value head they share ----
DV u16 tohalf(float f) { u16 h; asm("cvt.rn.f16.f32 %0,%1;" : "=h"(h) : "f"(f)); return h; }
// The two cards' halves of an int8 matrix (w columns each) side by side; `mine` is half s.
G void njoin(const int *R_ mine, const float *R_ ms, const int *R_ other, const float *R_ os, int *R_ q, float *R_ qs, int w, int s) {
    const int t = blockIdx.x, id = threadIdx.x;
    for (int i = id; i < w / 4; i += 256) { q[(size_t)t * (w / 2) + s * (w / 4) + i] = mine[(size_t)t * (w / 4) + i]; q[(size_t)t * (w / 2) + (1 - s) * (w / 4) + i] = other[(size_t)t * (w / 4) + i]; }
    for (int i = id; i < w / 32; i += 256) { qs[t * (w / 16) + s * (w / 32) + i] = ms[t * (w / 32) + i]; qs[t * (w / 16) + (1 - s) * (w / 32) + i] = os[t * (w / 32) + i]; }
}
// big: a token's [8 queries | key | value | index key]. Key and value go to the caches as f16, the index key normed. In all
// three caches a position is `st` bytes after the one before: between them lie the other layers'. Positions from `lim` on have
// their keys and values in the computer's memory (at K2 and V2, `sh2` bytes apart), and on the card only the index key (IK2, `si`).
#define POS(T, p, i) ((T *)((size_t)(p) + (size_t)(i) * st))
#define FAR(T, p, i, p2, s2) ((i) < lim ? POS(T, p, i) : (T *)((size_t)(p2) + (size_t)((i) - lim) * s2))
// Of the positions from `lim` on, those chosen lately also have key and value on the card's shelf, SHELF places of 1 KB for each
// layer: wh[i - lim] says in which place, or -1. (Only of positions that were chosen: while there are few, all are read.)
enum { YA = 8 * HD + 2 * HD + 128, SHELF = 4096 };
#define NEAR(T, p, i, p2, s2, o) (np > TOP && (i) >= lim && wh[(i) - lim] >= 0 ? (T *)(shelf + (size_t)wh[(i) - lim] * 1024 + (o)) : FAR(T, p, i, p2, s2))
G void nkv(const float *R_ big, const float *R_ kw, const float *R_ kb, u16 *R_ K, u16 *R_ V, float *R_ IK, int pos0, int st, int lim, u16 *R_ K2, u16 *R_ V2, float *R_ IK2, int sh2, int si, int *R_ wh) {
    __shared__ float sh[8][1];
    const int t = blockIdx.x, id = threadIdx.x; const int p = pos0 + t; const float *b = big + (size_t)t * YA + 8 * HD;
    if (id == 0 && p >= lim) wh[p - lim] = -1;
    FAR(u16, K, p, K2, sh2)[id] = tohalf(b[id]); FAR(u16, V, p, V2, sh2)[id] = tohalf(b[HD + id]);
    const bool on = id < 128; const float x = on ? b[2 * HD + id] : 0; float m[1] = {x};
    sum<1, 8>(m, sh);
    const float d = on ? x - m[0] / 128 : 0; float v[1] = {d * d};
    sum<1, 8>(v, sh);
    if (on) FAR(float, IK, p, IK2, si)[id] = d / sqrtf(v[0] / 128 + 1e-6f) * kw[id] + kb[id];
}
// The index's query before its product: x normed (mean and deviation), as int8; and the weights of its 4 heads. 96 threads.
G void nln(const float *R_ x, const float *R_ w, const float *R_ b, const float *R_ proj, int *R_ q, float *R_ qs, float *R_ hw) {
    __shared__ float sh[3][5], s2[3][1];
    const int t = blockIdx.x, id = threadIdx.x; float v[32], m[5] = {0, 0, 0, 0, 0};
    FOR(i, 32) { const int c = id * 32 + i; v[i] = x[(size_t)t * D + c]; m[4] += v[i]; FOR(h, 4) m[h] += v[i] * proj[h * D + c]; }
    sum<5, 3>(m, sh);
    if (id < 4) hw[t * 4 + id] = m[id];
    const float a = m[4] / D; float d[1] = {0};
    FOR(i, 32) { v[i] -= a; d[0] += v[i] * v[i]; }
    sum<1, 3>(d, s2);
    const float k = 1.f / sqrtf(d[0] / D + 1e-6f);
    FOR(i, 32) { const int c = id * 32 + i; v[i] = v[i] * k * w[c] + b[c]; }
    put(v, q + (size_t)t * (D / 4) + id * 8, qs + t * (D / 32) + id);
}
// F[token][position]: over the 4 heads, the sum of the positive products times the head's weight, as an unsigned number of the
// same order. A block has T tokens and goes over `len` positions, P at a time. A thread takes one token and A positions: what
// takes the time is reading the shared memory, and the more a thread does with what it has read, the less of that there is.
template <int T, int P, int A> DV void scores(const float4 *R_ iq, const float *R_ hw, const float4 *R_ IK, unsigned *R_ F, int fs, int pos0, int n, int st, int lim, const float4 *R_ IK2, int si, int t0, int len) {
    enum { PT = P / A, NT = T * PT };
    __shared__ float4 x[P][32], q[T][128];
    const int id = threadIdx.x, u = id / PT, t = t0 + u, end = min(pos0 + n, (int)(blockIdx.x + 1) * len);
    for (int i = id; i < min(n - t0, T) * 128; i += NT) q[i / 128][i % 128] = iq[(size_t)t0 * 128 + i];
    float w[4]; FOR(h, 4) w[h] = t < n ? hw[t * 4 + h] : 0;
    for (int p0 = blockIdx.x * len; p0 < end; p0 += P) {
        for (int i = id; i < P * 32; i += NT) if (p0 + i / 32 < end) x[i / 32][i % 32] = FAR(const float4, IK, p0 + i / 32, IK2, si)[i % 32];
        __syncthreads();
        const int o = id % PT * A;
        if (t < n && p0 + o <= pos0 + t) {
            float a[A][4]; FOR(j, A) FOR(h, 4) a[j][h] = 0;
            for (int c = 0; c < 32; c++) {
                float4 y[A]; FOR(j, A) y[j] = x[o + j][c];
                FOR(h, 4) { const float4 z = q[u][h * 32 + c]; FOR(j, A) a[j][h] += y[j].x * z.x + y[j].y * z.y + y[j].z * z.z + y[j].w * z.w; }
            }
            FOR(j, A) if (p0 + o + j <= pos0 + t) {
                float f = 0; FOR(h, 4) f += fmaxf(a[j][h], 0.f) * w[h];
                const unsigned b = __float_as_int(f + 0.f); F[(size_t)t * fs + p0 + o + j] = b >> 31 ? ~b : b | 0x80000000u;
            }
        }
        __syncthreads();
    }
}
// (for few tokens, 256 threads, and for many, 64)
G void nscore_8(const float4 *iq, const float *hw, const float4 *IK, unsigned *F, int fs, int pos0, int n, int st, int lim, const float4 *IK2, int si, int len) { scores<8, 32, 1>(iq, hw, IK, F, fs, pos0, n, st, lim, IK2, si, blockIdx.y * 8, len); }
G void nscore_16(const float4 *R_ iq, const float *R_ hw, const float4 *R_ IK, unsigned *R_ F, int fs, int pos0, int n, int st, int lim, const float4 *R_ IK2, int si, int len) {
    enum { T = 16, P = 128, A = 4, B = 2, W = 8 };
    __shared__ float4 x[P][W], q[T * 4][W];
    const int id = threadIdx.x, o = id % (P / A) * A, u = id / (P / A) * B, end = min(pos0 + n, (int)(blockIdx.x + 1) * len);
    float w[B][4]; FOR(k, B) FOR(h, 4) w[k][h] = u + k < n ? hw[(u + k) * 4 + h] : 0;
    for (int p0 = blockIdx.x * len; p0 < end; p0 += P) {
        float a[A][B][4]; FOR(j, A) FOR(k, B) FOR(h, 4) a[j][k][h] = 0;
        for (int e = 0; e < 32; e += W) {
            FOR(i, 4) { const int j = i * 256 + id, p = p0 + j / W; if (p < end) x[j / W][j % W] = FAR(const float4, IK, p, IK2, si)[e + j % W]; }
            FOR(i, 2) { const int j = i * 256 + id, v = j / W; if (v / 4 < n) q[v][j % W] = iq[v * 32 + e + j % W]; }
            __syncthreads();
            if (u < n && p0 + o < end) for (int c = 0; c < W; c++) {
                float4 y[A]; FOR(j, A) y[j] = x[o + j][c];
                FOR(k, B) FOR(h, 4) { const float4 z = q[(u + k) * 4 + h][c]; FOR(j, A) a[j][k][h] += y[j].x * z.x + y[j].y * z.y + y[j].z * z.z + y[j].w * z.w; }
            }
            __syncthreads();
        }
        FOR(k, B) FOR(j, A) { const int t = u + k, p = p0 + o + j; if (t < n && p < end && p <= pos0 + t) {
            float f = 0; FOR(h, 4) f += fmaxf(a[j][k][h], 0.f) * w[k][h];
            const unsigned b = __float_as_int(f + 0.f); F[(size_t)t * fs + p] = b >> 31 ? ~b : b | 0x80000000u;
        } }
    }
}
// The TOP best positions of each token, in order; of equal ones the first. NT threads. Where the last one lies is counted out
// in 1,024 bins between the smallest and the largest score, then in the bin itself, whose numbers mostly fit in `v`.
template <int NT> DV void picks(const unsigned *R_ F, int *R_ sel, int fs, int pos0) {
    enum { LIST = 3072 };
    __shared__ int h[1024], c[NT]; __shared__ unsigned v[LIST]; __shared__ unsigned r[2]; __shared__ int nv;
    const int t = blockIdx.x, id = threadIdx.x, np = pos0 + t + 1; const unsigned *f = F + (size_t)t * fs;
    if (np <= TOP) return;
    if (id == 0) { r[0] = ~0u; r[1] = 0; }
    unsigned lo = ~0u, hi = 0;
    for (int i = id; i < np; i += NT) { const unsigned k = f[i]; lo = min(lo, k); hi = max(hi, k); }
    __syncthreads();
    atomicMin(&r[0], lo); atomicMax(&r[1], hi); __syncthreads();
    lo = r[0]; hi = r[1];
    int need = TOP; bool some = false;
    // the last one lies in lo..=hi, as number `need` from above
    while (lo < hi) {
        const int sh = max(0, 22 - __clz(hi - lo));
        for (int i = id; i < 1024; i += NT) h[i] = 0;
        __syncthreads();
        if (some) { for (int i = id; i < nv; i += NT) if (v[i] >= lo && v[i] <= hi) atomicAdd(&h[(hi - v[i]) >> sh], 1); }
        else for (int i = id; i < np; i += NT) { const unsigned k = f[i]; if (k >= lo && k <= hi) atomicAdd(&h[(hi - k) >> sh], 1); }
        __syncthreads();
        int b = 0; while (need > h[b]) need -= h[b++];
        const int in = h[b];
        hi -= (unsigned)b << sh; if (hi - lo >> sh) lo = hi - ((1u << sh) - 1);
        __syncthreads();
        if (!some && lo < hi && in <= LIST) {
            if (id == 0) nv = 0;
            __syncthreads();
            for (int i = id; i < np; i += NT) { const unsigned k = f[i]; if (k >= lo && k <= hi) v[atomicAdd(&nv, 1)] = k; }
            __syncthreads();
            some = true;
        }
    }
    const unsigned pre = lo;
    // each thread has a stretch of positions: how many of it are better, how many alike, and so where they go
    const int len = (np + NT - 1) / NT, a = min(np, id * len), z = min(np, a + len); int g = 0, e = 0;
    for (int i = a; i < z; i++) { g += f[i] > pre; e += f[i] == pre; }
    h[id] = g; c[id] = e;
    for (int d = 1; d < NT; d *= 2) {
        __syncthreads();
        const int x = id >= d ? h[id - d] : 0, y = id >= d ? c[id - d] : 0;
        __syncthreads();
        h[id] += x; c[id] += y;
    }
    g = h[id] - g; e = c[id] - e;
    for (int i = a; i < z; i++) {
        if (f[i] > pre) sel[t * TOP + g++ + min(e, need)] = i;
        else if (f[i] == pre) { if (e < need) sel[t * TOP + g + e] = i; e++; }
    }
}
// (for few tokens, and for many)
G void npick_8(const unsigned *F, int *sel, int fs, int pos0) { picks<1024>(F, sel, fs, pos0); }
G void npick_16(const unsigned *F, int *sel, int fs, int pos0) { picks<256>(F, sel, fs, pos0); }
// The shelf, before a pass's tokens read keys and values: which positions they chose (want: `turn`, a number of its own for each time) ...
G void nwant(const int *R_ sel, int *R_ want, int pos0, int lim, int turn) {
    const int t = blockIdx.x; if (pos0 + t + 1 <= TOP) return;
    for (int i = threadIdx.x; i < TOP; i += 256) { const int p = sel[t * TOP + i] - lim; if (p >= 0) want[p] = turn; }
}
// ... places for those not there, first where nothing was read lately (own: whose a place is; when it was last read; where the search
// goes on), and a list of what to bring: how many, the positions, the places. One block. For what finds no place wh stays -1 ...
G void nshelf(const int *R_ want, int *R_ wh, int *R_ own, int *R_ list, int np, int turn, int old) {
    __shared__ unsigned m[8]; __shared__ int n; int *used = own + SHELF;
    const int id = threadIdx.x, w = id / 32, hand = own[2 * SHELF];
    if (id == 0) n = 0;
    __syncthreads();
    for (int i = id; i < np; i += 256) if (want[i] == turn) { const int s = wh[i]; if (s >= 0) used[s] = turn; else { const int k = atomicAdd(&n, 1); if (k < SHELF) list[1 + k] = i; } }
    __syncthreads();
    const int all = min(n, (int)SHELF); int got = 0, to = hand;
    for (int r = 0; r < 2; r++) for (int j = 0; j < SHELF && got < all; j += 256) {
        const int s = (hand + j + id) % SHELF; const bool on = r ? used[s] != turn : turn - used[s] > old;
        const unsigned b = __ballot_sync(~0u, on);
        __syncthreads();
        if (id % 32 == 0) m[w] = b;
        __syncthreads();
        int k = got + __popc(b & ((1u << id % 32) - 1)); FOR(i, 8) { if (i < w) k += __popc(m[i]); got += __popc(m[i]); }
        if (on && k < all) {
            const int p = list[1 + k], q = own[s];
            if (q >= 0 && wh[q] == s) wh[q] = -1;
            own[s] = p; used[s] = turn; wh[p] = s; list[1 + SHELF + k] = s;
        }
        if (r == 0) to = (hand + j + 256) % SHELF;
    }
    __syncthreads();
    if (id == 0) { list[0] = min(got, all); own[2 * SHELF] = to; }
}
// ... or, in a long pass, the places of all layers one after the other (`most`), for this layer's turn only ...
G void nshelves(const int *R_ want, int *R_ wh, int *R_ list, int np, int turn, int most) {
    __shared__ int n; const int id = threadIdx.x;
    if (id == 0) n = 0;
    __syncthreads();
    for (int i = id; i < np; i += 256) if (want[i] == turn) { const int k = atomicAdd(&n, 1); wh[i] = k < most ? k : -1; if (k < most) { list[1 + k] = i; list[1 + most + k] = k; } }
    __syncthreads();
    if (id == 0) list[0] = min(n, most);
}
// ... and brings it: 32 positions a block, a warp reads 512 bytes at once.
G void nbring(const int *R_ list, const u16 *R_ K2, char *R_ shelf, int sh2, int most) {
    const int id = threadIdx.x, n = list[0];
    FOR(j, 8) {
        const int k = blockIdx.x * 32 + j * 4 + id / 64; if (k >= n) return;
        ((uint4 *)(shelf + (size_t)list[1 + most + k] * 1024))[id % 64] = ((const uint4 *)((size_t)K2 + (size_t)list[1 + k] * sh2))[id % 64];
    }
}
// Scores of the 8 queries against a part's 256 positions, 32 a warp: the warp reads a position's 512 bytes at once. And
// each head's largest.
G void nkeys(const float *R_ big, const u16 *R_ K, const int *R_ sel, float *R_ W, float *R_ M, int pos0, int st, int lim, const u16 *R_ K2, int sh2, const int *R_ wh, const char *R_ shelf) {
    __shared__ float sh[8][8];
    const int t = blockIdx.x, pt = blockIdx.y, id = threadIdx.x, c = id % 32, np = pos0 + t + 1, cnt = min(np, (int)TOP); const float *q = big + (size_t)t * YA; float y[8][8], m[8];
    FOR(h, 8) { m[h] = -1e30f; FOR(i, 8) y[h][i] = q[h * HD + c * 8 + i]; }
    for (int j = 0; j < 32; j++) {
        const int i = pt * PART + id / 32 * 32 + j; if (i >= cnt) break;
        const int p = np > TOP ? sel[t * TOP + i] : i; const uint4 k = NEAR(const uint4, K, p, K2, sh2, 0)[c]; const unsigned w[4] = {k.x, k.y, k.z, k.w};
        float a[8]; FOR(h, 8) a[h] = 0;
        FOR(e, 4) { const float lo = half((u16)w[e]), hi = half((u16)(w[e] >> 16)); FOR(h, 8) a[h] = fmaf(hi, y[h][e * 2 + 1], fmaf(lo, y[h][e * 2], a[h])); }
        FOR(h, 8) for (int d = 16; d; d >>= 1) a[h] += __shfl_xor_sync(~0u, a[h], d);
        FOR(h, 8) m[h] = fmaxf(m[h], a[h]);
        if (c < 8) W[((size_t)t * TOP + i) * 8 + c] = a[c];
    }
    if (c == 0) FOR(h, 8) sh[id / 32][h] = m[h];
    __syncthreads();
    if (id < 8) { float a = sh[0][id]; for (int w = 1; w < 8; w++) a = fmaxf(a, sh[w][id]); M[(t * 8 + pt) * 8 + id] = a; }
}
// a part's sums: the weights (not yet divided by their sum), and the values times them
G void nvals(const u16 *R_ V, const int *R_ sel, const float *R_ W, const float *R_ M, float *R_ PO, float *R_ PS, int pos0, int st, int lim, const u16 *R_ V2, int sh2, const int *R_ wh, const char *R_ shelf) {
    __shared__ float sh[8][32][32], sw[8][8];
    const int t = blockIdx.x, pt = blockIdx.y, id = threadIdx.x, c = id % 32, np = pos0 + t + 1, cnt = min(np, (int)TOP); float o[8][8], m[8], s[8];
    FOR(h, 8) { s[h] = 0; m[h] = -1e30f; for (int i = 0; i * PART < cnt; i++) m[h] = fmaxf(m[h], M[(t * 8 + i) * 8 + h]); FOR(i, 8) o[h][i] = 0; }
    for (int j = 0; j < 32; j++) {
        const int i = pt * PART + id / 32 * 32 + j; if (i >= cnt) break;
        const int p = np > TOP ? sel[t * TOP + i] : i; const uint4 k = NEAR(const uint4, V, p, V2, sh2, 512)[c]; const unsigned w[4] = {k.x, k.y, k.z, k.w};
        float x[8]; FOR(e, 4) { x[e * 2] = half((u16)w[e]); x[e * 2 + 1] = half((u16)(w[e] >> 16)); }
        FOR(h, 8) { const float a = expf((W[((size_t)t * TOP + i) * 8 + h] - m[h]) * 0.0625f); s[h] += a; FOR(e, 8) o[h][e] = fmaf(a, x[e], o[h][e]); }
    }
    if (c == 0) FOR(h, 8) sw[id / 32][h] = s[h];
    FOR(r, 2) {
        FOR(h, 4) FOR(e, 8) sh[id / 32][c][h * 8 + e] = o[r * 4 + h][e];
        __syncthreads();
        // (a thread adds up 4 of the 1,024 numbers)
        FOR(i, 4) { const int k = id * 4 + i; float a = sh[0][k / 32][k % 32]; for (int w = 1; w < 8; w++) a += sh[w][k / 32][k % 32]; PO[((size_t)(t * 8 + pt) * 8 + r * 4 + k % 32 / 8) * HD + k / 32 * 8 + k % 8] = a; }
        __syncthreads();
    }
    if (id < 8) { float a = sw[0][id]; for (int w = 1; w < 8; w++) a += sw[w][id]; PS[(t * 8 + pt) * 8 + id] = a; }
}
G void nato(const float *R_ PO, const float *R_ PS, i8 *R_ q, float *R_ qs, int pos0) {
    const int t = blockIdx.x, h = blockIdx.y, id = threadIdx.x, cnt = min(pos0 + t + 1, (int)TOP); float a = 0, w = 0;
    for (int i = 0; i * PART < cnt; i++) { a += PO[((size_t)(t * 8 + i) * 8 + h) * HD + id]; w += PS[(t * 8 + i) * 8 + h]; }
    a /= w;
    float m = fabsf(a); for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, d));
    q[(size_t)t * 8 * HD + h * HD + id] = (i8)(int)rintf(a * (m > 0 ? 127.f / m : 0.f));
    if (id % 32 == 0) qs[t * 64 + h * 8 + id / 32] = m / 127.f;
}

// ---- routed experts, with the very bits the processor gives (b32.rs, `act` and `add` in nano.rs) ----
// Weights: for a block of 32 columns all rows' 16 bytes of 4-bit numbers (columns 0..16 the low halves, 16..32 the high),
// one block after the other; then the exponents, a byte each, alike.
DV unsigned prmt(unsigned a, unsigned b, unsigned s) { unsigned d; asm("prmt.b32 %0,%1,%2,%3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
// twice what the four numbers in bits 0..4 of w's bytes mean, as int8
DV int fp4(unsigned w) {
    w &= 0x0f0f0f0fu; w |= w >> 4; w = w & 0xffu | w >> 8 & 0xff00u;
    const unsigned s = w & 0x7777u, m = prmt(0xff00u, 0, w >> 3 & 0x1111u);
    return prmt(0x03020100u, 0x0c080604u, s) & ~m | prmt(0xfdfeff00u, 0xf4f8fafcu, s) & m;
}
DV float exp2half(unsigned e) { return __int_as_float(e >= 2 ? (int)((e - 1) << 23) : 0x00200000 << e); }
DV float expx(float x) {
    x = fmaxf(fminf(x, 88.f), -87.f);
    const float n = rintf(x * 1.44269504088896340736f); float r = fmaf(-n, 0.69314575f, x); r = fmaf(-n, 1.4286068e-6f, r);
    float p = 1.9875691e-4f * 7.f;
    p = fmaf(p, r, 8.333333e-3f); p = fmaf(p, r, 4.1666666e-2f); p = fmaf(p, r, 1.6666667e-1f); p = fmaf(p, r, 0.5f); p = fmaf(p, r, 1.f); p = fmaf(p, r, 1.f);
    return __int_as_float(__float_as_int(p) + ((int)n << 23));
}
// The products of row r with T vectors: four threads of a warp have it, each two of the processor's eight sums. All four get
// the results. x: rows of nb blocks, the vectors at places `at`.
template <int T> DV void four(const unsigned char *R_ W, const int *R_ x, const float *R_ xs, const int *at, int rows, int nb, int r, int k, float *o) {
    const unsigned *w = (const unsigned *)W + (size_t)r * 4 + k; const unsigned char *e = W + (size_t)rows * nb * 16 + r; float a[T], b[T];
    FOR(t, T) a[t] = b[t] = 0;
    for (int g = 0; g < nb; g++, w += rows * 4, e += rows) {
        const unsigned v = *w; const int l = fp4(v), h = fp4(v >> 4); const float u = exp2half(*e);
        FOR(t, T) {
            const int *q = x + ((size_t)at[t] * nb + g) * 8 + k; const float s = __fmul_rn(u, xs[at[t] * nb + g]);
            a[t] = fmaf(whole(dp(l, q[0], ZERO)), s, a[t]); b[t] = fmaf(whole(dp(h, q[4], ZERO)), s, b[t]);
        }
    }
    FOR(t, T) { float c = a[t] + b[t]; c += __shfl_xor_sync(~0u, c, 1); c += __shfl_xor_sync(~0u, c, 2); o[t] = c; }
}
// An expert and up to four of the tokens that want it, with its weight for each. u: the place of the first one's middle.
struct Job { const unsigned char *w; int n, u, t[4]; float by[4]; };
template <int T> DV void one_(const Job &J, const int *R_ x, const float *R_ xs, int *R_ q, float *R_ qs) {
    enum { ROWS = 4096, IN = 768 };
    __shared__ float y[T][64];
    const int id = threadIdx.x, r = blockIdx.x * 64 + id / 4; float v[T];
    four<T>(J.w, x, xs, J.t, ROWS, IN / 32, r, id & 3, v);
    if ((id & 3) == 0) FOR(t, T) { const float e = expx(fmaxf(v[t], 0.f) * 0.125f), u = (e - 1.f) / (e + 1.f) * 16.f; y[t][id / 4] = u * u; }
    __syncthreads();
    if (id < 2 * T) { const int t = id / 2, h = id & 1; float z[32]; FOR(i, 32) z[i] = y[t][h * 32 + i]; put(z, q + (size_t)(J.u + t) * (ROWS / 4) + blockIdx.x * 16 + h * 8, qs + (J.u + t) * (ROWS / 32) + blockIdx.x * 2 + h); }
}
template <int T> DV void two_(const Job &J, const int *R_ q, const float *R_ qs, long long *R_ acc) {
    enum { ROWS = 768, IN = 4096 };
    const int id = threadIdx.x, r = blockIdx.x * 64 + id / 4; float v[T]; int at[T]; FOR(t, T) at[t] = J.u + t;
    four<T>(J.w + (size_t)ROWS * IN / 32 * 17, q, qs, at, ROWS, IN / 32, r, id & 3, v);
    if ((id & 3) == 0) FOR(t, T) atomicAdd((unsigned long long *)&acc[(size_t)J.t[t] * ROWS + r], (unsigned long long)(long long)((double)(v[t] * J.by[t]) * 4294967296.0));
}
// The first product and what follows it, as int8. 256 threads have 64 rows.
G void nx1(const Job *R_ J, const int *R_ x, const float *R_ xs, int *R_ q, float *R_ qs) {
    const Job &j = J[blockIdx.y];
    if (j.n == 1) one_<1>(j, x, xs, q, qs); else if (j.n == 2) one_<2>(j, x, xs, q, qs); else if (j.n == 3) one_<3>(j, x, xs, q, qs); else one_<4>(j, x, xs, q, qs);
}
// The second, times the expert's weight, added to its token's sums (whole numbers of 2^-32).
G void nx2(const Job *R_ J, const int *R_ q, const float *R_ qs, long long *R_ acc) {
    const Job &j = J[blockIdx.y];
    if (j.n == 1) two_<1>(j, q, qs, acc); else if (j.n == 2) two_<2>(j, q, qs, acc); else if (j.n == 3) two_<3>(j, q, qs, acc); else two_<4>(j, q, qs, acc);
}
// The same for up to eight tokens, with the same bits: a thread has four rows at once (and of each two of the eight sums), so that it reads
// a token's numbers once for all four. 64 threads have 64 rows.
struct Wide { const unsigned char *w; int n, u, t[8]; float by[8]; };
template <int T> DV void eight(const unsigned char *R_ W, const int *R_ x, const float *R_ xs, const int *at, int rows, int nb, int r, int k, float (*o)[T]) {
    const unsigned *w = (const unsigned *)W + (size_t)r * 4 + k, *e = (const unsigned *)(W + (size_t)rows * nb * 16 + r); float a[4][T], b[4][T];
    FOR(i, 4) FOR(t, T) a[i][t] = b[i][t] = 0;
    for (int g = 0; g < nb; g++, w += rows * 4, e += rows / 4) {
        int l[4], h[4]; float u[4]; const unsigned c = *e;
        FOR(i, 4) { const unsigned v = w[i * 4]; l[i] = fp4(v); h[i] = fp4(v >> 4); u[i] = exp2half(c >> (8 * i) & 255); }
        FOR(t, T) {
            const int *q = x + ((size_t)at[t] * nb + g) * 8 + k; const int p0 = q[0], p1 = q[4]; const float z = xs[at[t] * nb + g];
            FOR(i, 4) { const float s = __fmul_rn(u[i], z); a[i][t] = fmaf(whole(dp(l[i], p0, ZERO)), s, a[i][t]); b[i][t] = fmaf(whole(dp(h[i], p1, ZERO)), s, b[i][t]); }
        }
    }
    FOR(i, 4) FOR(t, T) { float c = a[i][t] + b[i][t]; c += __shfl_xor_sync(~0u, c, 1); c += __shfl_xor_sync(~0u, c, 2); o[i][t] = c; }
}
template <int T> DV void wone(const Wide &J, const int *R_ x, const float *R_ xs, int *R_ q, float *R_ qs) {
    enum { ROWS = 4096, IN = 768 };
    __shared__ float y[T][64];
    const int id = threadIdx.x, k = id & 3; float v[4][T]; int at[T]; FOR(t, T) at[t] = J.t[t < J.n ? t : 0];
    eight<T>(J.w, x, xs, at, ROWS, IN / 32, blockIdx.x * 64 + id / 4 * 4, k, v);
    FOR(t, T) { float z = 0; FOR(i, 4) if (i == k) z = v[i][t]; const float e = expx(fmaxf(z, 0.f) * 0.125f), u = (e - 1.f) / (e + 1.f) * 16.f; y[t][id] = u * u; }
    __syncthreads();
    const int t = id / 2, h = id % 2;
    if (t < min(T, J.n)) { float z[32]; FOR(i, 32) z[i] = y[t][h * 32 + i]; put(z, q + (size_t)(J.u + t) * (ROWS / 4) + blockIdx.x * 16 + h * 8, qs + (J.u + t) * (ROWS / 32) + blockIdx.x * 2 + h); }
}
template <int T> DV void wtwo(const Wide &J, const int *R_ q, const float *R_ qs, long long *R_ acc) {
    enum { ROWS = 768, IN = 4096 };
    const int id = threadIdx.x, k = id & 3; float v[4][T]; int at[T]; FOR(t, T) at[t] = J.u + (t < J.n ? t : 0);
    eight<T>(J.w + (size_t)ROWS * IN / 32 * 17, q, qs, at, ROWS, IN / 32, blockIdx.x * 64 + id / 4 * 4, k, v);
    FOR(t, T) if (t < J.n) { float z = 0; FOR(i, 4) if (i == k) z = v[i][t]; atomicAdd((unsigned long long *)&acc[(size_t)J.t[t] * ROWS + blockIdx.x * 64 + id], (unsigned long long)(long long)((double)(z * J.by[t]) * 4294967296.0)); }
}
G void nw1(const Wide *R_ J, const int *R_ x, const float *R_ xs, int *R_ q, float *R_ qs) {
    const Wide &j = J[blockIdx.y];
    if (j.n == 1) wone<1>(j, x, xs, q, qs); else if (j.n == 2) wone<2>(j, x, xs, q, qs); else if (j.n <= 4) wone<4>(j, x, xs, q, qs); else wone<8>(j, x, xs, q, qs);
}
G void nw2(const Wide *R_ J, const int *R_ q, const float *R_ qs, long long *R_ acc) {
    const Wide &j = J[blockIdx.y];
    if (j.n == 1) wtwo<1>(j, q, qs, acc); else if (j.n == 2) wtwo<2>(j, q, qs, acc); else if (j.n <= 4) wtwo<4>(j, q, qs, acc); else wtwo<8>(j, q, qs, acc);
}
// An expert as the file has it (its two products from bytes a and b of `raw` on) laid out as above.
G void nlay(const unsigned char *R_ raw, unsigned char *R_ W, int a, int b) {
    enum { N = 4096 * 768 / 32 };
    for (int i = blockIdx.x * 256 + threadIdx.x; i < 2 * N; i += gridDim.x * 256) {
        const int h = i >= N, k = h ? i - N : i, rows = h ? 768 : 4096, nb = h ? 128 : 24, r = k / nb, g = k % nb; const unsigned char *s = raw + (h ? b : a) + (size_t)k * 17; unsigned char *o = W + (h ? N * 17 : 0);
        o[(size_t)N * 16 + (size_t)g * rows + r] = s[0];
        uint4 v; unsigned *u = &v.x; FOR(j, 4) u[j] = s[1 + j * 4] | s[2 + j * 4] << 8 | s[3 + j * 4] << 16 | (unsigned)s[4 + j * 4] << 24;
        ((uint4 *)o)[(size_t)g * rows + r] = v;
    }
}
G void nzero(long long *R_ a, int n) { for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) a[i] = 0; }

// ---- pictures (nanoeye.rs) ----
enum { EN = 2048, EH = 128 };
// y[t][r] = the sum over c of x[t][c] w[r][c] (TR: w[c][r]), all f32. A block's IR x IT threads make RR x TT each.
template <int TR, int RR, int IR, int TT, int IT> DV void egemm(const float *R_ w, const float *R_ x, float *R_ y, int rows, int cols, int n, int ws, int xs, int ys) {
    enum { K = 8, NR = RR * IR, NT = TT * IT, N = IR * IT };
    __shared__ float sw[K][NR], sx[K][NT];
    const int id = threadIdx.x, ir = id % IR, it = id / IR, r0 = blockIdx.x * NR, t0 = blockIdx.y * NT; float a[RR][TT];
    FOR(i, RR) FOR(j, TT) a[i][j] = 0;
    for (int c0 = 0; c0 < cols; c0 += K) {
        FOR(i, K * NR / N) { const int j = i * N + id, r = r0 + j / K, c = c0 + j % K; sw[j % K][j / K] = r < rows && c < cols ? w[TR ? (size_t)c * ws + r : (size_t)r * ws + c] : 0; }
        FOR(i, K * NT / N) { const int j = i * N + id, t = t0 + j / K, c = c0 + j % K; sx[j % K][j / K] = t < n && c < cols ? x[(size_t)t * xs + c] : 0; }
        __syncthreads();
        FOR(k, K) {
            float p[RR], q[TT]; FOR(i, RR) p[i] = sw[k][ir * RR + i]; FOR(i, TT) q[i] = sx[k][it * TT + i];
            FOR(i, RR) FOR(j, TT) a[i][j] = fmaf(p[i], q[j], a[i][j]);
        }
        __syncthreads();
    }
    FOR(i, RR) FOR(j, TT) { const int r = r0 + ir * RR + i, t = t0 + it * TT + j; if (r < rows && t < n) y[(size_t)t * ys + r] = a[i][j]; }
}
G void escore(const float *w, const float *x, float *y, int rows, int cols, int n, int ws, int xs, int ys) { egemm<0, 4, 16, 8, 16>(w, x, y, rows, cols, n, ws, xs, ys); }
G void eval(const float *w, const float *x, float *y, int rows, int cols, int n, int ws, int xs, int ys) { egemm<1, 4, 16, 8, 16>(w, x, y, rows, cols, n, ws, xs, ys); }
// a patch's row normed, times w. 64 threads.
G void enorm(const float *x, const float *R_ w, float *o) {
    __shared__ float sh[2][1];
    const int t = blockIdx.x, id = threadIdx.x; float v[32], m[1] = {0};
    FOR(i, 32) { v[i] = x[(size_t)t * EN + id * 32 + i]; m[0] += v[i] * v[i]; }
    sum<1, 2>(m, sh);
    const float k = 1.f / sqrtf(m[0] / EN + 1e-5f);
    FOR(i, 32) { v[i] = v[i] * k * w[id * 32 + i]; o[(size_t)t * EN + id * 32 + i] = v[i]; }
}
// The queries and keys turned by their patch's place, in pairs of neighbours: a head's first half by the line, the other by
// the column.
G void eturn(float *R_ z, int pw) {
    const int t = blockIdx.x, id = threadIdx.x; float *b = z + (size_t)t * 3 * EN;
    const int k = id % 64, i = k % 32; const float by = (float)(k < 32 ? t / pw : t % pw) * powf(10000.f, -(float)(4 * i + (k < 32 ? 0 : 2)) / EH), c = cosf(by), s = sinf(by);
    for (int h = id / 64; h < 32; h += 2) { float *p = b + h * EH + 2 * k; const float x = p[0], y = p[1]; p[0] = x * c - y * s; p[1] = x * s + y * c; }
}
// a softmax over the n scores of a patch
G void esoft(float *R_ s, int n) {
    __shared__ float sh[8][1], s2[8]; const int id = threadIdx.x; float *p = s + (size_t)blockIdx.x * n, m = -1e30f, a[1] = {0};
    for (int i = id; i < n; i += 256) m = fmaxf(m, p[i]);
    for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, d));
    if (id % 32 == 0) s2[id / 32] = m;
    __syncthreads();
    FOR(w, 8) m = fmaxf(m, s2[w]);
    for (int i = id; i < n; i += 256) { const float e = expf((p[i] - m) * 0.08838834764831845f); p[i] = e; a[0] += e; }
    sum<1, 8>(a, sh);
    const float k = 1.f / a[0];
    for (int i = id; i < n; i += 256) p[i] *= k;
}
G void eadd(float *R_ x, const float *R_ y) { FOR(j, 16) { const size_t i = (size_t)blockIdx.x * EN + j * 128 + threadIdx.x; x[i] += y[i]; } }
// a cell's 2 x 2 patches, `pw` of these a line: each channel's four numbers together
G void emerge(const float *R_ y, float *R_ o, int pw) {
    const int b = blockIdx.x, cx = b % (pw / 2), cy = b / (pw / 2);
    FOR(j, 32) { const int i = j * 256 + threadIdx.x, k = i % 4; o[(size_t)b * 4 * EN + i] = y[((size_t)(2 * cy + k / 2) * pw + 2 * cx + k % 2) * EN + i / 4]; }
}
// o = the int8 matrix (as for `nm`) times rows of f32, which are not rounded here: a block has 128 rows of it
// and 128 of x, as the card's memory is what they wait for
G void efull(const int *R_ W, const u16 *R_ ws, const float *R_ x, float *R_ O, int rows, int cols, int xs, int ys, int n) {
    enum { NR = 128, NT = 128, RR = 8, TT = 8 };
    __shared__ float w[8][NR], s[8][NT];
    const int id = threadIdx.x, ir = id % 16, it = id / 16, r0 = blockIdx.x * NR, t0 = blockIdx.y * NT;
    float y[RR][TT]; FOR(i, RR) FOR(j, TT) y[i][j] = 0;
    for (int g = 0; g < cols / 8; g++) {
        // (8 columns: two words of a row)
        const int c = id % 128, k = id / 128, r = r0 + c; const int z = r < rows ? W[(size_t)(g * 2 + k) * rows + r] : 0; const float u = r < rows ? half(ws[(size_t)(g / 4) * rows + r]) : 0;
        FOR(b, 4) w[k * 4 + b][c] = (float)(i8)(z >> (8 * b)) * u;
        FOR(i, 4) { const int j = i * 256 + id, t = t0 + j / 8; s[j % 8][j / 8] = t < n ? x[(size_t)t * xs + g * 8 + j % 8] : 0; }
        __syncthreads();
        FOR(k, 8) {
            float p[RR], q[TT]; FOR(i, RR) p[i] = w[k][ir * RR + i]; FOR(j, TT) q[j] = s[k][it * TT + j];
            FOR(i, RR) FOR(j, TT) y[i][j] = fmaf(p[i], q[j], y[i][j]);
        }
        __syncthreads();
    }
    FOR(i, RR) FOR(j, TT) { const int r = r0 + ir * RR + i, t = t0 + it * TT + j; if (r < rows && t < n) O[(size_t)t * ys + r] = y[i][j]; }
}
// the feed-forward's middle, [gate | up] in a row: SiLU(gate) times up, where gate was. 256 threads.
G void eswi(float *R_ x, int cols) { float *p = x + (size_t)blockIdx.x * 2 * cols; for (int i = threadIdx.x; i < cols; i += 256) p[i] = p[i] * sig(p[i]) * p[cols + i]; }
G void egelu(float *R_ x, int cols) { float *p = x + (size_t)blockIdx.x * cols; for (int i = threadIdx.x; i < cols; i += 256) { const float a = p[i]; p[i] = a * sig(2 * 0.79788456f * a * (1 + 0.044715f * a * a)); } }
