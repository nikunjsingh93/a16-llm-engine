// The kernels for an NVIDIA card (Turing or newer: they use its int8 dot product). scripts/ptx.sh makes kernels.ptx of them,
// which is part of the program; the driver turns that into the card's own code.
//
// The mathematics is that of ../x86/kern.rs. Weights lie as [4 columns][row], 4 int8 in a word, so a block's threads read
// neighbouring rows at once; activations as plain rows. Every activation matrix has a scale per 512 columns (SEG).
typedef signed char i8;
#define DV static __device__ __forceinline__
#define G extern "C" __global__
#define R_ __restrict__
#define FOR(i, n) _Pragma("unroll") for (int i = 0; i < (n); i++)
enum { D = 2048, LO = 320, BR = 12352, BA = 9856, HD = 256, TOP = 512, RING = 1024 };
DV int dp(int a, int b, int c) { int d; asm("dp4a.s32.s32 %0,%1,%2,%3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
DV float sig(float x) { return 1.f / (1.f + expf(-x)); }
DV float silu(float x) { return x * sig(x); }
// Over all threads of the block (WP warps of 32): the first S of the M values summed, the others' largest.
template <int M, int S, int WP> DV void fold(float *v, float (*sh)[M]) {
    FOR(m, M) for (int d = 16; d; d >>= 1) { float o = __shfl_xor_sync(~0u, v[m], d); v[m] = m < S ? v[m] + o : fmaxf(v[m], o); }
    if (WP == 1) return;
    if ((threadIdx.x & 31) == 0) FOR(m, M) sh[threadIdx.x >> 5][m] = v[m];
    __syncthreads();
    FOR(m, M) { float a = sh[0][m]; for (int w = 1; w < WP; w++) a = m < S ? a + sh[w][m] : fmaxf(a, sh[w][m]); v[m] = a; }
    __syncthreads();
}
DV float inv127(float mx) { return mx > 0 ? 127.f / mx : 0.f; }
// x as int8 in steps of mx / 127, and (q2) what that rounds off in steps 254 times finer
DV void put(float x, float mx, i8 *q, i8 *q2) {
    float r = rintf(x * inv127(mx)); *q = (i8)(int)r;
    if (q2) { float s = mx / 127.f; *q2 = (i8)(int)rintf((x - r * s) * (s > 0 ? 254.f / s : 0.f)); }
}
DV void puts_(float mx, float *s, float *s2) { *s = mx / 127.f; if (s2) *s2 = mx / 127.f / 254.f; }

// ---- products ----
// Many vectors: a block makes 64 rows x 128 tokens, a thread 4 x 8 of them, 8 words of columns a step.
G void mm(const int *R_ W, const float *R_ ws, const int *R_ X, const float *R_ xs, float *R_ Y, int rows, int words, int sw, int ys, int add) {
    enum { K = 8, NR = 64, NT = 128, RR = 4, TT = 8, N = 256 };
    __shared__ int w[K][NR], x[K][NT];
    const int id = threadIdx.x, ir = id % 16, it = id / 16, r0 = blockIdx.x * NR, t0 = blockIdx.y * NT, ns = words / sw;
    int a[RR][TT]; float y[RR][TT];
    FOR(i, RR) FOR(j, TT) y[i][j] = 0;
    for (int g = 0; g < ns; g++) {
        FOR(i, RR) FOR(j, TT) a[i][j] = 0;
        for (int c = g * sw; c < g * sw + sw; c += K) {
            FOR(i, 2) { int k = i * 4 + id / 64; w[k][id % 64] = W[(size_t)(c + k) * rows + r0 + id % 64]; }
            FOR(i, 4) { int j = i * N + id; x[j % K][j / K] = X[(size_t)(t0 + j / K) * words + c + j % K]; }
            __syncthreads();
            FOR(k, K) {
                int p[RR], q[TT];
                FOR(i, RR) p[i] = w[k][ir * RR + i];
                FOR(i, TT) q[i] = x[k][it * TT + i];
                FOR(i, RR) FOR(j, TT) a[i][j] = dp(p[i], q[j], a[i][j]);
            }
            __syncthreads();
        }
        float u[RR], v[TT];
        FOR(i, RR) u[i] = ws[g * rows + r0 + ir * RR + i];
        FOR(i, TT) v[i] = xs[(t0 + it * TT + i) * ns + g];
        FOR(i, RR) FOR(j, TT) y[i][j] += a[i][j] * u[i] * v[j];
    }
    FOR(i, RR) FOR(j, TT) { float *o = Y + (size_t)(t0 + it * TT + j) * ys + r0 + ir * RR + i; *o = add ? *o + y[i][j] : y[i][j]; }
}
// Few vectors: a thread a row. T tokens of P planes; `list` picks panels of 16 rows.
template <int T, int P> DV void mvt(const int *R_ W, const float *R_ ws, const int *R_ X, const float *R_ xs, const int *R_ X2, const float *R_ xs2,
                                    float *R_ Y, int rows, int words, int sw, int ys, int cnt, const int *R_ list) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, ns = words / sw;
    if (i >= cnt) return;
    const int r = list ? list[i / 16] * 16 + i % 16 : i;
    float y[T]; FOR(t, T) y[t] = 0;
    const int *w = W + r;
    for (int g = 0; g < ns; g++) {
        int a[T][P]; FOR(t, T) FOR(p, P) a[t][p] = 0;
        for (int c = g * sw; c < g * sw + sw; c += 4) FOR(k, 4) {
            const int z = *w; w += rows;
            FOR(t, T) { a[t][0] = dp(z, X[t * words + c + k], a[t][0]); if (P == 2) a[t][P - 1] = dp(z, X2[t * words + c + k], a[t][P - 1]); }
        }
        const float u = ws[g * rows + r];
        FOR(t, T) { float f = a[t][0] * xs[t * ns + g]; if (P == 2) f += a[t][P - 1] * xs2[t * ns + g]; y[t] += f * u; }
    }
    FOR(t, T) Y[t * ys + i] = y[t];
}
#define MV(T, P) G void mv_##T##_##P(const int *W, const float *ws, const int *X, const float *xs, const int *X2, const float *xs2, float *Y, int rows, \
    int words, int sw, int ys, int cnt, const int *list) { mvt<T, P>(W, ws, X, xs, X2, xs2, Y, rows, words, sw, ys, cnt, list); }
MV(1, 1) MV(2, 1) MV(3, 1) MV(4, 1) MV(8, 1) MV(1, 2) MV(2, 2) MV(3, 2) MV(4, 2)

// The same for few rows of many columns: a row's columns go to 8 threads.
template <int T> DV void wide(const int *R_ W, const float *R_ ws, const int *R_ X, const float *R_ xs, float *R_ Y, int rows, int words, int ys) {
    __shared__ float s[8][16][T];
    const int id = threadIdx.x, q = id / 16, r = blockIdx.x * 16 + id % 16, part = words / 128 / 8;
    float y[T]; FOR(t, T) y[t] = 0;
    for (int g = q * part; g < q * part + part; g++) {
        int a[T]; FOR(t, T) a[t] = 0;
        for (int c = g * 128; c < g * 128 + 128; c += 8) FOR(k, 8) { const int z = W[(size_t)(c + k) * rows + r]; FOR(t, T) a[t] = dp(z, X[t * words + c + k], a[t]); }
        FOR(t, T) y[t] += a[t] * xs[t * (words / 128) + g] * ws[g * rows + r];
    }
    FOR(t, T) s[q][id % 16][t] = y[t];
    __syncthreads();
    if (q == 0) FOR(t, T) { float v = 0; FOR(i, 8) v += s[i][id][t]; Y[t * ys + r] = v; }
}
#define WD(T) G void wide_##T(const int *W, const float *ws, const int *X, const float *xs, float *Y, int rows, int words, int ys) { wide<T>(W, ws, X, xs, Y, rows, words, ys); }
WD(1) WD(2) WD(3) WD(4)

// ---- the streams ----
G void embed(const float *R_ e, float *R_ res) {
    const int t = blockIdx.x, id = threadIdx.x;
    FOR(j, 8) { int c = j * 256 + id; float x = e[(size_t)t * D + c]; FOR(s, 4) res[(size_t)t * 4 * D + s * D + c] = x; }
}
// res += out x scatter weights
G void comb(float *R_ res, const float *R_ out, const float *R_ lo) {
    const int t = blockIdx.x, s = blockIdx.y, id = threadIdx.x;
    const float w = 2 * sig(lo[t * LO + 256 + s] * 0.25f);
    FOR(j, 8) { int c = j * 256 + id; res[((size_t)t * 4 + s) * D + c] += w * out[(size_t)t * D + c]; }
}
// the same, then the stream normed and as int8
G void mixa(float *R_ res, const float *R_ out, const float *R_ lo, const float *R_ norm, float *R_ xn, i8 *R_ q, float *R_ qs, int add) {
    __shared__ float sh[8][5];
    const int t = blockIdx.x, s = blockIdx.y, id = threadIdx.x; const size_t b = ((size_t)t * 4 + s) * D;
    const float w = add ? 2 * sig(lo[t * LO + 256 + s] * 0.25f) : 0;
    float x[8], v[5] = {0, 0, 0, 0, 0};
    FOR(j, 8) {
        int c = j * 256 + id; float y = res[b + c];
        if (add) { y += w * out[(size_t)t * D + c]; res[b + c] = y; }
        v[0] += y * y; x[j] = y * norm[s * D + c]; v[1 + j / 2] = fmaxf(v[1 + j / 2], fabsf(x[j]));
    }
    fold<5, 1, 8>(v, sh);
    const float i = 1.f / sqrtf(v[0] / D + 1e-6f);
    FOR(j, 8) { int c = j * 256 + id; float y = x[j] * i; xn[b + c] = y; put(y, v[1 + j / 2] * i, q + b + c, 0); }
    if (id < 4) qs[(t * 4 + s) * 4 + id] = v[1 + id] * i / 127.f;
}
G void lowa(const float *R_ lo, i8 *R_ q, float *R_ s, i8 *R_ q2, float *R_ s2) {
    __shared__ float sh[8][1];
    const int t = blockIdx.x, id = threadIdx.x;
    float x = silu(lo[t * LO + id] * 0.25f), v[1] = {fabsf(x)};
    fold<1, 0, 8>(v, sh);
    put(x, v[0], q + t * 256 + id, q2 + t * 256 + id);
    if (id == 0) puts_(v[0], s + t, s2 + t);
}
G void gate(const float *R_ xn, const float *R_ g, float *R_ mix, i8 *R_ q, float *R_ qs) {
    __shared__ float sh[8][1];
    const int t = blockIdx.x, u = blockIdx.y, id = threadIdx.x; float x[2], v[1] = {0};
    FOR(j, 2) {
        int c = u * 512 + j * 256 + id; float a = 0;
        FOR(s, 4) { size_t i = ((size_t)t * 4 + s) * D + c; a += xn[i] * sig(g[i]); }
        x[j] = a * 0.25f; v[0] = fmaxf(v[0], fabsf(x[j]));
    }
    fold<1, 0, 8>(v, sh);
    FOR(j, 2) { size_t i = (size_t)t * D + u * 512 + j * 256 + id; mix[i] = x[j]; put(x[j], v[0], q + i, 0); }
    if (id == 0) qs[t * 4 + u] = v[0] / 127.f;
}
// rows of 2048 as int8
G void qrow(const float *R_ x, i8 *R_ q, float *R_ qs) {
    __shared__ float sh[8][4];
    const int t = blockIdx.x, id = threadIdx.x; float v[4] = {0, 0, 0, 0};
    FOR(j, 8) v[j / 2] = fmaxf(v[j / 2], fabsf(x[(size_t)t * D + j * 256 + id]));
    fold<4, 0, 8>(v, sh);
    FOR(j, 8) { size_t i = (size_t)t * D + j * 256 + id; put(x[i], v[j / 2], q + i, 0); }
    if (id < 4) qs[t * 4 + id] = v[id] / 127.f;
}

// ---- gated DeltaNet ----
// The causal convolution (big has the 3 rows before the first), q and k of length 1, the products k q, v, the betas and alphas.
G void recp(const float *R_ big, const float *R_ conv, const float *R_ dt, const float *R_ ka, float *R_ QK, float *R_ KQ, float *R_ V, float *R_ AB) {
    __shared__ float sh[4][3];
    const int t = blockIdx.x, h = blockIdx.y, id = threadIdx.x; const float *b = big + (size_t)t * BR;
#define CONV(c) ({ float a_ = 0; FOR(i_, 4) a_ += b[(i_ - 3) * BR + (c)] * conv[i_ * 4 * D + (c)]; silu(a_); })
    float q = CONV(h * 128 + id), k = CONV(D + h * 128 + id), v[3] = {q * q, k * k, q * k};
    fold<3, 3, 4>(v, sh);
    const float iq = 1.f / sqrtf(v[0] + 1e-6f), ik = 1.f / sqrtf(v[1] + 1e-6f);
    QK[((size_t)t * 16 + h) * 256 + id] = q * iq; QK[((size_t)t * 16 + h) * 256 + 128 + id] = k * ik;
    if (id == 0) KQ[t * 16 + h] = v[2] * iq * ik;
    FOR(j, 2) { int c = h * 256 + j * 128 + id; V[(size_t)t * 2 * D + c] = CONV(2 * D + c); }
    if (id < 2) {
        const int e = h + id * 16; float x = b[12288 + 32 + e] + dt[e];
        AB[t * 64 + e] = sig(b[12288 + e]); AB[t * 64 + 32 + e] = expf((x > 20 ? x : log1pf(expf(x))) * ka[e]);
    }
}
// S = a S + b (v - a S k) k', o = S q / sqrt(128), over the tokens in turn. 2 threads a row of S, 64 columns each: the state
// stays in registers, and more threads a row would spend their time adding up between them.
G void delta(const float4 *R_ S0, float4 *R_ S1, const float4 *R_ QK, const float *R_ KQ, const float *R_ V, const float *R_ AB, float *R_ O, int n) {
    enum { C4 = 16, N = 64 };
    __shared__ float4 qk[8][64]; __shared__ float g[8][3], v[8][32];
    const int id = threadIdx.x, h = blockIdx.y, r0 = blockIdx.x * 32, r = r0 + id / 2, p = id % 2, at = ((h * 128 + r) * 2 + p) * C4;
    float4 s[C4]; FOR(i, C4) s[i] = S0[at + i];
    for (int t0 = 0; t0 < n; t0 += 8) {
        const int m = min(8, n - t0);
        for (int i = id; i < m * 64; i += N) qk[i / 64][i % 64] = QK[((t0 + i / 64) * 16 + h % 16) * 64 + i % 64];
        for (int i = id; i < m * 32; i += N) v[i / 32][i % 32] = V[(size_t)(t0 + i / 32) * 2 * D + h * 128 + r0 + i % 32];
        if (id < m) { int t = t0 + id; g[id][0] = AB[t * 64 + h]; g[id][1] = AB[t * 64 + 32 + h]; g[id][2] = KQ[t * 16 + h % 16]; }
        __syncthreads();
        float o[8];
        FOR(t, 8) {
            if (t >= m) break;
            float4 k[C4]; float sk = 0, sq = 0;
            FOR(i, C4) {
                float4 q = qk[t][p * C4 + i]; k[i] = qk[t][32 + p * C4 + i];
                sq += s[i].x * q.x + s[i].y * q.y + s[i].z * q.z + s[i].w * q.w; sk += s[i].x * k[i].x + s[i].y * k[i].y + s[i].z * k[i].z + s[i].w * k[i].w;
            }
            sk += __shfl_xor_sync(~0u, sk, 1); sq += __shfl_xor_sync(~0u, sq, 1);
            const float al = g[t][1], e = (v[t][id / 2] - al * sk) * g[t][0];
            FOR(i, C4) { s[i].x = al * s[i].x + e * k[i].x; s[i].y = al * s[i].y + e * k[i].y; s[i].z = al * s[i].z + e * k[i].z; s[i].w = al * s[i].w + e * k[i].w; }
            o[t] = (al * sq + e * g[t][2]) * 0.08838834764831845f;
        }
        if (p == 0 && O) FOR(t, 8) if (t < m) O[(size_t)(t0 + t) * 2 * D + h * 128 + r] = o[t];
        __syncthreads();
    }
    FOR(i, C4) S1[at + i] = s[i];
}
// the heads normed, gated, and as int8 in two planes: 4 heads a segment
G void reco(const float *R_ O, const float *R_ big, const float *R_ norm, i8 *R_ q, float *R_ s, i8 *R_ q2, float *R_ s2) {
    __shared__ float sh[4][4], sm[4][1];
    const int t = blockIdx.x, g = blockIdx.y, id = threadIdx.x; const size_t b = (size_t)t * 2 * D + g * 512;
    float x[4], v[4], m[1] = {0};
    FOR(j, 4) { x[j] = O[b + j * 128 + id]; v[j] = x[j] * x[j]; }
    fold<4, 4, 4>(v, sh);
    FOR(j, 4) { x[j] *= norm[id] / sqrtf(v[j] / 128 + 1e-6f) * sig(big[(size_t)t * BR + 4 * D + g * 512 + j * 128 + id]); m[0] = fmaxf(m[0], fabsf(x[j])); }
    fold<1, 0, 4>(m, sm);
    FOR(j, 4) put(x[j], m[0], q + b + j * 128 + id, q2 + b + j * 128 + id);
    if (id == 0) puts_(m[0], s + t * 8 + g, s2 + t * 8 + g);
}

// ---- sparse attention ----
// The keys and values of positions before cc lie on the card, all layers' of a position together (KS bytes), as what is
// left there for later positions has other uses until then; the others elsewhere, a key head after the other.
enum { KS = 11 * 4 * HD };
#define KV_AT(A, B, kh, p) ((p) < cc ? (A) + (size_t)(p) * KS + (kh) * HD : (B) + ((size_t)(kh) * (cap - cc) + (p) - cc) * HD)
// Norms and turns the queries in place; puts the keys and values away as int8, and the index keys in a ring.
G void attp(float *R_ big, const float *R_ qn, const float *R_ kn, const float *R_ iqn, const float *R_ cs, i8 *R_ K, i8 *R_ K2, float *R_ ks, i8 *R_ V, i8 *R_ V2, float *R_ vs,
            float *R_ ir, int pos0, int cap, int cc) {
    __shared__ float sh[8][2], r[64];
    const int t = blockIdx.x, u = blockIdx.y, id = threadIdx.x, pos = pos0 + t; float *b = big + (size_t)t * BA;
    float v[2] = {0, 0};
    if (u == 18) {
        float x[2]; FOR(h, 2) { x[h] = b[8704 + h * HD + id]; v[h] = fabsf(x[h]); }
        fold<2, 0, 8>(v, sh);
        FOR(h, 2) { size_t p = (size_t)h * cap + pos; put(x[h], v[h], KV_AT(V, V2, h, pos) + id, 0); if (id == 0) vs[p] = v[h] / 127.f; }
        if (id < 128) ir[(pos % RING) * 128 + id] = b[9216 + id];
        return;
    }
    const int len = u > 18 ? 128 : HD, at = u < 16 ? u * 512 : u < 18 ? 8192 + (u - 16) * HD : 9344 + (u - 19) * 128;
    const float *norm = u < 16 ? qn : u < 18 ? kn : iqn;
    float x = id < len ? b[at + id] : 0; v[0] = x * x;
    fold<2, 1, 8>(v, sh);
    x *= 1.f / sqrtf(v[0] / len + 1e-6f); if (id < len) x *= norm[id];
    if (id < 64) r[id] = x;
    __syncthreads();
    if (id < 32) x = r[id] * cs[t * 64 + id] - r[id + 32] * cs[t * 64 + 32 + id];
    else if (id < 64) x = r[id - 32] * cs[t * 64 + id] + r[id] * cs[t * 64 + id - 32];
    if (u < 16 || u > 18) { if (id < len) b[at + id] = x; return; }
    v[0] = 0; v[1] = fabsf(x);
    fold<2, 1, 8>(v, sh);
    const size_t p = (size_t)(u - 16) * cap + pos;
    put(x, v[1], KV_AT(K, K2, u - 16, pos) + id, 0); if (id == 0) ks[p] = v[1] / 127.f;
}
// the index key of a pool of 4 positions
G void pool(const float *R_ ir, const float *R_ ikn, const float *R_ cs, float *R_ ip, int pl0) {
    __shared__ float sh[4][1], r[64];
    const int i = blockIdx.x, id = threadIdx.x, pl = pl0 + i; float x = 0;
    FOR(j, 4) x += ir[((pl * 4 + j) % RING) * 128 + id] * 0.25f;
    float v[1] = {x * x}; fold<1, 1, 4>(v, sh);
    x *= ikn[id] / sqrtf(v[0] / 128 + 1e-6f);
    if (id < 64) r[id] = x;
    __syncthreads();
    if (id < 32) x = r[id] * cs[i * 64 + id] - r[id + 32] * cs[i * 64 + 32 + id];
    else if (id < 64) x = r[id - 32] * cs[i * 64 + id] + r[id] * cs[i * 64 + id - 32];
    ip[(size_t)pl * 128 + id] = x;
}
// F[token][pool]: over 4 index heads, the sum of the positive products. A block has 8 tokens and 32 pools.
G void score(const float *R_ big, const float4 *R_ ip, float *R_ F, int fs, int pos0, int m) {
    __shared__ float4 P[32][32], Q[8][128];
    const int id = threadIdx.x, p0 = blockIdx.x * 32, t0 = blockIdx.y * 8, pl = p0 + id % 32, t = t0 + id / 32;
    FOR(i, 4) { int j = i * 256 + id; P[j / 32][j % 32] = ip[(size_t)p0 * 32 + j]; Q[j / 128][j % 128] = ((const float4 *)(big + (size_t)(t0 + j / 128) * BA + 9344))[j % 128]; }
    __syncthreads();
    if (t >= m || pl >= (pos0 + t + 1) / 4) return;
    float a[4] = {0, 0, 0, 0};
    for (int c = 0; c < 32; c++) { float4 p = P[id % 32][c]; FOR(h, 4) { float4 q = Q[id / 32][h * 32 + c]; a[h] += p.x * q.x + p.y * q.y + p.z * q.z + p.w * q.w; } }
    F[(size_t)t * fs + pl] = fmaxf(a[0], 0) + fmaxf(a[1], 0) + fmaxf(a[2], 0) + fmaxf(a[3], 0);
}
// the TOP best pools of each token, in order; of equal ones the first
G void pick(const unsigned *R_ F, int *R_ sel, int fs, int pos0) {
    __shared__ unsigned h[256]; __shared__ int gt[256], eq[256];
    const int t = blockIdx.x, id = threadIdx.x, np = (pos0 + t + 1) / 4; const unsigned *f = F + (size_t)t * fs;
    if (np <= TOP) return;
    unsigned pre = 0; int need = TOP; // the key's upper bytes so far, and how many of those that share them are wanted
    for (int sh = 24; sh >= 0; sh -= 8) {
        h[id] = 0; __syncthreads();
        for (int i = id; i < np; i += 256) { unsigned k = f[i]; if (sh == 24 || k >> (sh + 8) == pre) atomicAdd(&h[k >> sh & 255], 1u); }
        __syncthreads();
        int b = 255; while (need > (int)h[b]) need -= h[b--];
        pre = pre << 8 | b;
        __syncthreads();
    }
    // `pre` is the last score taken, by the first `need` pools that have it
    const int len = (np + 255) / 256, a = id * len, z = min(np, a + len); int g = 0, e = 0;
    for (int i = a; i < z; i++) { g += f[i] > pre; e += f[i] == pre; }
    gt[id] = g; eq[id] = e; __syncthreads();
    g = e = 0; for (int i = 0; i < id; i++) { g += gt[i]; e += eq[i]; }
    for (int i = a; i < z; i++) {
        if (f[i] > pre) sel[t * TOP + g++ + min(e, need)] = i;
        else if (f[i] == pre) { if (e < need) sel[t * TOP + g + e] = i; e++; }
    }
}
// the i-th position a token attends to: its pools', then those after the last whole pool; -1 past the end
DV int place(const int *sel, int t, int pos0, int i) {
    const int p = pos0 + t + 1, np = min(p / 4, (int)TOP);
    if (i < np * 4) return (p / 4 > TOP ? sel[t * TOP + i / 4] : i / 4) * 4 + i % 4;
    i -= np * 4; return i < p % 4 ? p / 4 * 4 + i : -1;
}
#define B4(w, k) ((float)((w) << (24 - 8 * (k)) >> 24))
// the 8 queries of a key head against 256 positions (a part), and each one's largest score. FAR: for keys that lie in the
// computer's memory. A warp fetches 128 bytes of one position at a time then: 16 at a time, as the sums want them, take far longer.
template <int FAR> DV void keyt(const float *R_ big, const i8 *R_ K, const i8 *R_ K2, const float *R_ ks, const int *R_ sel, float *R_ W, float *R_ M, int pos0, int cap, int cc, int parts) {
    __shared__ float4 Q[256][2]; __shared__ float sh[8][8]; __shared__ int at[FAR ? 256 : 1]; __shared__ int4 far[FAR ? 256 : 1][8];
    const int t = blockIdx.x, kh = blockIdx.y % 2, pt = blockIdx.y / 2, id = threadIdx.x;
    const float *q = big + (size_t)t * BA + kh * 4096;
    FOR(i, 2) Q[id][i] = make_float4(q[i * 4 * 512 + id], q[(i * 4 + 1) * 512 + id], q[(i * 4 + 2) * 512 + id], q[(i * 4 + 3) * 512 + id]);
    __syncthreads();
    const int p = place(sel, t, pos0, pt * 256 + id); const size_t o = ((size_t)t * 2 + kh) * parts + pt;
    float4 a[2]; FOR(i, 2) a[i] = make_float4(0, 0, 0, 0);
    float v[8]; FOR(i, 8) v[i] = -1e30f;
    if (FAR) { at[id] = p; __syncthreads(); }
    for (int c0 = 0; c0 < 16; c0 += 8) {
        if (FAR) {
            __syncthreads();
            for (int i = id / 32; i < 256; i += 8) if (at[i] >= 0) ((int *)far[i])[id % 32] = ((const int *)KV_AT(K, K2, kh, at[i]))[c0 * 4 + id % 32];
            __syncthreads();
        }
        if (p < 0) continue;
        const int4 *k = (const int4 *)KV_AT(K, K2, kh, p);
        for (int c = c0; c < c0 + 8; c++) {
            const int4 w = FAR ? far[id][c - c0] : k[c]; const int z[4] = {w.x, w.y, w.z, w.w};
            FOR(j, 4) FOR(b, 4) {
                const float x = B4(z[j], b);
                FOR(i, 2) { float4 y = Q[c * 16 + j * 4 + b][i]; a[i].x += x * y.x; a[i].y += x * y.y; a[i].z += x * y.z; a[i].w += x * y.w; }
            }
        }
    }
    if (p >= 0) {
        const float s = ks[(size_t)kh * cap + p];
        FOR(i, 2) { v[i * 4] = a[i].x * s; v[i * 4 + 1] = a[i].y * s; v[i * 4 + 2] = a[i].z * s; v[i * 4 + 3] = a[i].w * s; }
    }
    FOR(i, 8) W[(o * 256 + id) * 8 + i] = v[i];
    fold<8, 0, 8>(v, sh);
    if (id < 8) M[o * 8 + id] = v[id];
}
G void keys(const float *R_ big, const i8 *R_ K, const i8 *R_ K2, const float *R_ ks, const int *R_ sel, float *R_ W, float *R_ M, int pos0, int cap, int cc, int parts) { keyt<0>(big, K, K2, ks, sel, W, M, pos0, cap, cc, parts); }
G void keyf(const float *R_ big, const i8 *R_ K, const i8 *R_ K2, const float *R_ ks, const int *R_ sel, float *R_ W, float *R_ M, int pos0, int cap, int cc, int parts) { keyt<1>(big, K, K2, ks, sel, W, M, pos0, cap, cc, parts); }
// a part's sums: the weights (not yet divided by their sum), and the values times them
G void vals(const i8 *R_ V, const i8 *R_ V2, const float *R_ vs, const int *R_ sel, const float *R_ W, const float *R_ M, float *R_ PO, float *R_ PS, int pos0, int cap, int cc, int parts) {
    __shared__ float ev[256][8], sh[8][8]; __shared__ int at[256];
    const int t = blockIdx.x, kh = blockIdx.y % 2, pt = blockIdx.y / 2, id = threadIdx.x; const size_t o = (size_t)t * 2 + kh, u = o * parts + pt;
    const int p = place(sel, t, pos0, pt * 256 + id);
    float v[8]; at[id] = p;
    FOR(h, 8) {
        float m = M[(o * parts) * 8 + h]; for (int i = 1; i < parts; i++) m = fmaxf(m, M[(o * parts + i) * 8 + h]);
        v[h] = p < 0 ? 0 : expf((W[(u * 256 + id) * 8 + h] - m) * 0.0625f);
        ev[id][h] = p < 0 ? 0 : v[h] * vs[(size_t)kh * cap + p];
    }
    fold<8, 8, 8>(v, sh);
    if (id < 8) PS[u * 8 + id] = v[id];
    const int c = id % 64, g = id / 64; float a[8][4];
    FOR(h, 8) FOR(b, 4) a[h][b] = 0;
    for (int i = g * 64; i < g * 64 + 64; i++) {
        const int q = at[i]; if (q < 0) break;
        const int w = ((const int *)KV_AT(V, V2, kh, q))[c]; float x[4]; FOR(b, 4) x[b] = B4(w, b);
        FOR(h, 8) { const float e = ev[i][h]; FOR(b, 4) a[h][b] += e * x[b]; }
    }
    __syncthreads();
    float(*r)[64] = (float(*)[64])ev; // (2048 numbers: 4 groups x 64 x 8)
    FOR(k, 4) {
        FOR(h, 2) FOR(b, 4) r[(g * 2 + h) * 4 + b][c] = a[k * 2 + h][b];
        __syncthreads();
        if (id < 128) { const int h = id / 64; FOR(b, 4) PO[(u * 8 + k * 2 + h) * HD + c * 4 + b] = r[h * 4 + b][c] + r[8 + h * 4 + b][c] + r[16 + h * 4 + b][c] + r[24 + h * 4 + b][c]; }
        __syncthreads();
    }
}
G void atto(const float *R_ PO, const float *R_ PS, const float *R_ big, i8 *R_ q, float *R_ s, i8 *R_ q2, float *R_ s2, int parts) {
    __shared__ float sh[8][1];
    const int t = blockIdx.x, g = blockIdx.y, id = threadIdx.x; float x[2], m[1] = {0}; const size_t o = ((size_t)t * 2 + g / 4) * parts;
    FOR(j, 2) {
        const int h = g * 2 + j; float a = 0, w = 0;
        for (int i = 0; i < parts; i++) { a += PO[((o + i) * 8 + h % 8) * HD + id]; w += PS[(o + i) * 8 + h % 8]; }
        x[j] = a / w * sig(big[(size_t)t * BA + h * 512 + 256 + id]); m[0] = fmaxf(m[0], fabsf(x[j]));
    }
    fold<1, 0, 8>(m, sh);
    FOR(j, 2) { size_t i = (size_t)t * 2 * D + g * 512 + j * 256 + id; put(x[j], m[0], q + i, q2 + i); }
    if (id == 0) puts_(m[0], s + t * 8 + g, s2 + t * 8 + g);
}

// ---- experts ----
// y = the router's 256 products (f32): a block has 64 rows and T tokens
template <int T> DV void rtt(const float *R_ W, const float *R_ x, float *R_ y) {
    __shared__ float s[64][T];
    const int id = threadIdx.x, r = blockIdx.x * 64 + id, t0 = blockIdx.y * T; float a[T];
    FOR(t, T) a[t] = 0;
    for (int c = 0; c < D; c += 64) {
        FOR(t, T) s[id][t] = x[(size_t)(t0 + t) * D + c + id];
        __syncthreads();
        FOR(k, 64) { const float w = W[(c + k) * 256 + r]; FOR(t, T) a[t] += w * s[k][t]; }
        __syncthreads();
    }
    FOR(t, T) y[(t0 + t) * 256 + r] = a[t];
}
G void rt_4(const float *W, const float *x, float *y) { rtt<4>(W, x, y); }
G void rt_16(const float *W, const float *x, float *y) { rtt<16>(W, x, y); }
G void sglu(const float *R_ gu, i8 *R_ q, float *R_ s, i8 *R_ q2, float *R_ s2) {
    __shared__ float sh[4][1];
    const int t = blockIdx.x, id = threadIdx.x; const float *g = gu + (size_t)t * 1024; float x[4], m[1] = {0};
    FOR(j, 4) { int c = j * 128 + id; x[j] = silu(g[c]) * g[512 + c]; m[0] = fmaxf(m[0], fabsf(x[j])); }
    fold<1, 0, 4>(m, sh);
    FOR(j, 4) { size_t i = (size_t)t * 512 + j * 128 + id; put(x[j], m[0], q + i, q2 + i); }
    if (id == 0) puts_(m[0], s + t, s2 + t);
}
// K-quant experts, straight from their records (see ../kern.rs, Kq): panels of 16 rows, blocks of 32 columns, each with its
// rows' multipliers m and offsets o, then the weights' low 4 bits, then what is above them.
// The 4 weights of row r (of 16) in step c (of 8) as unsigned bytes:
template <int B> DV int four(const unsigned *b, int c, int r) {
    const unsigned *nib = b + (B == 6 ? 8 : 12), *ext = nib + 64;
    unsigned v = nib[c * 8 + r / 8 * 4 + r % 4] >> (r / 4 % 2 * 4) & 0x0f0f0f0f;
    if (B == 5) { unsigned e = ext[c * 2 + r / 8] >> (r % 8 * 4); v |= (e & 1) << 4 | (e & 2) << 11 | (e & 4) << 18 | (e & 8) << 25; }
    if (B == 6) v |= (ext[c * 4 + r % 4] >> (r / 4 * 2) & 0x03030303) << 4;
    return (int)v;
}
struct Item { const unsigned *w; int at, k; }; // a matrix, and the pairs (token and expert) at .. at + k that want it, 64 at the most
// Many tokens: a block makes 64 rows x 64 pairs, a thread 4 x 8. X's row for a pair is pt[pair], or the pair's own.
template <int B, int C, int ROWS, int P> DV void kqm(const Item *R_ items, const int *R_ pt, const int *R_ X, const float *R_ xs, const int *R_ X2, const float *R_ xs2, float *R_ Y) {
    enum { NR = 64, NT = 64, RR = 4, TT = 8, N = 128, SW = B == 6 ? 104 : B == 5 ? 92 : 76, H = B == 6 ? 2 : 1, NB = C / 32, NS = C / 512 };
    __shared__ int w[8][NR], x[P][8][NT], bs[P][H][NT], ml[2][NR];
    const Item it = items[blockIdx.x / (ROWS / NR)];
    const int id = threadIdx.x, r0 = blockIdx.x % (ROWS / NR) * NR, ir = id % 16, jt = id / 16; const bool on = jt * TT < it.k;
    const float *rs = (const float *)(it.w + ROWS / 16 * NB * SW);
    float y[RR][TT]; FOR(i, RR) FOR(j, TT) y[i][j] = 0;
    for (int g = 0; g < NS; g++) {
        int a[P][RR][TT]; FOR(p, P) FOR(i, RR) FOR(j, TT) a[p][i][j] = 0;
        for (int b = g * 16; b < g * 16 + 16; b++) {
            FOR(i, 4) {
                const int j = i * N + id, r = r0 + j % NR; w[j / NR][j % NR] = four<B>(it.w + (r / 16 * NB + b) * SW, j / NR, r % 16);
                const int t = j / 8, c = j % 8, row = t >= it.k ? -1 : pt ? pt[it.at + t] : it.at + t;
                x[0][c][t] = row < 0 ? 0 : X[(size_t)row * (C / 4) + b * 8 + c]; if (P == 2) x[P - 1][c][t] = row < 0 ? 0 : X2[(size_t)row * (C / 4) + b * 8 + c];
            }
            if (id < NR) {
                const int r = r0 + id; const unsigned *q = it.w + (r / 16 * NB + b) * SW;
                if (B == 6) { ml[0][id] = ((const i8 *)q)[r % 16]; ml[1][id] = ((const i8 *)q)[16 + r % 16]; }
                else { ml[0][id] = ((const unsigned char *)q)[r % 16]; ml[1][id] = ((const short *)(q + 4))[r % 16]; }
            }
            __syncthreads();
            if (id < NT) FOR(p, P) FOR(h, H) { int s = 0; FOR(c, 8 / H) s = dp(x[p][h * 4 + c][id], 0x01010101, s); bs[p][h][id] = B == 6 ? s * 32 : s; }
            __syncthreads();
            if (on) FOR(h, H) {
                int c[P][RR][TT]; FOR(p, P) FOR(i, RR) FOR(j, TT) c[p][i][j] = 0;
                FOR(k, 8 / H) {
                    int u[RR], v[P][TT];
                    FOR(i, RR) u[i] = w[h * 4 + k][ir * RR + i];
                    FOR(p, P) FOR(j, TT) v[p][j] = x[p][h * 4 + k][jt * TT + j];
                    FOR(p, P) FOR(i, RR) FOR(j, TT) c[p][i][j] = dp(u[i], v[p][j], c[p][i][j]);
                }
                FOR(p, P) FOR(j, TT) { const int s = bs[p][h][jt * TT + j]; FOR(i, RR) a[p][i][j] += B == 6 ? (c[p][i][j] - s) * ml[h][ir * RR + i] : c[p][i][j] * ml[0][ir * RR + i] - s * ml[1][ir * RR + i]; }
            }
            __syncthreads();
        }
        if (on) FOR(j, TT) {
            const int t = jt * TT + j; if (t >= it.k) continue; const int row = pt ? pt[it.at + t] : it.at + t;
            const float s = xs[row * NS + g], s2 = P == 2 ? xs2[row * NS + g] : 0;
            FOR(i, RR) { const int r = r0 + ir * RR + i; y[i][j] += (a[0][i][j] * s + (P == 2 ? a[P - 1][i][j] * s2 : 0)) * rs[(r / 16 * NS + g) * 16 + r % 16]; }
        }
    }
    if (on) FOR(j, TT) { const int t = jt * TT + j; if (t < it.k) FOR(i, RR) Y[(size_t)(it.at + t) * ROWS + r0 + ir * RR + i] = y[i][j]; }
}
#define KM(N_, B, C, R, P) G void N_(const Item *items, const int *pt, const int *X, const float *xs, const int *X2, const float *xs2, float *Y) { kqm<B, C, R, P>(items, pt, X, xs, X2, xs2, Y); }
KM(gu_4, 4, 2048, 1024, 1) KM(gu_5, 5, 2048, 1024, 1) KM(dn_5, 5, 512, 2048, 2) KM(dn_6, 6, 512, 2048, 2)
// Few: a thread a row, an item has one pair.
template <int B, int C, int ROWS, int P> DV void kqv(const Item *R_ items, const int *R_ pt, const int *R_ X, const float *R_ xs, const int *R_ X2, const float *R_ xs2, float *R_ Y) {
    enum { SW = B == 6 ? 104 : B == 5 ? 92 : 76, H = B == 6 ? 2 : 1, NB = C / 32, NS = C / 512 };
    const Item it = items[blockIdx.x / (ROWS / 128)]; const int r = blockIdx.x % (ROWS / 128) * 128 + threadIdx.x, q = r % 16, row = pt ? pt[it.at] : it.at;
    const float *rs = (const float *)(it.w + ROWS / 16 * NB * SW); const unsigned *w = it.w + r / 16 * NB * SW; const int *x = X + (size_t)row * (C / 4), *x2 = X2 + (size_t)row * (C / 4); float y = 0;
    for (int g = 0; g < NS; g++) {
        int a[P]; FOR(p, P) a[p] = 0;
        for (int b = 0; b < 16; b++, w += SW, x += 8, x2 += 8) FOR(h, H) {
            int c[P], s[P]; FOR(p, P) c[p] = s[p] = 0;
            FOR(k, 8 / H) { const int u = four<B>(w, h * 4 + k, q), v = x[h * 4 + k]; c[0] = dp(u, v, c[0]); s[0] = dp(v, 0x01010101, s[0]); if (P == 2) { const int z = x2[h * 4 + k]; c[P - 1] = dp(u, z, c[P - 1]); s[P - 1] = dp(z, 0x01010101, s[P - 1]); } }
            if (B == 6) { const int m = ((const i8 *)w)[h * 16 + q]; FOR(p, P) a[p] += (c[p] - 32 * s[p]) * m; }
            else { const int m = ((const unsigned char *)w)[q], o = ((const short *)(w + 4))[q]; FOR(p, P) a[p] += c[p] * m - s[p] * o; }
        }
        y += (a[0] * xs[row * NS + g] + (P == 2 ? a[P - 1] * xs2[row * NS + g] : 0)) * rs[(r / 16 * NS + g) * 16 + q];
    }
    Y[(size_t)it.at * ROWS + r] = y;
}
#define KV(N_, B, C, R, P) G void N_(const Item *items, const int *pt, const int *X, const float *xs, const int *X2, const float *xs2, float *Y) { kqv<B, C, R, P>(items, pt, X, xs, X2, xs2, Y); }
KV(gv_4, 4, 2048, 1024, 1) KV(gv_5, 5, 2048, 1024, 1) KV(dv_5, 5, 512, 2048, 2) KV(dv_6, 6, 512, 2048, 2)
// The same for short passes, where the processor works out the others: here each float operation is the one of
// ../x86/kern.rs, in its order, so that it makes no difference which of them does an expert. An item is one pair, of token
// at / 8; what it makes goes to row `at`.
template <int B, int C, int ROWS, int P, int PER> DV void kqx(const Item *R_ items, const int *R_ X, const float *R_ xs, const int *R_ X2, const float *R_ xs2, float *R_ Y) {
    enum { SW = B == 6 ? 104 : B == 5 ? 92 : 76, H = B == 6 ? 2 : 1, NB = C / 32, NS = C / 512 };
    const Item it = items[blockIdx.x / (ROWS / 128)]; const int r = blockIdx.x % (ROWS / 128) * 128 + threadIdx.x, q = r % 16, row = it.at / PER;
    const float *rs = (const float *)(it.w + ROWS / 16 * NB * SW); const unsigned *w = it.w + r / 16 * NB * SW; const int *x = X + (size_t)row * (C / 4), *x2 = X2 + (size_t)row * (C / 4); float y = 0;
    for (int g = 0; g < NS; g++) {
        int a[P]; FOR(p, P) a[p] = 0;
        for (int b = 0; b < 16; b++, w += SW, x += 8, x2 += 8) FOR(h, H) {
            int c[P], s[P]; FOR(p, P) c[p] = s[p] = 0;
            FOR(k, 8 / H) { const int u = four<B>(w, h * 4 + k, q), v = x[h * 4 + k]; c[0] = dp(u, v, c[0]); s[0] = dp(v, 0x01010101, s[0]); if (P == 2) { const int z = x2[h * 4 + k]; c[P - 1] = dp(u, z, c[P - 1]); s[P - 1] = dp(z, 0x01010101, s[P - 1]); } }
            if (B == 6) { const int m = ((const i8 *)w)[h * 16 + q]; FOR(p, P) a[p] += (c[p] - 32 * s[p]) * m; }
            else { const int m = ((const unsigned char *)w)[q], o = ((const short *)(w + 4))[q]; FOR(p, P) a[p] += c[p] * m - s[p] * o; }
        }
        const float f = rs[(r / 16 * NS + g) * 16 + q];
        y = fmaf(__fmul_rn((float)a[0], f), xs[row * NS + g], y); if (P == 2) y = fmaf(__fmul_rn((float)a[P - 1], f), xs2[row * NS + g], y);
    }
    Y[(size_t)it.at * ROWS + r] = y;
}
#define KX(N_, B, C, R, P, PER) G void N_(const Item *items, const int *X, const float *xs, const int *X2, const float *xs2, float *Y) { kqx<B, C, R, P, PER>(items, X, xs, X2, xs2, Y); }
KX(gx_4, 4, 2048, 1024, 1, 8) KX(gx_5, 5, 2048, 1024, 1, 8) KX(dx_5, 5, 512, 2048, 2, 1) KX(dx_6, 6, 512, 2048, 2, 1)
DV float expx(float x) {
    x = fmaxf(fminf(x, 88.f), -87.f);
    const float n = rintf(__fmul_rn(x, 1.44269504088896340736f)), r = fmaf(-n, 1.4286068e-6f, fmaf(-n, 0.69314575f, x));
    float p = __fmul_rn(1.9875691e-4f, 7.f);
    p = fmaf(p, r, 8.333333e-3f); p = fmaf(p, r, 4.1666666e-2f); p = fmaf(p, r, 1.6666667e-1f); p = fmaf(p, r, 0.5f); p = fmaf(p, r, 1.f); p = fmaf(p, r, 1.f);
    return __int_as_float(__float_as_int(p) + ((int)n << 23));
}
G void sgx(const Item *R_ items, const float *R_ gu, i8 *R_ q, float *R_ s, i8 *R_ q2, float *R_ s2) {
    __shared__ float sh[4][1];
    const int at = items[blockIdx.x].at, id = threadIdx.x; const float *g = gu + (size_t)at * 1024; float x[4], m[1] = {0};
    FOR(j, 4) { int c = j * 128 + id; const float v = g[c]; x[j] = __fmul_rn(__fmul_rn(v, __fdiv_rn(1.f, __fadd_rn(1.f, expx(-v)))), g[512 + c]); m[0] = fmaxf(m[0], fabsf(x[j])); }
    fold<1, 0, 4>(m, sh);
    const float inv = m[0] > 0 ? __fdiv_rn(127.f, m[0]) : 0, st = __fdiv_rn(m[0], 127.f), k = st > 0 ? __fdiv_rn(254.f, st) : 0;
    FOR(j, 4) {
        const size_t i = (size_t)at * 512 + j * 128 + id; const float r = rintf(__fmul_rn(x[j], inv));
        q[i] = (i8)(int)r; q2[i] = (i8)(int)rintf(__fmul_rn(fmaf(-r, st, x[j]), k));
    }
    if (id == 0) { s[at] = st; s2[at] = __fdiv_rn(st, 254.f); }
}
// Adds the pairs' results times their weights to their tokens' sums. The sums are integers (2^-32 steps), so the order in
// which the experts come, which the SSD decides, makes no difference.
G void sums(long long *R_ acc, const float *R_ dn, const int *R_ off, const int *R_ idx, const float *R_ wt, int first) {
    const int t = blockIdx.x, id = threadIdx.x, a = off[t], b = off[t + 1];
    if (a == b && !first) return;
    FOR(j, 8) {
        const int c = j * 256 + id; long long s = 0;
        for (int i = a; i < b; i++) s += (long long)((double)(dn[(size_t)idx[i] * D + c] * wt[i]) * 4294967296.0);
        long long *o = acc + (size_t)t * D + c; *o = first ? s : *o + s;
    }
}
// out = the routed experts (the processor's part and the card's, where there is one) + the shared one
G void moeo(float *R_ out, const float *R_ far, const long long *R_ acc, const float *R_ sh, const float *R_ mix, const float *R_ sg) {
    __shared__ float z[8][1];
    const int t = blockIdx.x, id = threadIdx.x; float v[1] = {0};
    FOR(j, 8) { int c = j * 256 + id; v[0] += mix[(size_t)t * D + c] * sg[c]; }
    fold<1, 1, 8>(v, z);
    const float w = sig(v[0]);
    FOR(j, 8) { size_t i = (size_t)t * D + j * 256 + id; float y = w * sh[i]; if (far) y += far[i]; if (acc) y += (float)((double)acc[i] * (1.0 / 4294967296.0)); out[i] = y; }
}

// The same for short passes: a pair's result lies here or in the processor's memory, and they are added in their order.
struct Part { float w; int here; };
G void moex(float *R_ out, const float *R_ far, const float *R_ near, const Part *R_ v, const float *R_ sh, const float *R_ mix, const float *R_ sg) {
    __shared__ float z[8][1];
    const int t = blockIdx.x, id = threadIdx.x; float y[8];
    FOR(j, 8) y[j] = 0;
    FOR(i, 8) { const Part p = v[t * 8 + i]; const float *a = (p.here ? near : far) + (size_t)(t * 8 + i) * D; FOR(j, 8) y[j] = fmaf(a[j * 256 + id], p.w, y[j]); }
    float u[1] = {0};
    FOR(j, 8) { int c = j * 256 + id; u[0] += mix[(size_t)t * D + c] * sg[c]; }
    fold<1, 1, 8>(u, z);
    const float w = sig(u[0]);
    FOR(j, 8) { size_t i = (size_t)t * D + j * 256 + id; out[i] = fmaf(w, sh[i], y[j]); }
}

// ---- the n-gram layer ----
G void ng1(float *R_ key, const float *R_ val, const float *R_ res, const float *R_ nk, const float *R_ nq, const float *R_ nc, float *R_ ring, int pos0) {
    __shared__ float sh[8][4];
    const int t = blockIdx.x, s = blockIdx.y, id = threadIdx.x; const size_t b = ((size_t)t * 4 + s) * D, o = ((size_t)((pos0 + t) % RING) * 4 + s) * D;
    float v[4] = {0, 0, 0, 0}, y[8];
    FOR(j, 8) {
        const int c = j * 256 + id; const float k = key[b + c], r = res[b + c]; y[j] = val[(size_t)t * D + c];
        v[0] += k * k; v[1] += r * r; v[2] += k * nk[s * D + c] * r * nq[s * D + c]; v[3] += y[j] * y[j];
    }
    fold<4, 4, 8>(v, sh);
    const float c0 = v[2] / sqrtf(v[0] / D + 1e-6f) / sqrtf(v[1] / D + 1e-6f) / sqrtf((float)D);
    const float w = sig(c0 == 0 ? 0 : copysignf(sqrtf(fmaxf(fabsf(c0), 1e-6f)), c0)), i = 1.f / sqrtf(w * w * v[3] / D + 1e-6f);
    FOR(j, 8) { const int c = j * 256 + id; const float k = y[j] * w; key[b + c] = k; ring[o + c] = k * i * nc[s * D + c]; }
}
G void ng2(float *R_ res, const float *R_ key, const float *R_ ring, const float *R_ conv, int pos0) {
    const int t = blockIdx.x, s = blockIdx.y, id = threadIdx.x, p = pos0 + t; const size_t b = ((size_t)t * 4 + s) * D;
    FOR(j, 8) {
        const int c = j * 256 + id; float a = 0;
        FOR(i, 4) { const int back = (3 - i) * 3; if (back <= p) a += ring[((size_t)((p - back) % RING) * 4 + s) * D + c] * conv[(i * 4 + s) * D + c]; }
        res[b + c] += key[b + c] + silu(a);
    }
}

// ---- the draft block's input ----
// [the next token's embedding | a stream], each normed, four rows a token
G void dprep(const float *R_ e, const float *R_ res, const float *R_ en, const float *R_ hn, i8 *R_ q, float *R_ qs) {
    __shared__ float sh[8][10];
    const int t = blockIdx.x, s = blockIdx.y, id = threadIdx.x; float x[8], y[8], v[10]; FOR(i, 10) v[i] = 0;
    FOR(j, 8) {
        const int c = j * 256 + id; x[j] = e[(size_t)t * D + c]; y[j] = res[((size_t)t * 4 + s) * D + c];
        v[0] += x[j] * x[j]; v[1] += y[j] * y[j]; x[j] *= en[c]; y[j] *= hn[s * D + c];
        v[2 + j / 2] = fmaxf(v[2 + j / 2], fabsf(x[j])); v[6 + j / 2] = fmaxf(v[6 + j / 2], fabsf(y[j]));
    }
    fold<10, 2, 8>(v, sh);
    const float i = 1.f / sqrtf(v[0] / D + 1e-6f), k = 1.f / sqrtf(v[1] / D + 1e-6f); const size_t b = ((size_t)t * 4 + s) * 2 * D;
    FOR(j, 8) { const int c = j * 256 + id; put(x[j] * i, v[2 + j / 2] * i, q + b + c, 0); put(y[j] * k, v[6 + j / 2] * k, q + b + D + c, 0); }
    if (id < 8) qs[(t * 4 + s) * 8 + id] = v[2 + id] * (id < 4 ? i : k) / 127.f;
}

// ---- pictures (see ../vision.rs) ----
DV float half(unsigned short h) { float f; asm("cvt.f32.f16 %0,%1;" : "=f"(f) : "h"(h)); return f; }
DV float num(const unsigned short *p) { return half(*p); }
DV float num(const float *p) { return *p; }
// y[t][r] = the sum over c of x[t][c] w[r][c] (TR: w[c][r]), + b[r]. A block's IR x IT threads make RR x TT each.
template <class W, int TR, int RR, int IR, int TT, int IT> DV void gemm(const W *R_ w, const float *R_ x, float *R_ y, const float *R_ bias, int rows, int cols, int n, int ws, int xs, int ys) {
    enum { K = 8, NR = RR * IR, NT = TT * IT, N = IR * IT };
    __shared__ float sw[K][NR], sx[K][NT];
    const int id = threadIdx.x, ir = id % IR, it = id / IR, r0 = blockIdx.x * NR, t0 = blockIdx.y * NT; float a[RR][TT];
    FOR(i, RR) FOR(j, TT) a[i][j] = 0;
    for (int c0 = 0; c0 < cols; c0 += K) {
        FOR(i, K * NR / N) { const int j = i * N + id, r = r0 + j / K, c = c0 + j % K; sw[j % K][j / K] = r < rows ? num(w + (TR ? (size_t)c * ws + r : (size_t)r * ws + c)) : 0; }
        FOR(i, (K * NT + N - 1) / N) { const int j = i * N + id, t = t0 + j / K, c = c0 + j % K; if (j < K * NT) sx[j % K][j / K] = t < n ? x[(size_t)t * xs + c] : 0; }
        __syncthreads();
        FOR(k, K) {
            float p[RR], q[TT]; FOR(i, RR) p[i] = sw[k][ir * RR + i]; FOR(i, TT) q[i] = sx[k][it * TT + i];
            FOR(i, RR) FOR(j, TT) a[i][j] += p[i] * q[j];
        }
        __syncthreads();
    }
    FOR(i, RR) FOR(j, TT) { const int r = r0 + ir * RR + i, t = t0 + it * TT + j; if (r < rows && t < n) y[(size_t)t * ys + r] = a[i][j] + (bias ? bias[r] : 0); }
}
#define GM(N_, W, TR, RR, IR, TT, IT) G void N_(const W *w, const float *x, float *y, const float *b, int rows, int cols, int n, int ws, int xs, int ys) { gemm<W, TR, RR, IR, TT, IT>(w, x, y, b, rows, cols, n, ws, xs, ys); }
GM(vis_w, unsigned short, 0, 4, 16, 8, 16) GM(vis_s, float, 0, 4, 16, 8, 16) GM(vis_v, float, 1, 6, 12, 8, 16)
enum { VN = 1152, VH = 72 };
// o = the rows of x normed, times w, + b
G void vis_norm(const float *R_ x, float *R_ o, const float *R_ w, const float *R_ b) {
    __shared__ float sh[4][1]; const int t = blockIdx.x, id = threadIdx.x; const float *p = x + (size_t)t * VN; float v[9], m[1] = {0}, s[1] = {0};
    FOR(j, 9) { v[j] = p[j * 128 + id]; m[0] += v[j]; }
    fold<1, 1, 4>(m, sh);
    const float a = m[0] / VN;
    FOR(j, 9) { v[j] -= a; s[0] += v[j] * v[j]; }
    fold<1, 1, 4>(s, sh);
    const float i = 1.f / sqrtf(s[0] / VN + 1e-6f);
    FOR(j, 9) { const int c = j * 128 + id; o[(size_t)t * VN + c] = v[j] * i * w[c] + b[c]; }
}
// the queries and keys turned by their patch's place
G void vis_turn(float *R_ z, const float *R_ cs) {
    const int t = blockIdx.x, id = threadIdx.x; float *p = z + (size_t)t * 3 * VN;
    FOR(j, 9) {
        const int i = j * 128 + id, h = i / 36, k = i % 36; float *q = p + h * VH + k; const float a = q[0], b = q[36], c = cs[t * VH + k], s = cs[t * VH + 36 + k];
        q[0] = a * c - b * s; q[36] = a * s + b * c;
    }
}
// a softmax over the n scores of a patch
G void vis_soft(float *R_ s, int n) {
    __shared__ float sh[8][1]; const int id = threadIdx.x; float *p = s + (size_t)blockIdx.x * n, m[1] = {-1e30f}, a[1] = {0};
    for (int i = id; i < n; i += 256) m[0] = fmaxf(m[0], p[i]);
    fold<1, 0, 8>(m, sh);
    for (int i = id; i < n; i += 256) { const float e = expf((p[i] - m[0]) * 0.11785113019775792f); p[i] = e; a[0] += e; }
    fold<1, 1, 8>(a, sh);
    const float k = 1.f / a[0];
    for (int i = id; i < n; i += 256) p[i] *= k;
}
G void vis_gelu(float *R_ x, int cols) {
    float *p = x + (size_t)blockIdx.x * cols;
    for (int i = threadIdx.x; i < cols; i += 256) { const float v = p[i], t = v * 0.7978846f * (v * v * 0.044715f + 1); p[i] = v / (1 + expf(-2 * t)); }
}
G void vis_add(float *R_ x, const float *R_ y) { const int id = threadIdx.x; FOR(j, 9) { const size_t i = (size_t)blockIdx.x * VN + j * 128 + id; x[i] += y[i]; } }
