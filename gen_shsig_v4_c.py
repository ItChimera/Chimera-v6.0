#!/usr/bin/env python3
"""Generates shsig_v4.c (C11 + AVX2 + PCLMULQDQ, Albert-factored Cholesky-gauge HTLRD
+ Binary-VOLE-in-the-Head over GF(2^8) subset GF(2^128), zero secret lookup tables).
100% bit-for-bit KAT-compatible with shsig_v4.py."""

from gen_shkem_v6_c import gen_keccak_x1_x4

SHSIG_V4_BODY = r'''
static void keccak_sponge(const uint8_t *in, size_t inlen, uint8_t *out, size_t outlen, int rate, uint8_t ds) {
    uint8_t buf[200]; uint64_t st[25] = {0};
    while (inlen >= (size_t)rate) {
        for (int i = 0; i < rate / 8; i++) { uint64_t w; memcpy(&w, in + 8 * i, 8); st[i] ^= w; }
        keccakf_fast(st); in += rate; inlen -= rate;
    }
    memset(buf, 0, (size_t)rate); memcpy(buf, in, inlen); buf[inlen] = ds; buf[rate - 1] |= 0x80;
    for (int i = 0; i < rate / 8; i++) { uint64_t w; memcpy(&w, buf + 8 * i, 8); st[i] ^= w; }
    keccakf_fast(st);
    while (outlen > 0) {
        size_t take = outlen < (size_t)rate ? outlen : (size_t)rate;
        memcpy(out, st, take); out += take; outlen -= take;
        if (outlen > 0) keccakf_fast(st);
    }
}
static inline void sha3_256(const uint8_t *in, size_t inlen, uint8_t out[32]) { keccak_sponge(in, inlen, out, 32, 136, 0x06); }
static inline void shake256(const uint8_t *in, size_t inlen, uint8_t *out, size_t outlen) { keccak_sponge(in, inlen, out, outlen, 136, 0x1F); }

static void shake256_x4_same(const uint8_t *in[4], size_t inlen, uint8_t *out[4], size_t outlen) {
    uint8_t b[4][136]; memset(b, 0, sizeof(b));
    for (int k = 0; k < 4; k++) { memcpy(b[k], in[k], inlen); b[k][inlen] = 0x1F; b[k][135] |= 0x80; }
    __m256i st[25];
    for (int i = 0; i < 17; i++) {
        uint64_t w0,w1,w2,w3; memcpy(&w0,b[0]+8*i,8); memcpy(&w1,b[1]+8*i,8); memcpy(&w2,b[2]+8*i,8); memcpy(&w3,b[3]+8*i,8);
        st[i] = _mm256_set_epi64x((long long)w3, (long long)w2, (long long)w1, (long long)w0);
    }
    for (int i = 17; i < 25; i++) st[i] = _mm256_setzero_si256();
    size_t pos = 0;
    while (pos < outlen) {
        keccakf_x4_avx2(st);
        uint64_t lanes[4];
        for (int i = 0; i < 17; i++) {
            size_t off = pos + (size_t)i * 8;
            if (off >= outlen) break;
            size_t take = (outlen - off < 8) ? (outlen - off) : 8;
            _mm256_storeu_si256((__m256i*)lanes, st[i]);
            memcpy(out[0] + off, &lanes[0], take);
            memcpy(out[1] + off, &lanes[1], take);
            memcpy(out[2] + off, &lanes[2], take);
            memcpy(out[3] + off, &lanes[3], take);
        }
        pos += 136;
    }
}

typedef __m128i gf128;

static const uint64_t OMEGA_LO[8] = {
    0x0000000000000001ULL, 0x7573DA4A5F7710EDULL, 0x5E2F716F4EDE412FULL, 0x95ED1F57F3632D4DULL,
    0x740D6C968B842ACBULL, 0xFD8EE716E990CF14ULL, 0x27B537F28935C282ULL, 0x252B49277B1B82B4ULL
};
static const uint64_t OMEGA_HI[8] = {
    0x0000000000000000ULL, 0x3D5BD35C94646A24ULL, 0xA72EC17764D7CED5ULL, 0x553E92E8BC0AE9A7ULL,
    0xC7BD33D0A58CF5B4ULL, 0x486FB01F93AA169AULL, 0xBEE4E4DC44629CF6ULL, 0x549810E11A88DEA5ULL
};
static gf128 OMEGA_V[8];
static void init_omega(void) {
    for (int i = 0; i < 8; i++) OMEGA_V[i] = _mm_set_epi64x((long long)OMEGA_HI[i], (long long)OMEGA_LO[i]);
}

static inline gf128 phi_ct(uint8_t a) {
    gf128 acc = _mm_setzero_si128();
    for (int b = 0; b < 8; b++) {
        int64_t m = 0LL - (int64_t)((a >> b) & 1U);
        acc = _mm_xor_si128(acc, _mm_and_si128(OMEGA_V[b], _mm_set1_epi64x(m)));
    }
    return acc;
}

static inline gf128 gf128_mul(gf128 a, gf128 b) {
    gf128 p0 = _mm_clmulepi64_si128(a, b, 0x00);
    gf128 p3 = _mm_clmulepi64_si128(a, b, 0x11);
    gf128 ax = _mm_xor_si128(a, _mm_srli_si128(a, 8));
    gf128 bx = _mm_xor_si128(b, _mm_srli_si128(b, 8));
    gf128 pm = _mm_xor_si128(_mm_clmulepi64_si128(ax, bx, 0x00), _mm_xor_si128(p0, p3));
    gf128 lo = _mm_xor_si128(p0, _mm_slli_si128(pm, 8));
    gf128 hi = _mm_xor_si128(p3, _mm_srli_si128(pm, 8));
    const gf128 red = _mm_set_epi64x(0, 0x87);
    gf128 r1 = _mm_clmulepi64_si128(hi, red, 0x01);
    gf128 r0 = _mm_clmulepi64_si128(hi, red, 0x00);
    gf128 top = _mm_clmulepi64_si128(r1, red, 0x01);
    return _mm_xor_si128(_mm_xor_si128(lo, r0), _mm_xor_si128(_mm_slli_si128(r1, 8), top));
}

static inline uint8_t g8_mul_ct(uint8_t a, uint8_t b) {
    uint8_t r = 0;
    for (int i = 0; i < 8; i++) {
        r ^= (uint8_t)(a & (uint8_t)(0U - (b & 1U)));
        uint8_t hi = (uint8_t)(0U - (a >> 7));
        a = (uint8_t)((a << 1) ^ (0x1BU & hi));
        b >>= 1;
    }
    return r;
}

#define N_MAT 19
#define SYM_E 190
#define L_HALF 85
#define L_WIT 170
#define L_EXT 186
#define L_EXT_PAD 192
#define PK_BYTES (32 + SYM_E)

static int W_IDX[5][N_MAT];
static void init_w_idx(void) {
    int p = 0;
    for (int k = 0; k < 5; k++)
        for (int i = 0; i < N_MAT; i++)
            W_IDX[k][i] = (i < k) ? -1 : (p++);
}

typedef struct { const char *name; int tau, depths[16], bit_off[16]; size_t sig_bytes; } shsig_cfg_t;

static void init_shsig_cfg(shsig_cfg_t *c, const char *name, int tau, const int *depths) {
    c->name = name; c->tau = tau;
    int off = 0;
    for (int e = 0; e < tau; e++) { c->depths[e] = depths[e]; c->bit_off[e] = off; off += depths[e]; }
    c->sig_bytes = (size_t)(16 + 32 + L_WIT + 16 + 16 + (tau - 1) * L_EXT + 128 * 16 + tau * 32);
}

static void expand_G_sig(const uint8_t rho[32], uint8_t G[N_MAT][N_MAT]) {
    uint8_t in[38] = {'S','H','S','-','G','|'}; memcpy(in + 6, rho, 32);
    uint8_t raw[256]; shake256(in, 38, raw, sizeof(raw));
    int pos = 0;
    for (int i = 0; i < N_MAT; i++)
        for (int j = i; j < N_MAT; j++) {
            uint8_t v; do { v = raw[pos++]; } while (v == 0);
            G[i][j] = v; G[j][i] = v;
        }
}

typedef struct { uint8_t pk[PK_BYTES], w[L_WIT], G[N_MAT][N_MAT], S[N_MAT][N_MAT]; } shsig_sk_t;

static void shsig_keygen(const uint8_t seed64[64], uint8_t pk[PK_BYTES], shsig_sk_t *sk) {
    expand_G_sig(seed64, sk->G);
    uint8_t in[39] = {'S','H','S','-','S','K','|'}; memcpy(in + 7, seed64 + 32, 32);
    shake256(in, 39, sk->w, L_WIT);
    for (int k = 0; k < 5; k++) {
        int ia = W_IDX[k][k], iu = L_HALF + ia;
        if (sk->w[ia] == 0) sk->w[ia] = 1;
        if (sk->w[iu] == 0) sk->w[iu] = 1;
    }
    for (int i = 0; i < N_MAT; i++) {
        for (int j = i; j < N_MAT; j++) {
            uint8_t yij = 0, eij = 0;
            for (int k = 0; k < 5; k++) {
                if (i < k || j < k) continue;
                int ia = W_IDX[k][i], ja = W_IDX[k][j];
                yij ^= g8_mul_ct(sk->w[ia], sk->w[ja]);
                eij ^= g8_mul_ct(sk->w[L_HALF + ia], sk->w[L_HALF + ja]);
            }
            uint8_t sij = g8_mul_ct(yij, sk->G[i][j]) ^ eij;
            sk->S[i][j] = sij; sk->S[j][i] = sij;
        }
    }
    memcpy(pk, seed64, 32);
    int idx = 0;
    for (int i = 0; i < N_MAT; i++) for (int j = i; j < N_MAT; j++) pk[32 + idx++] = sk->S[i][j];
    memcpy(sk->pk, pk, PK_BYTES);
}

static void process_tree_prover(const uint8_t salt[16], int e, int D, const uint8_t root[16],
                                uint8_t *nodes, uint8_t *coms_out,
                                uint8_t u_out[L_EXT_PAD], uint8_t v_planes[12][L_EXT_PAD]) {
    int N = 1 << D;
    memcpy(nodes + 16, root, 16);
    uint8_t inb[4][42], outb[4][32];
    const uint8_t *inp[4] = {inb[0], inb[1], inb[2], inb[3]};
    uint8_t *outp[4] = {outb[0], outb[1], outb[2], outb[3]};
    for (int k = 0; k < 4; k++) { memcpy(inb[k], "SHS-TR|", 7); memcpy(inb[k] + 7, salt, 16); inb[k][23] = (uint8_t)e; }
    int idx = 1;
    for (; idx < 4 && idx < N; idx++) {
        inb[0][24] = (uint8_t)(idx >> 8); inb[0][25] = (uint8_t)(idx & 0xFF);
        memcpy(inb[0] + 26, nodes + idx * 16, 16);
        shake256(inb[0], 42, outb[0], 32);
        memcpy(nodes + (2 * idx) * 16, outb[0], 16);
        memcpy(nodes + (2 * idx + 1) * 16, outb[0] + 16, 16);
    }
    for (; idx + 3 < N; idx += 4) {
        for (int k = 0; k < 4; k++) {
            int id = idx + k;
            inb[k][24] = (uint8_t)(id >> 8); inb[k][25] = (uint8_t)(id & 0xFF);
            memcpy(inb[k] + 26, nodes + id * 16, 16);
        }
        shake256_x4_same(inp, 42, outp, 32);
        for (int k = 0; k < 4; k++) {
            int id = idx + k;
            memcpy(nodes + (2 * id) * 16, outb[k], 16);
            memcpy(nodes + (2 * id + 1) * 16, outb[k] + 16, 16);
        }
    }
    memset(u_out, 0, L_EXT_PAD);
    for (int b = 0; b < D; b++) memset(v_planes[b], 0, L_EXT_PAD);
    uint8_t lin[4][42], lout[4][32 + L_EXT_PAD]; memset(lout, 0, sizeof(lout));
    const uint8_t *linp[4] = {lin[0], lin[1], lin[2], lin[3]};
    uint8_t *loutp[4] = {lout[0], lout[1], lout[2], lout[3]};
    for (int k = 0; k < 4; k++) { memcpy(lin[k], "SHS-LF|", 7); memcpy(lin[k] + 7, salt, 16); lin[k][23] = (uint8_t)e; }
    for (int j = 0; j < N; j += 4) {
        for (int k = 0; k < 4; k++) {
            int jj = j + k;
            lin[k][24] = (uint8_t)(jj >> 8); lin[k][25] = (uint8_t)(jj & 0xFF);
            memcpy(lin[k] + 26, nodes + (N + jj) * 16, 16);
        }
        shake256_x4_same(linp, 42, loutp, 32 + L_EXT);
        for (int k = 0; k < 4; k++) {
            int jj = j + k;
            memcpy(coms_out + jj * 32, lout[k], 32);
            const uint8_t *rj = lout[k] + 32;
            __m256i r0 = _mm256_loadu_si256((const __m256i*)(rj + 0));
            __m256i r1 = _mm256_loadu_si256((const __m256i*)(rj + 32));
            __m256i r2 = _mm256_loadu_si256((const __m256i*)(rj + 64));
            __m256i r3 = _mm256_loadu_si256((const __m256i*)(rj + 96));
            __m256i r4 = _mm256_loadu_si256((const __m256i*)(rj + 128));
            __m256i r5 = _mm256_loadu_si256((const __m256i*)(rj + 160));
            _mm256_storeu_si256((__m256i*)(u_out + 0),   _mm256_xor_si256(_mm256_loadu_si256((__m256i*)(u_out + 0)),   r0));
            _mm256_storeu_si256((__m256i*)(u_out + 32),  _mm256_xor_si256(_mm256_loadu_si256((__m256i*)(u_out + 32)),  r1));
            _mm256_storeu_si256((__m256i*)(u_out + 64),  _mm256_xor_si256(_mm256_loadu_si256((__m256i*)(u_out + 64)),  r2));
            _mm256_storeu_si256((__m256i*)(u_out + 96),  _mm256_xor_si256(_mm256_loadu_si256((__m256i*)(u_out + 96)),  r3));
            _mm256_storeu_si256((__m256i*)(u_out + 128), _mm256_xor_si256(_mm256_loadu_si256((__m256i*)(u_out + 128)), r4));
            _mm256_storeu_si256((__m256i*)(u_out + 160), _mm256_xor_si256(_mm256_loadu_si256((__m256i*)(u_out + 160)), r5));
            for (int b = 0; b < D; b++) {
                if ((jj >> b) & 1) {
                    uint8_t *vp = v_planes[b];
                    _mm256_storeu_si256((__m256i*)(vp + 0),   _mm256_xor_si256(_mm256_loadu_si256((__m256i*)(vp + 0)),   r0));
                    _mm256_storeu_si256((__m256i*)(vp + 32),  _mm256_xor_si256(_mm256_loadu_si256((__m256i*)(vp + 32)),  r1));
                    _mm256_storeu_si256((__m256i*)(vp + 64),  _mm256_xor_si256(_mm256_loadu_si256((__m256i*)(vp + 64)),  r2));
                    _mm256_storeu_si256((__m256i*)(vp + 96),  _mm256_xor_si256(_mm256_loadu_si256((__m256i*)(vp + 96)),  r3));
                    _mm256_storeu_si256((__m256i*)(vp + 128), _mm256_xor_si256(_mm256_loadu_si256((__m256i*)(vp + 128)), r4));
                    _mm256_storeu_si256((__m256i*)(vp + 160), _mm256_xor_si256(_mm256_loadu_si256((__m256i*)(vp + 160)), r5));
                }
            }
        }
    }
}

static void process_tree_verifier(const uint8_t salt[16], int e, int D, int hidden,
                                  const uint8_t *path, const uint8_t miss_com[32], const uint8_t *corr_or_null,
                                  uint8_t *coms_out, uint8_t q_planes[12][L_EXT_PAD]) {
    int N = 1 << D;
    uint8_t *nodes = calloc((size_t)(2 * N), 16);
    uint8_t *valid = calloc((size_t)(2 * N), 1);
    int cur = N + hidden;
    for (int lvl = 0; lvl < D; lvl++) {
        memcpy(nodes + (cur ^ 1) * 16, path + lvl * 16, 16);
        valid[cur ^ 1] = 1; cur >>= 1;
    }
    uint8_t inb[4][42], outb[4][32];
    const uint8_t *inp[4] = {inb[0], inb[1], inb[2], inb[3]};
    uint8_t *outp[4] = {outb[0], outb[1], outb[2], outb[3]};
    for (int k = 0; k < 4; k++) { memcpy(inb[k], "SHS-TR|", 7); memcpy(inb[k] + 7, salt, 16); inb[k][23] = (uint8_t)e; }
    int idx = 1;
    for (; idx < 4 && idx < N; idx++) {
        if (!valid[idx]) continue;
        inb[0][24] = (uint8_t)(idx >> 8); inb[0][25] = (uint8_t)(idx & 0xFF);
        memcpy(inb[0] + 26, nodes + idx * 16, 16);
        shake256(inb[0], 42, outb[0], 32);
        memcpy(nodes + (2 * idx) * 16, outb[0], 16); valid[2 * idx] = 1;
        memcpy(nodes + (2 * idx + 1) * 16, outb[0] + 16, 16); valid[2 * idx + 1] = 1;
    }
    for (; idx + 3 < N; idx += 4) {
        if (!(valid[idx] | valid[idx+1] | valid[idx+2] | valid[idx+3])) continue;
        for (int k = 0; k < 4; k++) {
            int id = idx + k;
            inb[k][24] = (uint8_t)(id >> 8); inb[k][25] = (uint8_t)(id & 0xFF);
            memcpy(inb[k] + 26, nodes + id * 16, 16);
        }
        shake256_x4_same(inp, 42, outp, 32);
        for (int k = 0; k < 4; k++) {
            int id = idx + k;
            if (valid[id]) {
                memcpy(nodes + (2 * id) * 16, outb[k], 16); valid[2 * id] = 1;
                memcpy(nodes + (2 * id + 1) * 16, outb[k] + 16, 16); valid[2 * id + 1] = 1;
            }
        }
    }
    for (int b = 0; b < D; b++) memset(q_planes[b], 0, L_EXT_PAD);
    uint8_t lin[4][42], lout[4][32 + L_EXT_PAD]; memset(lout, 0, sizeof(lout));
    const uint8_t *linp[4] = {lin[0], lin[1], lin[2], lin[3]};
    uint8_t *loutp[4] = {lout[0], lout[1], lout[2], lout[3]};
    for (int k = 0; k < 4; k++) { memcpy(lin[k], "SHS-LF|", 7); memcpy(lin[k] + 7, salt, 16); lin[k][23] = (uint8_t)e; }
    for (int j = 0; j < N; j += 4) {
        for (int k = 0; k < 4; k++) {
            int jj = j + k;
            lin[k][24] = (uint8_t)(jj >> 8); lin[k][25] = (uint8_t)(jj & 0xFF);
            memcpy(lin[k] + 26, nodes + (N + jj) * 16, 16);
        }
        shake256_x4_same(linp, 42, loutp, 32 + L_EXT);
        for (int k = 0; k < 4; k++) {
            int jj = j + k;
            if (jj == hidden) {
                memcpy(coms_out + jj * 32, miss_com, 32);
            } else {
                memcpy(coms_out + jj * 32, lout[k], 32);
                const uint8_t *rj = lout[k] + 32;
                int diff = jj ^ hidden;
                __m256i r0 = _mm256_loadu_si256((const __m256i*)(rj + 0));
                __m256i r1 = _mm256_loadu_si256((const __m256i*)(rj + 32));
                __m256i r2 = _mm256_loadu_si256((const __m256i*)(rj + 64));
                __m256i r3 = _mm256_loadu_si256((const __m256i*)(rj + 96));
                __m256i r4 = _mm256_loadu_si256((const __m256i*)(rj + 128));
                __m256i r5 = _mm256_loadu_si256((const __m256i*)(rj + 160));
                for (int b = 0; b < D; b++) {
                    if ((diff >> b) & 1) {
                        uint8_t *qp = q_planes[b];
                        _mm256_storeu_si256((__m256i*)(qp + 0),   _mm256_xor_si256(_mm256_loadu_si256((__m256i*)(qp + 0)),   r0));
                        _mm256_storeu_si256((__m256i*)(qp + 32),  _mm256_xor_si256(_mm256_loadu_si256((__m256i*)(qp + 32)),  r1));
                        _mm256_storeu_si256((__m256i*)(qp + 64),  _mm256_xor_si256(_mm256_loadu_si256((__m256i*)(qp + 64)),  r2));
                        _mm256_storeu_si256((__m256i*)(qp + 96),  _mm256_xor_si256(_mm256_loadu_si256((__m256i*)(qp + 96)),  r3));
                        _mm256_storeu_si256((__m256i*)(qp + 128), _mm256_xor_si256(_mm256_loadu_si256((__m256i*)(qp + 128)), r4));
                        _mm256_storeu_si256((__m256i*)(qp + 160), _mm256_xor_si256(_mm256_loadu_si256((__m256i*)(qp + 160)), r5));
                    }
                }
            }
        }
    }
    if (corr_or_null) {
        for (int b = 0; b < D; b++)
            if ((hidden >> b) & 1)
                for (int i = 0; i < L_EXT; i++) q_planes[b][i] ^= corr_or_null[i];
    }
    free(nodes); free(valid);
}

static void planes_to_gf128(const uint8_t planes[128][L_EXT_PAD], gf128 V_byte[L_WIT], gf128 *v_star_out, gf128 V_bit_all[L_EXT * 8]) {
    for (int byte_i = 0; byte_i < L_EXT; byte_i++) {
        for (int s = 0; s < 8; s++) {
            uint64_t lo = 0, hi = 0;
            for (int p = 0; p < 64; p++) lo |= (uint64_t)((planes[p][byte_i] >> s) & 1U) << p;
            for (int p = 0; p < 64; p++) hi |= (uint64_t)((planes[64 + p][byte_i] >> s) & 1U) << p;
            V_bit_all[byte_i * 8 + s] = _mm_set_epi64x((long long)hi, (long long)lo);
        }
    }
    for (int i = 0; i < L_WIT; i++) {
        gf128 acc = _mm_setzero_si128();
        for (int s = 0; s < 8; s++) acc = _mm_xor_si128(acc, gf128_mul(OMEGA_V[s], V_bit_all[i * 8 + s]));
        V_byte[i] = acc;
    }
    gf128 vs = _mm_setzero_si128();
    for (int b = 0; b < 128; b++) {
        uint64_t lo = (b < 64) ? (1ULL << b) : 0ULL, hi = (b >= 64) ? (1ULL << (b - 64)) : 0ULL;
        vs = _mm_xor_si128(vs, gf128_mul(_mm_set_epi64x((long long)hi, (long long)lo), V_bit_all[L_WIT * 8 + b]));
    }
    *v_star_out = vs;
}

static void eval_prover_pclmul(const uint8_t w[L_WIT], const gf128 V_byte[L_WIT], gf128 v_star, const uint8_t u0_tail[16],
                               const gf128 Gamma[SYM_E], const uint8_t G[N_MAT][N_MAT], gf128 *A0_out, gf128 *A1_out) {
    gf128 phi_w[L_WIT];
    for (int i = 0; i < L_WIT; i++) phi_w[i] = phi_ct(w[i]);
    gf128 A0 = _mm_setzero_si128(), A1 = _mm_setzero_si128();
    int eidx = 0;
    for (int i = 0; i < N_MAT; i++) {
        for (int j = i; j < N_MAT; j++) {
            gf128 gam = Gamma[eidx++], g_gam = gf128_mul(phi_ct(G[i][j]), gam);
            gf128 c0y = _mm_setzero_si128(), c1y = _mm_setzero_si128(), c0e = _mm_setzero_si128(), c1e = _mm_setzero_si128();
            for (int k = 0; k < 5; k++) {
                if (i < k || j < k) continue;
                int ia = W_IDX[k][i], ja = W_IDX[k][j], iu = L_HALF + ia, ju = L_HALF + ja;
                c0y = _mm_xor_si128(c0y, gf128_mul(V_byte[ia], V_byte[ja]));
                c0e = _mm_xor_si128(c0e, gf128_mul(V_byte[iu], V_byte[ju]));
                if (i != j) {
                    c1y = _mm_xor_si128(c1y, _mm_xor_si128(gf128_mul(phi_w[ja], V_byte[ia]), gf128_mul(phi_w[ia], V_byte[ja])));
                    c1e = _mm_xor_si128(c1e, _mm_xor_si128(gf128_mul(phi_w[ju], V_byte[iu]), gf128_mul(phi_w[iu], V_byte[ju])));
                }
            }
            A0 = _mm_xor_si128(A0, _mm_xor_si128(gf128_mul(g_gam, c0y), gf128_mul(gam, c0e)));
            if (i != j) A1 = _mm_xor_si128(A1, _mm_xor_si128(gf128_mul(g_gam, c1y), gf128_mul(gam, c1e)));
        }
    }
    *A0_out = _mm_xor_si128(A0, v_star);
    *A1_out = _mm_xor_si128(A1, _mm_loadu_si128((const __m128i*)u0_tail));
}

static void eval_verifier_pclmul(const gf128 Q_byte[L_WIT], gf128 q_star, gf128 Delta,
                                 const gf128 Gamma[SYM_E], const uint8_t G[N_MAT][N_MAT], const uint8_t S[N_MAT][N_MAT],
                                 gf128 *Qc_out) {
    gf128 Qc = _mm_setzero_si128(), gs = _mm_setzero_si128();
    int eidx = 0;
    for (int i = 0; i < N_MAT; i++) {
        for (int j = i; j < N_MAT; j++) {
            gf128 gam = Gamma[eidx++], g_gam = gf128_mul(phi_ct(G[i][j]), gam);
            gf128 qy = _mm_setzero_si128(), qe = _mm_setzero_si128();
            for (int k = 0; k < 5; k++) {
                if (i < k || j < k) continue;
                int ia = W_IDX[k][i], ja = W_IDX[k][j];
                qy = _mm_xor_si128(qy, gf128_mul(Q_byte[ia], Q_byte[ja]));
                qe = _mm_xor_si128(qe, gf128_mul(Q_byte[L_HALF + ia], Q_byte[L_HALF + ja]));
            }
            Qc = _mm_xor_si128(Qc, _mm_xor_si128(gf128_mul(g_gam, qy), gf128_mul(gam, qe)));
            gs = _mm_xor_si128(gs, gf128_mul(phi_ct(S[i][j]), gam));
        }
    }
    *Qc_out = _mm_xor_si128(_mm_xor_si128(Qc, gf128_mul(gf128_mul(Delta, Delta), gs)), q_star);
}

static uint32_t get_bits_u128(const uint8_t h[16], int bit_off, int width) {
    uint32_t v = 0;
    for (int b = 0; b < width; b++) { int pos = bit_off + b; v |= (uint32_t)((h[pos >> 3] >> (pos & 7)) & 1U) << b; }
    return v;
}

static void shsig_sign(const shsig_cfg_t *c, const shsig_sk_t *sk, const uint8_t *msg, size_t mlen, const uint8_t rand32[32], uint8_t *sig) {
    uint8_t rin[40] = {'S','H','S','-','R','N','D','|'}; memcpy(rin + 8, rand32, 32);
    uint8_t r_all[16 + 16 * 16]; shake256(rin, 40, r_all, (size_t)(16 + c->tau * 16));
    const uint8_t *salt = r_all;
    size_t tot_leaves = 0;
    for (int e = 0; e < c->tau; e++) tot_leaves += (size_t)(1 << c->depths[e]);
    uint8_t *all_coms = malloc(24 + tot_leaves * 32);
    memcpy(all_coms, "SHS-COM|", 8); memcpy(all_coms + 8, salt, 16);
    uint8_t *tree_nodes[16], u_vecs[16][L_EXT_PAD], v_planes[128][L_EXT_PAD];
    size_t c_off = 24;
    for (int e = 0; e < c->tau; e++) {
        int D = c->depths[e], N = 1 << D;
        tree_nodes[e] = malloc((size_t)(2 * N) * 16);
        process_tree_prover(salt, e, D, r_all + 16 + e * 16, tree_nodes[e], all_coms + c_off, u_vecs[e], &v_planes[c->bit_off[e]]);
        c_off += (size_t)N * 32;
    }
    uint8_t h_com[32]; sha3_256(all_coms, 24 + tot_leaves * 32, h_com);
    uint8_t d_mask[L_WIT], corrs[15 * L_EXT];
    for (int i = 0; i < L_WIT; i++) d_mask[i] = sk->w[i] ^ u_vecs[0][i];
    for (int e = 1; e < c->tau; e++) for (int i = 0; i < L_EXT; i++) corrs[(e - 1) * L_EXT + i] = u_vecs[0][i] ^ u_vecs[e][i];

    size_t corrs_len = (size_t)(c->tau - 1) * L_EXT;
    size_t ch1_sz = 8 + PK_BYTES + mlen + 16 + 32 + L_WIT + corrs_len;
    uint8_t *ch1_buf = malloc(ch1_sz);
    size_t p = 0;
    memcpy(ch1_buf + p, "SHS-CH1|", 8); p += 8;
    memcpy(ch1_buf + p, sk->pk, PK_BYTES); p += PK_BYTES;
    if (mlen) { memcpy(ch1_buf + p, msg, mlen); p += mlen; }
    memcpy(ch1_buf + p, salt, 16); p += 16;
    memcpy(ch1_buf + p, h_com, 32); p += 32;
    memcpy(ch1_buf + p, d_mask, L_WIT); p += L_WIT;
    memcpy(ch1_buf + p, corrs, corrs_len);
    uint8_t h1[32]; sha3_256(ch1_buf, ch1_sz, h1);
    free(ch1_buf);

    uint8_t gin[40] = {'S','H','S','-','G','A','M','|'}; memcpy(gin + 8, h1, 32);
    uint8_t graw[(SYM_E + L_EXT * 8) * 16];
    shake256(gin, 40, graw, sizeof(graw));
    gf128 Gamma[SYM_E], H_chk[L_EXT * 8];
    for (int i = 0; i < SYM_E; i++) Gamma[i] = _mm_loadu_si128((const __m128i*)(graw + i * 16));
    for (int i = 0; i < L_EXT * 8; i++) H_chk[i] = _mm_loadu_si128((const __m128i*)(graw + (SYM_E + i) * 16));

    gf128 V_byte[L_WIT], v_star, V_bit[L_EXT * 8];
    planes_to_gf128(v_planes, V_byte, &v_star, V_bit);
    gf128 u_tilde = _mm_setzero_si128(), v_tilde = _mm_setzero_si128();
    for (int i = 0; i < L_EXT * 8; i++) {
        int64_t bm = 0LL - (int64_t)((u_vecs[0][i >> 3] >> (i & 7)) & 1U);
        u_tilde = _mm_xor_si128(u_tilde, _mm_and_si128(H_chk[i], _mm_set1_epi64x(bm)));
        v_tilde = _mm_xor_si128(v_tilde, gf128_mul(H_chk[i], V_bit[i]));
    }
    gf128 A0, A1;
    eval_prover_pclmul(sk->w, V_byte, v_star, u_vecs[0] + L_WIT, Gamma, sk->G, &A0, &A1);

    uint8_t ch2_in[8 + 32 + 64], h2[32];
    memcpy(ch2_in, "SHS-CH2|", 8); memcpy(ch2_in + 8, h1, 32);
    _mm_storeu_si128((__m128i*)(ch2_in + 40), u_tilde); _mm_storeu_si128((__m128i*)(ch2_in + 56), v_tilde);
    _mm_storeu_si128((__m128i*)(ch2_in + 72), A0);      _mm_storeu_si128((__m128i*)(ch2_in + 88), A1);
    sha3_256(ch2_in, sizeof(ch2_in), h2);

    size_t sp = 0;
    memcpy(sig + sp, salt, 16); sp += 16; memcpy(sig + sp, h2, 32); sp += 32;
    memcpy(sig + sp, d_mask, L_WIT); sp += L_WIT;
    _mm_storeu_si128((__m128i*)(sig + sp), u_tilde); sp += 16;
    _mm_storeu_si128((__m128i*)(sig + sp), A1); sp += 16;
    memcpy(sig + sp, corrs, corrs_len); sp += corrs_len;
    c_off = 24;
    for (int e = 0; e < c->tau; e++) {
        int D = c->depths[e], N = 1 << D, hid = (int)get_bits_u128(h2, c->bit_off[e], D), cur = N + hid;
        for (int lvl = 0; lvl < D; lvl++) { memcpy(sig + sp, tree_nodes[e] + (cur ^ 1) * 16, 16); sp += 16; cur >>= 1; }
    }
    for (int e = 0; e < c->tau; e++) {
        int D = c->depths[e], N = 1 << D, hid = (int)get_bits_u128(h2, c->bit_off[e], D);
        memcpy(sig + sp, all_coms + c_off + (size_t)hid * 32, 32); sp += 32;
        c_off += (size_t)N * 32; free(tree_nodes[e]);
    }
    free(all_coms);
}

static int shsig_verify(const shsig_cfg_t *c, const uint8_t pk[PK_BYTES], const uint8_t *msg, size_t mlen, const uint8_t *sig) {
    uint8_t G[N_MAT][N_MAT], S[N_MAT][N_MAT];
    expand_G_sig(pk, G);
    int idx = 0;
    for (int i = 0; i < N_MAT; i++) for (int j = i; j < N_MAT; j++) { S[i][j] = pk[32 + idx]; S[j][i] = pk[32 + idx]; idx++; }

    size_t corrs_len = (size_t)(c->tau - 1) * L_EXT, sp = 0;
    const uint8_t *salt = sig + sp; sp += 16;
    const uint8_t *h2   = sig + sp; sp += 32;
    const uint8_t *d_mask = sig + sp; sp += L_WIT;
    gf128 u_tilde = _mm_loadu_si128((const __m128i*)(sig + sp)); sp += 16;
    gf128 A1      = _mm_loadu_si128((const __m128i*)(sig + sp)); sp += 16;
    const uint8_t *corrs = sig + sp; sp += corrs_len;
    const uint8_t *paths = sig + sp; sp += 128 * 16;
    const uint8_t *miss_coms = sig + sp;

    gf128 Delta = _mm_loadu_si128((const __m128i*)h2);
    size_t tot_leaves = 0;
    for (int e = 0; e < c->tau; e++) tot_leaves += (size_t)(1 << c->depths[e]);
    uint8_t *all_coms = malloc(24 + tot_leaves * 32);
    memcpy(all_coms, "SHS-COM|", 8); memcpy(all_coms + 8, salt, 16);
    uint8_t q_planes[128][L_EXT_PAD];
    size_t c_off = 24, p_off = 0;
    for (int e = 0; e < c->tau; e++) {
        int D = c->depths[e], N = 1 << D, hid = (int)get_bits_u128(h2, c->bit_off[e], D);
        const uint8_t *ce = (e == 0) ? NULL : (corrs + (size_t)(e - 1) * L_EXT);
        process_tree_verifier(salt, e, D, hid, paths + p_off, miss_coms + e * 32, ce, all_coms + c_off, &q_planes[c->bit_off[e]]);
        c_off += (size_t)N * 32; p_off += (size_t)D * 16;
    }
    uint8_t h_com[32]; sha3_256(all_coms, 24 + tot_leaves * 32, h_com);
    free(all_coms);

    size_t ch1_sz = 8 + PK_BYTES + mlen + 16 + 32 + L_WIT + corrs_len;
    uint8_t *ch1_buf = malloc(ch1_sz);
    size_t p = 0;
    memcpy(ch1_buf + p, "SHS-CH1|", 8); p += 8;
    memcpy(ch1_buf + p, pk, PK_BYTES); p += PK_BYTES;
    if (mlen) { memcpy(ch1_buf + p, msg, mlen); p += mlen; }
    memcpy(ch1_buf + p, salt, 16); p += 16;
    memcpy(ch1_buf + p, h_com, 32); p += 32;
    memcpy(ch1_buf + p, d_mask, L_WIT); p += L_WIT;
    memcpy(ch1_buf + p, corrs, corrs_len);
    uint8_t h1[32]; sha3_256(ch1_buf, ch1_sz, h1);
    free(ch1_buf);

    uint8_t gin[40] = {'S','H','S','-','G','A','M','|'}; memcpy(gin + 8, h1, 32);
    uint8_t graw[(SYM_E + L_EXT * 8) * 16];
    shake256(gin, 40, graw, sizeof(graw));
    gf128 Gamma[SYM_E], H_chk[L_EXT * 8];
    for (int i = 0; i < SYM_E; i++) Gamma[i] = _mm_loadu_si128((const __m128i*)(graw + i * 16));
    for (int i = 0; i < L_EXT * 8; i++) H_chk[i] = _mm_loadu_si128((const __m128i*)(graw + (SYM_E + i) * 16));

    gf128 q_byte[L_WIT], q_star, q_bit[L_EXT * 8], Q_byte[L_WIT];
    planes_to_gf128(q_planes, q_byte, &q_star, q_bit);
    for (int i = 0; i < L_WIT; i++) Q_byte[i] = _mm_xor_si128(q_byte[i], gf128_mul(Delta, phi_ct(d_mask[i])));
    gf128 v_tilde_rec = gf128_mul(Delta, u_tilde);
    for (int i = 0; i < L_EXT * 8; i++) v_tilde_rec = _mm_xor_si128(v_tilde_rec, gf128_mul(H_chk[i], q_bit[i]));
    gf128 Qc; eval_verifier_pclmul(Q_byte, q_star, Delta, Gamma, G, S, &Qc);
    gf128 A0_rec = _mm_xor_si128(Qc, gf128_mul(Delta, A1));

    uint8_t ch2_in[8 + 32 + 64], h2_exp[32];
    memcpy(ch2_in, "SHS-CH2|", 8); memcpy(ch2_in + 8, h1, 32);
    _mm_storeu_si128((__m128i*)(ch2_in + 40), u_tilde);     _mm_storeu_si128((__m128i*)(ch2_in + 56), v_tilde_rec);
    _mm_storeu_si128((__m128i*)(ch2_in + 72), A0_rec);      _mm_storeu_si128((__m128i*)(ch2_in + 88), A1);
    sha3_256(ch2_in, sizeof(ch2_in), h2_exp);
    return memcmp(h2, h2_exp, 32) == 0;
}

static double now_ms(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec*1e3 + ts.tv_nsec*1e-6; }
static int cmp_u64(const void *a, const void *b) { uint64_t x=*(const uint64_t*)a, y=*(const uint64_t*)b; return (x>y)-(x<y); }

static void bench_sig(const shsig_cfg_t *c, int trials) {
    const uint8_t msg[] = "Project Chimera SH-SIG-19 v4: Binary-VOLE + PCLMULQDQ + Cholesky gauge!";
    uint8_t *pk = malloc(PK_BYTES), *sig = malloc(c->sig_bytes);
    shsig_sk_t *sk = malloc(sizeof(shsig_sk_t));
    uint64_t kg_c[100], sg_c[100], vf_c[100];
    double kg_ms=0, sg_ms=0, vf_ms=0;
    for (int t = 0; t < trials; t++) {
        uint8_t s64[64], r32[32];
        for (int i=0;i<64;i++) s64[i]=(uint8_t)((t*41+i*17+3)&0xFF);
        for (int i=0;i<32;i++) r32[i]=(uint8_t)((t*29+i*13+7)&0xFF);
        double t0 = now_ms(); uint64_t c0 = __rdtsc(); shsig_keygen(s64, pk, sk); uint64_t c1 = __rdtsc(); kg_c[t]=c1-c0; kg_ms+=now_ms()-t0;
        t0 = now_ms(); c0 = __rdtsc(); shsig_sign(c, sk, msg, sizeof(msg)-1, r32, sig); c1 = __rdtsc(); sg_c[t]=c1-c0; sg_ms+=now_ms()-t0;
        t0 = now_ms(); c0 = __rdtsc(); int ok = shsig_verify(c, pk, msg, sizeof(msg)-1, sig); c1 = __rdtsc(); vf_c[t]=c1-c0; vf_ms+=now_ms()-t0;
        if (!ok) { printf("FAIL valid %s trial %d\n", c->name, t); exit(1); }
        sig[200] ^= 1; if (shsig_verify(c, pk, msg, sizeof(msg)-1, sig)) { printf("FAIL sig tamper %s\n", c->name); exit(1); }
        sig[200] ^= 1; if (shsig_verify(c, pk, (const uint8_t*)"bad!", 4, sig)) { printf("FAIL msg tamper %s\n", c->name); exit(1); }
    }
    sk->w[10] ^= 1; uint8_t r32[32] = {9};
    shsig_sign(c, sk, msg, sizeof(msg)-1, r32, sig);
    if (shsig_verify(c, pk, msg, sizeof(msg)-1, sig)) { printf("FAIL soundness %s!\n", c->name); exit(1); }
    qsort(kg_c, (size_t)trials, 8, cmp_u64); qsort(sg_c, (size_t)trials, 8, cmp_u64); qsort(vf_c, (size_t)trials, 8, cmp_u64);
    printf("%-11s (%3d/%3d OK+Tamper+Sound): PK=%3dB Sig=%4zuB (%.2fKB) | Med Mcyc: KG=%.3f Sign=%5.2f Ver=%5.2f | Mean ms: Sign=%5.2f Ver=%5.2f\n",
           c->name, trials, trials, PK_BYTES, c->sig_bytes, c->sig_bytes/1024.0,
           kg_c[trials/2]/1e6, sg_c[trials/2]/1e6, vf_c[trials/2]/1e6, sg_ms/trials, vf_ms/trials);
    free(pk); free(sig); free(sk);
}

static void print_kat(const shsig_cfg_t *c) {
    const uint8_t msg[] = "Project Chimera SH-SIG-19 v4: Binary-VOLE + PCLMULQDQ + Cholesky gauge!";
    uint8_t s64[64], r32[32], pk[PK_BYTES], *sig = malloc(c->sig_bytes); shsig_sk_t sk;
    for (int i=0;i<64;i++) s64[i]=(uint8_t)(i*17+3);
    for (int i=0;i<32;i++) r32[i]=(uint8_t)(i*13+7);
    shsig_keygen(s64, pk, &sk);
    shsig_sign(c, &sk, msg, sizeof(msg)-1, r32, sig);
    if (!shsig_verify(c, pk, msg, sizeof(msg)-1, sig)) { fprintf(stderr, "KAT fail %s\n", c->name); exit(1); }
    uint8_t hpk[32], hsig[32]; sha3_256(pk, PK_BYTES, hpk); sha3_256(sig, c->sig_bytes, hsig);
    printf("KAT %s ", c->name);
    for (int i=0;i<32;i++) printf("%02x", hpk[i]);
    printf(" ");
    for (int i=0;i<32;i++) printf("%02x", hsig[i]);
    printf("\n");
    free(sig);
}

int main(int argc, char **argv) {
    init_omega(); init_w_idx();
    shsig_cfg_t cf, cs;
    const int df[16] = {8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8};
    const int ds[11] = {12,12,12,12,12,12,12,11,11,11,11};
    init_shsig_cfg(&cf, "SH-SIG-19f", 16, df);
    init_shsig_cfg(&cs, "SH-SIG-19s", 11, ds);
    if (argc > 1 && strcmp(argv[1], "--kat") == 0) { print_kat(&cf); print_kat(&cs); return 0; }
    if (argc > 1 && strcmp(argv[1], "--asan") == 0) { bench_sig(&cf, 3); bench_sig(&cs, 2); return 0; }
    bench_sig(&cf, 100);
    bench_sig(&cs, 20);
    return 0;
}
'''


def build_shsig_v4_c() -> str:
    return (
        "#include <stdio.h>\n#include <stdint.h>\n#include <stdlib.h>\n#include <string.h>\n"
        "#include <time.h>\n#include <wmmintrin.h>\n#include <immintrin.h>\n#include <x86intrin.h>\n\n"
        + gen_keccak_x1_x4() + "\n" + SHSIG_V4_BODY
    )


if __name__ == "__main__":
    with open("shsig_v4.c", "w", encoding="utf-8") as f:
        f.write(build_shsig_v4_c())
    print("[OK] Wrote shsig_v4.c (compile: gcc -O3 -Wall -Wextra -mpclmul -mavx2 shsig_v4.c -o shsig_v4)")