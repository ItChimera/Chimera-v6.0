/*
 * Project Chimera v6.0 — Native C11 Chimera-QG v3.1 (XOF/AEAD) + ChimeraSLH (slh-demo & slh-128f)
 * Author: Daniel Jimenez (djimenez03@fisher.edu)
 * Compile: gcc -O3 -Wall -Wextra chimera_qg_slh.c -o chimera_qg_slh
 * 100% bit-for-bit KAT-compatible with chimera_v56.py (layer << 56 fix applied).
 */

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <x86intrin.h>

#define P64 0xFFFFFFFFFFFFFFC5ULL

typedef unsigned __int128 u128;

static inline uint64_t mod_p64_u64(uint64_t a) {
    uint64_t mask = (uint64_t)(-(uint64_t)(a >= P64));
    return a - (P64 & mask);
}
static inline uint64_t add_p64(uint64_t a, uint64_t b) {
    u128 s = (u128)a + (u128)b;
    return mod_p64_u64((uint64_t)s + 59ULL * (uint64_t)(s >> 64));
}
static inline uint64_t mul_p64(uint64_t a, uint64_t b) {
    u128 p = (u128)a * (u128)b;
    u128 r = (u128)(uint64_t)p + (u128)(uint64_t)(p >> 64) * 59ULL;
    return mod_p64_u64((uint64_t)r + 59ULL * (uint64_t)(r >> 64));
}

typedef struct { uint64_t ka, kb, kc; } qg_rk_t;

static inline uint64_t sbox_qg(uint64_t u, const qg_rk_t *rk) {
    uint64_t u2 = mul_p64(u, u), u3 = mul_p64(u2, u), u5 = mul_p64(u3, u2);
    return add_p64(add_p64(u5, mul_p64(rk->ka, u3)), add_p64(mul_p64(rk->kb, u), rk->kc));
}
static inline void qg_op(uint64_t x0, uint64_t x1, uint64_t y0, uint64_t y1, const qg_rk_t *rk, uint64_t *z1, uint64_t *z2) {
    uint64_t o1 = add_p64(add_p64(x0, y0), sbox_qg(mul_p64(x1, y1), rk));
    uint64_t o2 = add_p64(add_p64(x1, y1), sbox_qg(o1, rk));
    *z1 = o1; *z2 = o2;
}

static void qg_round_keys(const uint8_t key32[32], qg_rk_t rkeys[16]) {
    uint64_t limbs[4] = {0}, rem = 0;
    for (int i = 0; i < 4; i++)
        for (int b = 0; b < 7; b++) limbs[i] |= (uint64_t)key32[i * 7 + b] << (8 * b);
    for (int b = 0; b < 4; b++) rem |= (uint64_t)key32[28 + b] << (8 * b);
    for (int r = 0; r < 16; r++) {
        uint64_t c_r = 0x9E3779B97F4A7C15ULL * (uint64_t)(r + 1);
        u128 a1 = (u128)(limbs[r % 4] ^ (rem << (r % 17))) + (u128)c_r;
        u128 a2 = (u128)(limbs[(r + 1) % 4] ^ (rem >> (r % 13))) + (u128)(c_r ^ 0xBF58476D1CE4E5B9ULL);
        u128 a3 = (u128)(limbs[(r + 2) % 4] ^ limbs[(r + 3) % 4]) + (u128)(c_r ^ 0x94D049BB133111EBULL);
        rkeys[r].ka = mod_p64_u64((uint64_t)a1 + 59ULL * (uint64_t)(a1 >> 64)) | 1ULL;
        rkeys[r].kb = mod_p64_u64((uint64_t)a2 + 59ULL * (uint64_t)(a2 >> 64)) | 1ULL;
        rkeys[r].kc = mod_p64_u64((uint64_t)a3 + 59ULL * (uint64_t)(a3 >> 64)) | 1ULL;
    }
}

static qg_rk_t FIXED_QG_RKEYS[16];
static const int SHUF[8] = {3, 7, 2, 6, 1, 5, 0, 4};

static void qg_permute(uint64_t st[8][2], const qg_rk_t rkeys[16], int rounds) {
    uint64_t tmp[8][2];
    for (int r = 0; r < rounds; r++) {
        const qg_rk_t *rk = &rkeys[r & 15];
        for (int i = 0; i < 8; i++) qg_op(st[i][0], st[i][1], st[(i + 1) & 7][0], st[(i + 1) & 7][1], rk, &st[i][0], &st[i][1]);
        for (int i = 7; i >= 0; i--) qg_op(st[i][0], st[i][1], st[(i - 1) & 7][0], st[(i - 1) & 7][1], rk, &st[i][0], &st[i][1]);
        for (int i = 0; i < 8; i++) { tmp[i][0] = st[SHUF[i]][0]; tmp[i][1] = st[SHUF[i]][1]; }
        memcpy(st, tmp, sizeof(tmp));
    }
}

static inline void absorb_56(uint64_t st[8][2], const uint8_t blk[56]) {
    uint64_t w[7]; memcpy(w, blk, 56);
    st[0][0] = add_p64(st[0][0], mod_p64_u64(w[0])); st[0][1] = add_p64(st[0][1], mod_p64_u64(w[1]));
    st[1][0] = add_p64(st[1][0], mod_p64_u64(w[2])); st[1][1] = add_p64(st[1][1], mod_p64_u64(w[3]));
    st[2][0] = add_p64(st[2][0], mod_p64_u64(w[4])); st[2][1] = add_p64(st[2][1], mod_p64_u64(w[5]));
    st[3][0] = add_p64(st[3][0], mod_p64_u64(w[6]));
}
static inline void squeeze_56(const uint64_t st[8][2], uint8_t out[56]) {
    uint64_t w[7] = {st[0][0], st[0][1], st[1][0], st[1][1], st[2][0], st[2][1], st[3][0]};
    memcpy(out, w, 56);
}

static void qg_xof(const uint8_t *data, size_t len, uint8_t *out, size_t out_bytes, const char *domain) {
    uint64_t st[8][2] = {{0}};
    uint8_t dom[16] = {0}; size_t dlen = strlen(domain); if (dlen > 16) dlen = 16; memcpy(dom, domain, dlen);
    size_t padded_base = 16 + len + 1, pad_zeros = (56 - (padded_base % 56)) % 56, total = padded_base + pad_zeros + 56;
    uint8_t *buf = calloc(1, total);
    memcpy(buf, dom, 16); if (len) memcpy(buf + 16, data, len); buf[16 + len] = 0x80;
    uint64_t len64 = (uint64_t)len; memcpy(buf + padded_base + pad_zeros, &len64, 8);
    for (size_t off = 0; off < total; off += 56) { absorb_56(st, buf + off); qg_permute(st, FIXED_QG_RKEYS, 12); }
    free(buf);
    qg_permute(st, FIXED_QG_RKEYS, 16);
    size_t pos = 0;
    while (pos < out_bytes) {
        uint8_t blk[56]; squeeze_56(st, blk);
        size_t take = (out_bytes - pos < 56) ? (out_bytes - pos) : 56;
        memcpy(out + pos, blk, take); pos += take;
        if (pos < out_bytes) qg_permute(st, FIXED_QG_RKEYS, 12);
    }
}

static void qg_aead_encrypt(const uint8_t key32[32], const uint8_t nonce16[16], const uint8_t *ad, size_t ad_len,
                            const uint8_t *pt, size_t pt_len, uint8_t *ct, uint8_t tag[64]) {
    qg_rk_t rkeys[16]; qg_round_keys(key32, rkeys);
    uint64_t n0, n1; memcpy(&n0, nonce16, 8); memcpy(&n1, nonce16 + 8, 8);
    n0 = mod_p64_u64(n0); n1 = mod_p64_u64(n1);
    uint64_t st[8][2]; st[0][0] = n0; st[0][1] = n1;
    for (int i = 1; i < 8; i++) { st[i][0] = (uint64_t)(i + 1); st[i][1] = mod_p64_u64(n0 ^ ((uint64_t)i * 0x9E3779B9ULL)); }
    qg_permute(st, rkeys, 16);
    size_t ad_base = ad_len + 1, ad_tot = ad_base + ((56 - (ad_base % 56)) % 56);
    uint8_t *ad_buf = calloc(1, ad_tot); if (ad_len) memcpy(ad_buf, ad, ad_len); ad_buf[ad_len] = 0x80;
    for (size_t off = 0; off < ad_tot; off += 56) { absorb_56(st, ad_buf + off); qg_permute(st, rkeys, 12); }
    free(ad_buf);
    st[7][1] = add_p64(st[7][1], 1);
    for (size_t off = 0; off < pt_len; off += 56) {
        size_t clen = (pt_len - off < 56) ? (pt_len - off) : 56;
        uint8_t ks[56], blk[56] = {0}; squeeze_56(st, ks);
        for (size_t i = 0; i < clen; i++) ct[off + i] = pt[off + i] ^ ks[i];
        memcpy(blk, pt + off, clen); if (clen < 56) blk[clen] = 0x80;
        absorb_56(st, blk); qg_permute(st, rkeys, 12);
    }
    st[6][0] = add_p64(st[6][0], mod_p64_u64((uint64_t)ad_len));
    st[6][1] = add_p64(st[6][1], mod_p64_u64((uint64_t)pt_len));
    qg_permute(st, rkeys, 16);
    squeeze_56(st, tag); memcpy(tag + 56, &st[3][1], 8);
}

static void qg_tweak(const qg_rk_t rkeys[16], uint64_t dom, uint64_t a0, uint64_t a1, uint64_t a2,
                     const uint8_t left32[32], const uint8_t right32[32], uint8_t out32[32]) {
    uint64_t l[4], r[4]; memcpy(l, left32, 32);
    if (right32) memcpy(r, right32, 32); else memset(r, 0, 32);
    uint64_t st[8][2] = {
        {mod_p64_u64(l[0]), mod_p64_u64(l[1])}, {mod_p64_u64(l[2]), mod_p64_u64(l[3])},
        {mod_p64_u64(r[0]), mod_p64_u64(r[1])}, {mod_p64_u64(r[2]), mod_p64_u64(r[3])},
        {mod_p64_u64(dom),  mod_p64_u64(a0)},   {mod_p64_u64(a1),   mod_p64_u64(a2)}, {1, 2}, {3, 4}
    };
    qg_permute(st, rkeys, 12);
    uint8_t blk[56]; squeeze_56(st, blk); memcpy(out32, blk, 32);
}

static void wots_digits(const uint8_t msg32[32], uint8_t digs[67]) {
    int csum = 0;
    for (int i = 0; i < 32; i++) {
        uint8_t d0 = msg32[i] & 0x0F, d1 = (msg32[i] >> 4) & 0x0F;
        digs[2 * i] = d0; digs[2 * i + 1] = d1; csum += (15 - d0) + (15 - d1);
    }
    digs[64] = (uint8_t)(csum & 0x0F); digs[65] = (uint8_t)((csum >> 4) & 0x0F); digs[66] = (uint8_t)((csum >> 8) & 0x0F);
}

static void slh_wots_pk(const uint8_t sk_seed[32], const qg_rk_t rkeys[16], uint64_t layer, uint64_t tree_idx, uint64_t leaf_idx, uint8_t pk32[32]) {
    uint64_t adrs_hi = (layer << 56) | tree_idx;
    uint8_t pks[67][32];
    for (int i = 0; i < 67; i++) {
        uint8_t cur[32]; qg_tweak(rkeys, 10, adrs_hi, leaf_idx, (uint64_t)i, sk_seed, NULL, cur);
        for (int s = 0; s < 15; s++) qg_tweak(rkeys, 11, adrs_hi, (leaf_idx << 8) | (uint64_t)i, (uint64_t)s, cur, NULL, cur);
        memcpy(pks[i], cur, 32);
    }
    memcpy(pk32, pks[0], 32);
    for (int i = 1; i < 67; i++) qg_tweak(rkeys, 12, adrs_hi, leaf_idx, (uint64_t)(i * 32), pk32, pks[i], pk32);
}

static void slh_wots_sign(const uint8_t sk_seed[32], const qg_rk_t rkeys[16], uint64_t layer, uint64_t tree_idx, uint64_t leaf_idx, const uint8_t msg32[32], uint8_t sig[67 * 32]) {
    uint8_t digs[67]; wots_digits(msg32, digs);
    uint64_t adrs_hi = (layer << 56) | tree_idx;
    for (int i = 0; i < 67; i++) {
        uint8_t cur[32]; qg_tweak(rkeys, 10, adrs_hi, leaf_idx, (uint64_t)i, sk_seed, NULL, cur);
        for (int s = 0; s < digs[i]; s++) qg_tweak(rkeys, 11, adrs_hi, (leaf_idx << 8) | (uint64_t)i, (uint64_t)s, cur, NULL, cur);
        memcpy(sig + i * 32, cur, 32);
    }
}

static void slh_wots_pk_from_sig(const qg_rk_t rkeys[16], uint64_t layer, uint64_t tree_idx, uint64_t leaf_idx, const uint8_t msg32[32], const uint8_t sig[67 * 32], uint8_t pk32[32]) {
    uint8_t digs[67], pks[67][32]; wots_digits(msg32, digs);
    uint64_t adrs_hi = (layer << 56) | tree_idx;
    for (int i = 0; i < 67; i++) {
        uint8_t cur[32]; memcpy(cur, sig + i * 32, 32);
        for (int s = digs[i]; s < 15; s++) qg_tweak(rkeys, 11, adrs_hi, (leaf_idx << 8) | (uint64_t)i, (uint64_t)s, cur, NULL, cur);
        memcpy(pks[i], cur, 32);
    }
    memcpy(pk32, pks[0], 32);
    for (int i = 1; i < 67; i++) qg_tweak(rkeys, 12, adrs_hi, leaf_idx, (uint64_t)(i * 32), pk32, pks[i], pk32);
}

static void xmss_sign_and_root(const uint8_t sk_seed[32], const qg_rk_t rkeys[16], uint64_t layer, uint64_t tree_idx, int h_l, uint64_t leaf_idx, const uint8_t *msg32, uint8_t root32[32], uint8_t *sig_out) {
    int n = 1 << h_l, cur_n = n; uint8_t nodes[64][32];
    for (int l = 0; l < n; l++) slh_wots_pk(sk_seed, rkeys, layer, tree_idx, (uint64_t)l, nodes[l]);
    if (msg32) slh_wots_sign(sk_seed, rkeys, layer, tree_idx, leaf_idx, msg32, sig_out);
    uint8_t *auth = sig_out ? (sig_out + 67 * 32) : NULL;
    uint64_t idx = leaf_idx;
    for (int lvl = 0; lvl < h_l; lvl++) {
        if (msg32) memcpy(auth + lvl * 32, nodes[idx ^ 1], 32);
        for (int j = 0; j < cur_n; j += 2) qg_tweak(rkeys, 13, (layer << 56) | tree_idx, (uint64_t)lvl, (uint64_t)(j >> 1), nodes[j], nodes[j + 1], nodes[j >> 1]);
        cur_n >>= 1; idx >>= 1;
    }
    memcpy(root32, nodes[0], 32);
}

static void xmss_root_from_sig(const qg_rk_t rkeys[16], uint64_t layer, uint64_t tree_idx, int h_l, uint64_t leaf_idx, const uint8_t msg32[32], const uint8_t *xmss_sig, uint8_t root32[32]) {
    uint8_t node[32]; slh_wots_pk_from_sig(rkeys, layer, tree_idx, leaf_idx, msg32, xmss_sig, node);
    const uint8_t *auth = xmss_sig + 67 * 32; uint64_t idx = leaf_idx;
    for (int lvl = 0; lvl < h_l; lvl++) {
        const uint8_t *sib = auth + lvl * 32;
        if ((idx & 1) == 0) qg_tweak(rkeys, 13, (layer << 56) | tree_idx, (uint64_t)lvl, idx >> 1, node, sib, node);
        else                qg_tweak(rkeys, 13, (layer << 56) | tree_idx, (uint64_t)lvl, idx >> 1, sib, node, node);
        idx >>= 1;
    }
    memcpy(root32, node, 32);
}

static uint64_t extract_bits_le(const uint8_t md[32], int bit_off, int width) {
    uint64_t v = 0;
    for (int b = 0; b < width; b++) { int pos = bit_off + b; v |= (uint64_t)((md[pos >> 3] >> (pos & 7)) & 1U) << b; }
    return v;
}

static void fors_sign_and_pk(const uint8_t sk_seed[32], const qg_rk_t rkeys[16], uint64_t tree_idx, int k_fors, int a_fors, const uint8_t md[32], uint8_t pk_fors[32], uint8_t *sig_out) {
    int n_leaves = 1 << a_fors; uint8_t roots[40][32] = {{0}}; size_t spos = 0;
    for (int t = 0; t < k_fors; t++) {
        uint64_t idx = extract_bits_le(md, t * a_fors, a_fors), cidx = idx;
        uint8_t nodes[64][32];
        for (int j = 0; j < n_leaves; j++) {
            uint8_t sk_val[32]; qg_tweak(rkeys, 20, tree_idx, (uint64_t)t, (uint64_t)j, sk_seed, NULL, sk_val);
            qg_tweak(rkeys, 21, tree_idx, (uint64_t)t, (uint64_t)j, sk_val, NULL, nodes[j]);
            if ((uint64_t)j == idx) { memcpy(sig_out + spos, sk_val, 32); spos += 32; }
        }
        int cur_n = n_leaves;
        for (int lvl = 0; lvl < a_fors; lvl++) {
            memcpy(sig_out + spos, nodes[cidx ^ 1], 32); spos += 32;
            for (int p = 0; p < cur_n; p += 2) qg_tweak(rkeys, 22, tree_idx, ((uint64_t)t << 8) | (uint64_t)lvl, (uint64_t)(p >> 1), nodes[p], nodes[p + 1], nodes[p >> 1]);
            cur_n >>= 1; cidx >>= 1;
        }
        memcpy(roots[t], nodes[0], 32);
    }
    memcpy(pk_fors, roots[0], 32);
    for (int i = 1; i < k_fors; i++) qg_tweak(rkeys, 23, tree_idx, (uint64_t)i, 0, pk_fors, roots[i], pk_fors);
}

static void fors_pk_from_sig(const qg_rk_t rkeys[16], uint64_t tree_idx, int k_fors, int a_fors, const uint8_t md[32], const uint8_t *fors_sig, uint8_t pk_fors[32]) {
    size_t stride = (size_t)(32 * (1 + a_fors)); uint8_t roots[40][32] = {{0}};
    for (int t = 0; t < k_fors; t++) {
        uint64_t idx = extract_bits_le(md, t * a_fors, a_fors), cidx = idx;
        const uint8_t *chunk = fors_sig + (size_t)t * stride;
        uint8_t node[32]; qg_tweak(rkeys, 21, tree_idx, (uint64_t)t, idx, chunk, NULL, node);
        for (int lvl = 0; lvl < a_fors; lvl++) {
            const uint8_t *sib = chunk + (1 + lvl) * 32;
            if ((cidx & 1) == 0) qg_tweak(rkeys, 22, tree_idx, ((uint64_t)t << 8) | (uint64_t)lvl, cidx >> 1, node, sib, node);
            else                 qg_tweak(rkeys, 22, tree_idx, ((uint64_t)t << 8) | (uint64_t)lvl, cidx >> 1, sib, node, node);
            cidx >>= 1;
        }
        memcpy(roots[t], node, 32);
    }
    memcpy(pk_fors, roots[0], 32);
    for (int i = 1; i < k_fors; i++) qg_tweak(rkeys, 23, tree_idx, (uint64_t)i, 0, pk_fors, roots[i], pk_fors);
}

typedef struct { const char *name; int d, h_l, k_fors, a_fors, H; size_t sig_bytes; } slh_cfg_t;
static void init_slh_cfg(slh_cfg_t *c, const char *name, int d, int h_l, int k_fors, int a_fors) {
    c->name=name; c->d=d; c->h_l=h_l; c->k_fors=k_fors; c->a_fors=a_fors; c->H=d*h_l;
    c->sig_bytes = 32 + (size_t)k_fors * 32 * (size_t)(1 + a_fors) + (size_t)d * (size_t)(67 * 32 + h_l * 32);
}

static void slh_keygen(const slh_cfg_t *c, const uint8_t sk_seed[32], const uint8_t pub_seed[32], uint8_t pk[64]) {
    qg_rk_t rkeys[16]; qg_round_keys(pub_seed, rkeys);
    xmss_sign_and_root(sk_seed, rkeys, (uint64_t)(c->d - 1), 0, c->h_l, 0, NULL, pk, NULL);
    memcpy(pk + 32, pub_seed, 32);
}

static void slh_sign(const slh_cfg_t *c, const uint8_t sk_seed[32], const uint8_t sk_prf[32], const uint8_t pk[64], const uint8_t *msg, size_t mlen, uint8_t *sig) {
    qg_rk_t rkeys[16], prf_rk[16]; qg_round_keys(pk + 32, rkeys); qg_round_keys(sk_prf, prf_rk);
    uint8_t m_dig[32], R[32], h_all[40];
    qg_xof(msg, mlen, m_dig, 32, "SLH-MSG");
    qg_tweak(prf_rk, 30, (uint64_t)mlen, 0, 0, m_dig, NULL, R);
    uint8_t *hm_in = malloc(96 + mlen); memcpy(hm_in, R, 32); memcpy(hm_in + 32, pk, 64); if (mlen) memcpy(hm_in + 96, msg, mlen);
    qg_xof(hm_in, 96 + mlen, h_all, 40, "SLH-HMSG"); free(hm_in);
    uint64_t raw_idx; memcpy(&raw_idx, h_all + 32, 8);
    uint64_t total_idx = raw_idx & ((1ULL << c->H) - 1ULL), leaf_mask = (1ULL << c->h_l) - 1ULL;
    uint64_t cur_leaf = total_idx & leaf_mask, cur_tree = total_idx >> c->h_l;
    memcpy(sig, R, 32);
    size_t fors_len = (size_t)c->k_fors * 32 * (size_t)(1 + c->a_fors), xmss_len = (size_t)(67 * 32 + c->h_l * 32);
    uint8_t cur_msg[32];
    fors_sign_and_pk(sk_seed, rkeys, total_idx, c->k_fors, c->a_fors, h_all, cur_msg, sig + 32);
    for (int layer = 0; layer < c->d; layer++) {
        uint8_t root_l[32];
        xmss_sign_and_root(sk_seed, rkeys, (uint64_t)layer, cur_tree, c->h_l, cur_leaf, cur_msg, root_l, sig + 32 + fors_len + (size_t)layer * xmss_len);
        memcpy(cur_msg, root_l, 32); cur_leaf = cur_tree & leaf_mask; cur_tree >>= c->h_l;
    }
}

static int slh_verify(const slh_cfg_t *c, const uint8_t pk[64], const uint8_t *msg, size_t mlen, const uint8_t *sig) {
    qg_rk_t rkeys[16]; qg_round_keys(pk + 32, rkeys);
    uint8_t *hm_in = malloc(96 + mlen), h_all[40];
    memcpy(hm_in, sig, 32); memcpy(hm_in + 32, pk, 64); if (mlen) memcpy(hm_in + 96, msg, mlen);
    qg_xof(hm_in, 96 + mlen, h_all, 40, "SLH-HMSG"); free(hm_in);
    uint64_t raw_idx; memcpy(&raw_idx, h_all + 32, 8);
    uint64_t total_idx = raw_idx & ((1ULL << c->H) - 1ULL), leaf_mask = (1ULL << c->h_l) - 1ULL;
    uint64_t cur_leaf = total_idx & leaf_mask, cur_tree = total_idx >> c->h_l;
    size_t fors_len = (size_t)c->k_fors * 32 * (size_t)(1 + c->a_fors), xmss_len = (size_t)(67 * 32 + c->h_l * 32);
    uint8_t cur_msg[32];
    fors_pk_from_sig(rkeys, total_idx, c->k_fors, c->a_fors, h_all, sig + 32, cur_msg);
    for (int layer = 0; layer < c->d; layer++) {
        xmss_root_from_sig(rkeys, (uint64_t)layer, cur_tree, c->h_l, cur_leaf, cur_msg, sig + 32 + fors_len + (size_t)layer * xmss_len, cur_msg);
        cur_leaf = cur_tree & leaf_mask; cur_tree >>= c->h_l;
    }
    return memcmp(cur_msg, pk, 32) == 0;
}

static double now_ms(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6; }

int main(int argc, char **argv) {
    qg_round_keys((const uint8_t*)"CHIMERA-QG31-FIXED-SPONGE-PERM!!", FIXED_QG_RKEYS);
    if (argc > 1 && strcmp(argv[1], "--kat") == 0) {
        const uint8_t msg[] = "Chimera-QG v3.1 KAT message!";
        uint8_t xout[64]; qg_xof(msg, strlen((const char*)msg), xout, 64, "QG31-XOF");
        printf("XOF "); for (int i = 0; i < 64; i++) printf("%02x", xout[i]); printf("\n");
        uint8_t key[32], nonce[16], ct[64], tag[64];
        for (int i = 0; i < 32; i++) key[i] = (uint8_t)(i * 7 + 3);
        for (int i = 0; i < 16; i++) nonce[i] = (uint8_t)(i * 13 + 5);
        const uint8_t ad[] = "AD-v56", pt[] = "Authenticated QG-v3.1 payload!!";
        qg_aead_encrypt(key, nonce, ad, 6, pt, strlen((const char*)pt), ct, tag);
        printf("AEAD "); for (size_t i = 0; i < strlen((const char*)pt); i++) printf("%02x", ct[i]);
        printf(" "); for (int i = 0; i < 64; i++) printf("%02x", tag[i]); printf("\n");
        slh_cfg_t demo; init_slh_cfg(&demo, "slh-demo", 3, 2, 16, 4);
        uint8_t sk_seed[32], sk_prf[32], pub_seed[32], pk[64], hsig[32];
        for (int i = 0; i < 32; i++) { sk_seed[i] = (uint8_t)(i + 1); sk_prf[i] = (uint8_t)(i + 33); pub_seed[i] = (uint8_t)(i + 65); }
        uint8_t *sig = malloc(demo.sig_bytes);
        slh_keygen(&demo, sk_seed, pub_seed, pk);
        slh_sign(&demo, sk_seed, sk_prf, pk, msg, strlen((const char*)msg), sig);
        if (!slh_verify(&demo, pk, msg, strlen((const char*)msg), sig)) { fprintf(stderr, "demo verify fail!\n"); return 1; }
        qg_xof(sig, demo.sig_bytes, hsig, 32, "SLH-KAT");
        printf("SLH_DEMO "); for (int i = 0; i < 64; i++) printf("%02x", pk[i]);
        printf(" "); for (int i = 0; i < 32; i++) printf("%02x", hsig[i]); printf("\n");
        free(sig); return 0;
    }

    size_t SZ = 65536;
    uint8_t *in = malloc(SZ), *out = malloc(SZ), key[32] = {1}, nonce[16] = {2}, tag[64];
    for (size_t i = 0; i < SZ; i++) in[i] = (uint8_t)(i * 17 + 3);
    qg_xof(in, 1024, out, 64, "QG31-XOF");
    uint64_t c0 = __rdtsc(); double t0 = now_ms();
    qg_xof(in, SZ, out, 64, "QG31-XOF");
    uint64_t c1 = __rdtsc(); double t1 = now_ms();
    printf("Chimera-QG v3.1 XOF  (64 KB absorb): %.1f cyc/B | %.2f MB/s (%.2f ms)\n", (double)(c1 - c0) / SZ, (SZ / 1e6) / ((t1 - t0) / 1e3), t1 - t0);
    c0 = __rdtsc(); t0 = now_ms();
    qg_aead_encrypt(key, nonce, in, 32, in, SZ, out, tag);
    c1 = __rdtsc(); t1 = now_ms();
    printf("Chimera-QG v3.1 AEAD (64 KB enc+tag): %.1f cyc/B | %.2f MB/s (%.2f ms)\n", (double)(c1 - c0) / SZ, (SZ / 1e6) / ((t1 - t0) / 1e3), t1 - t0);
    free(in); free(out);

    slh_cfg_t cfgs[2];
    init_slh_cfg(&cfgs[0], "slh-demo", 3, 2, 16, 4);
    init_slh_cfg(&cfgs[1], "slh-128f", 12, 5, 33, 6);
    const uint8_t msg[] = "Chimera v6.0 NIST-L1 stateless post-quantum signature test!";
    for (int k = 0; k < 2; k++) {
        slh_cfg_t *c = &cfgs[k];
        uint8_t sk_seed[32], sk_prf[32], pub_seed[32], pk[64];
        for (int i = 0; i < 32; i++) { sk_seed[i] = (uint8_t)(i + 1 + k * 10); sk_prf[i] = (uint8_t)(i + 33); pub_seed[i] = (uint8_t)(i + 65); }
        uint8_t *sig = malloc(c->sig_bytes);
        int reps = (k == 0) ? 10 : 3;
        double kg_ms = 0, sg_ms = 0, vf_ms = 0;
        for (int r = 0; r < reps; r++) {
            t0 = now_ms(); slh_keygen(c, sk_seed, pub_seed, pk); kg_ms += now_ms() - t0;
            t0 = now_ms(); slh_sign(c, sk_seed, sk_prf, pk, msg, sizeof(msg), sig); sg_ms += now_ms() - t0;
            t0 = now_ms(); int ok = slh_verify(c, pk, msg, sizeof(msg), sig); vf_ms += now_ms() - t0;
            if (!ok) { printf("FAIL verify %s\n", c->name); return 1; }
            sig[100] ^= 1;
            if (slh_verify(c, pk, msg, sizeof(msg), sig)) { printf("FAIL tamper %s\n", c->name); return 1; }
        }
        printf("ChimeraSLH %-9s (%d/%d OK+Tamper): PK=64B Sig=%5zuB | Mean ms: KG=%6.2f  Sign=%7.2f  Verify=%5.2f\n",
               c->name, reps, reps, c->sig_bytes, kg_ms / reps, sg_ms / reps, vf_ms / reps);
        free(sig);
    }
    return 0;
}