#!/usr/bin/env python3
"""Upgrades chimera.py + gen_chimera_v55_c.py into hardened v5.6 (chimera_v56.py + chimera_v56.c)."""

from gen_chimera_v55_c import build_chimera_v55_c

with open("chimera.py", "r", encoding="utf-8") as f:
    py_v55 = f.read()

py_v56 = py_v55.replace("(layer << 48) | tree_idx", "(layer << 56) | tree_idx")
assert "(layer << 48)" not in py_v56
with open("chimera_v56.py", "w", encoding="utf-8") as f:
    f.write(py_v56)

c_v56 = build_chimera_v55_c()

old_pack = """static void pack_vec_fast(const cfg_t *c, const gfv *vec, uint8_t *out) {
    memset(out,0,c->vec_bytes); int bp=0,K=c->K,Kh=K-64;
    for(int i=0;i<c->n_active;i++){ uint64_t lo=(uint64_t)_mm_cvtsi128_si64(vec[i]), hi=(uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(vec[i],8));
        int bo=bp>>3,sh=bp&7; uint64_t t0; memcpy(&t0,out+bo,8); t0|=lo<<sh; memcpy(out+bo,&t0,8);
        uint64_t t1; memcpy(&t1,out+bo+8,8); t1|=(sh?(lo>>(64-sh)):0)|(hi<<sh); memcpy(out+bo+8,&t1,8);
        if(sh+Kh>64) out[bo+16]|=(uint8_t)(hi>>(64-sh)); bp+=K; }
}"""
new_pack = """static void pack_vec_fast(const cfg_t *c, const gfv *vec, uint8_t *out) {
    uint8_t tmp[2048];
    memset(tmp, 0, (size_t)c->vec_bytes + 24);
    int bp = 0, K = c->K, Kh = K - 64;
    for (int i = 0; i < c->n_active; i++) {
        uint64_t lo = (uint64_t)_mm_cvtsi128_si64(vec[i]);
        uint64_t hi = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(vec[i], 8));
        int bo = bp >> 3, sh = bp & 7;
        uint64_t t0; memcpy(&t0, tmp + bo, 8); t0 |= lo << sh; memcpy(tmp + bo, &t0, 8);
        uint64_t t1; memcpy(&t1, tmp + bo + 8, 8); t1 |= (sh ? (lo >> (64 - sh)) : 0) | (hi << sh); memcpy(tmp + bo + 8, &t1, 8);
        if (sh + Kh > 64) tmp[bo + 16] |= (uint8_t)(hi >> (64 - sh));
        bp += K;
    }
    memcpy(out, tmp, (size_t)c->vec_bytes);
}"""
assert old_pack in c_v56
c_v56 = c_v56.replace(old_pack, new_pack)

old_cond = "        uint64_t cond_u = (uint64_t)(!_mm_testz_si128(d_nz, d_nz) && (2 * L <= n)), cond_m64 = 0ULL - cond_u;"
new_cond = """        uint64_t d_nz_m64 = (uint64_t)_mm_cvtsi128_si64(d_nz);
        uint64_t le_m64 = (uint64_t)((int64_t)(2 * L - n - 1) >> 63);
        uint64_t cond_m64 = d_nz_m64 & le_m64;
        __asm__ volatile("" : "+r"(cond_m64));"""
assert old_cond in c_v56
c_v56 = c_v56.replace(old_cond, new_cond)

c_v56 = c_v56.replace(
    "static void ct_decode_D_v55(",
    "__attribute__((noinline, noclone))\nstatic void ct_decode_D_v55(",
)

old_symp = """    for(int sw=0;sw<6;sw++) for(int i=0;i<w;i++){ int js=(sw%2==0)?0:i+1, je=(sw%2==0)?i:w;
        for(int j=js;j<je;j++){ uint8_t bit=(raw[pos>>3]>>(pos&7))&1U; pos++;
            if(bit){A[i]^=A[j]; for(int r=0;r<w;r++) if((A[r]>>j)&1U) A[r]^=(uint16_t)(1U<<i);} } }
    gfv us[12]; for(int i=0;i<w;i++){ gfv u=gfv_zero(); for(int j=0;j<w;j++) if((A[i]>>j)&1U) u=_mm_xor_si128(u,vs[j]); us[i]=u; }"""
new_symp = """    for (int sw = 0; sw < 6; sw++) {
        for (int i = 0; i < w; i++) {
            int js = (sw % 2 == 0) ? 0 : i + 1, je = (sw % 2 == 0) ? i : w;
            for (int j = js; j < je; j++) {
                uint16_t bit = (uint16_t)((raw[pos >> 3] >> (pos & 7)) & 1U);
                pos++;
                uint16_t bm = (uint16_t)(0U - bit);
                A[i] ^= (uint16_t)(A[j] & bm);
                uint16_t bit_i = (uint16_t)((1U << i) & bm);
                for (int r = 0; r < w; r++) {
                    uint16_t rjm = (uint16_t)(0U - ((A[r] >> j) & 1U));
                    A[r] ^= (uint16_t)(bit_i & rjm);
                }
            }
        }
    }
    gfv us[12];
    for (int i = 0; i < w; i++) {
        gfv u = gfv_zero();
        for (int j = 0; j < w; j++) {
            int64_t m64 = 0LL - (int64_t)((A[i] >> j) & 1U);
            u = _mm_xor_si128(u, _mm_and_si128(vs[j], _mm_set1_epi64x(m64)));
        }
        us[i] = u;
    }"""
assert old_symp in c_v56
c_v56 = c_v56.replace(old_symp, new_symp)

old_ok = "uint8_t ok_mask = (uint8_t)(-(diff == 0));"
new_ok = "uint32_t d_u = (uint32_t)diff; uint8_t ok_mask = (uint8_t)(((d_u | (0U - d_u)) >> 31) - 1U);"
assert old_ok in c_v56
c_v56 = c_v56.replace(old_ok, new_ok)

old_main = """    if (argc > 1 && strcmp(argv[1], "--kat") == 0) {
        print_kat(&p1); print_kat(&p2); print_kat(&p3); print_kat(&p4);
        return 0;
    }"""
new_main = """    if (argc > 1 && strcmp(argv[1], "--kat") == 0) {
        print_kat(&p1); print_kat(&p2); print_kat(&p3); print_kat(&p4);
        return 0;
    }
    if (argc > 1 && strcmp(argv[1], "--asan") == 0) {
        cfg_t *all[4] = {&p1, &p2, &p3, &p4};
        for (int k = 0; k < 4; k++) {
            cfg_t *c = all[k];
            uint8_t s96[96], mb[32], ss1[32], ss2[32]; sk_obj_t sk;
            for (int i = 0; i < 96; i++) s96[i] = (uint8_t)(i * 19 + k + 1);
            for (int i = 0; i < 32; i++) mb[i]  = (uint8_t)(i * 11 + k + 5);
            uint8_t *pk = malloc((size_t)(32 + c->vec_bytes));
            uint8_t *ct = malloc((size_t)(2 * c->vec_bytes));
            kem_keygen(c, s96, pk, &sk);
            kem_encaps(c, mb, pk, ct, ss1);
            kem_decaps_v55(c, &sk, ct, ss2);
            if (memcmp(ss1, ss2, 32) != 0) { fprintf(stderr, "ASAN fail %s\\n", c->name); return 1; }
            free(pk); free(ct);
        }
        return 0;
    }"""
assert old_main in c_v56
c_v56 = c_v56.replace(old_main, new_main)

with open("chimera_v56.c", "w", encoding="utf-8") as f:
    f.write(c_v56)

print("[OK] Wrote hardened chimera_v56.py and chimera_v56.c")