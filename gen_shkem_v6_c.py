#!/usr/bin/env python3
"""Generates shkem_v6.c (C11 + AVX2, Lazy-Barrett constant-time RREF Schur decoder,
4-way AVX2 SHAKE256, 100% bit-for-bit KAT-compatible with shkem.py)."""


def gen_keccak_x1_x4() -> str:
    R = 1
    rcs = []
    for _ in range(24):
        rc = 0
        for j in range(7):
            if R & 1:
                rc |= 1 << ((1 << j) - 1)
            R = ((R << 1) ^ (0x71 if (R & 0x80) else 0)) & 0xFF
        rcs.append(rc)
    rc_c = ",\n    ".join(", ".join(f"0x{rcs[i + j]:016X}ULL" for j in range(4)) for i in range(0, 24, 4))
    names = ["Aba","Abe","Abi","Abo","Abu","Aga","Age","Agi","Ago","Agu","Aka","Ake","Aki","Ako","Aku","Ama","Ame","Ami","Amo","Amu","Asa","Ase","Asi","Aso","Asu"]
    enames = ["E" + n[1:] for n in names]
    x, y = 1, 0
    rot = [0] * 25
    for t in range(24):
        rot[x + 5 * y] = ((t + 1) * (t + 2) // 2) % 64
        x, y = y, (2 * x + 3 * y) % 5
    pi_src = [((xo + 3 * yo) % 5) + 5 * xo for yo in range(5) for xo in range(5)]

    def g1():
        ls = ["static void keccakf_fast(uint64_t *state) {",
              "    uint64_t " + ", ".join(names + enames) + ", BCa, BCe, BCi, BCo, BCu, Da, De, Di, Do, Du;"]
        for i, nm in enumerate(names):
            ls.append(f"    {nm} = state[{i}];")
        ls.append("    for (int round = 0; round < 24; round += 2) {")
        def er(in_n, out_n, rce):
            cv = ["BCa","BCe","BCi","BCo","BCu"]
            dv = ["Da","De","Di","Do","Du"]
            for c in range(5):
                ls.append(f"        {cv[c]} = " + "^".join(in_n[c + 5 * r] for r in range(5)) + ";")
            for c in range(5):
                ls.append(f"        {dv[c]} = {cv[(c - 1) % 5]} ^ ROL({cv[(c + 1) % 5]}, 1);")
            for yo in range(5):
                for xo in range(5):
                    si = pi_src[xo + 5 * yo]; sx = si % 5; ro = rot[si]
                    ex = f"({in_n[si]} ^ {dv[sx]})"
                    if ro > 0:
                        ex = f"ROL({ex}, {ro})"
                    ls.append(f"        {cv[xo]} = {ex};")
                for xo in range(5):
                    xr = f" ^ {rce}" if (xo == 0 and yo == 0) else ""
                    ls.append(f"        {out_n[xo + 5 * yo]} = {cv[xo]} ^ ((~{cv[(xo + 1) % 5]}) & {cv[(xo + 2) % 5]}){xr};")
        er(names, enames, "KECCAK_RC[round]")
        er(enames, names, "KECCAK_RC[round + 1]")
        ls.append("    }")
        for i, nm in enumerate(names):
            ls.append(f"    state[{i}] = {nm};")
        ls.append("}")
        return "\n".join(ls)

    def g4():
        ls = ["static void keccakf_x4_avx2(__m256i *state) {",
              "    __m256i " + ", ".join(names + enames) + ", BCa, BCe, BCi, BCo, BCu, Da, De, Di, Do, Du;"]
        for i, nm in enumerate(names):
            ls.append(f"    {nm} = state[{i}];")
        ls.append("    for (int round = 0; round < 24; round += 2) {")
        def er(in_n, out_n, rce):
            cv = ["BCa","BCe","BCi","BCo","BCu"]
            dv = ["Da","De","Di","Do","Du"]
            for c in range(5):
                ls.append(f"        {cv[c]} = " + "^".join(in_n[c + 5 * r] for r in range(5)) + ";")
            for c in range(5):
                ls.append(f"        {dv[c]} = _mm256_xor_si256({cv[(c - 1) % 5]}, ROL_X4({cv[(c + 1) % 5]}, 1));")
            for yo in range(5):
                for xo in range(5):
                    si = pi_src[xo + 5 * yo]; sx = si % 5; ro = rot[si]
                    ex = f"_mm256_xor_si256({in_n[si]}, {dv[sx]})"
                    if ro > 0:
                        ex = f"ROL_X4({ex}, {ro})"
                    ls.append(f"        {cv[xo]} = {ex};")
                for xo in range(5):
                    base = f"_mm256_xor_si256({cv[xo]}, _mm256_andnot_si256({cv[(xo + 1) % 5]}, {cv[(xo + 2) % 5]}))"
                    if xo == 0 and yo == 0:
                        base = f"_mm256_xor_si256({base}, _mm256_set1_epi64x((long long){rce}))"
                    ls.append(f"        {out_n[xo + 5 * yo]} = {base};")
        er(names, enames, "KECCAK_RC[round]")
        er(enames, names, "KECCAK_RC[round + 1]")
        ls.append("    }")
        for i, nm in enumerate(names):
            ls.append(f"    state[{i}] = {nm};")
        ls.append("}")
        return "\n".join(ls)

    return f"""static const uint64_t KECCAK_RC[24] = {{\n    {rc_c}\n}};
#define ROL(a, o) (((a) << (o)) | ((a) >> (64 - (o))))
#define ROL_X4(a, o) _mm256_or_si256(_mm256_slli_epi64((a), (o)), _mm256_srli_epi64((a), 64 - (o)))
{g1()}
{g4()}"""


def gen_lazy_schur(name: str, NBLKS: int) -> str:
    lines = [f"""__attribute__((noinline, noclone))
static void {name}(int n, const int16_t D[MAX_N][STRIDE], int16_t M_rec[S_MSG][S_MSG]) {{
    const __m256i qinv = _mm256_set1_epi16(MONT_QINV), q = _mm256_set1_epi16(P), barv = _mm256_set1_epi16(16432);
    int m = n - S_MSG;
    int16_t A[MAX_N][STRIDE] __attribute__((aligned(32)));
    int16_t B[S_MSG][STRIDE] __attribute__((aligned(32)));
    int16_t used[MAX_N], take_arr[MAX_N], col_val[MAX_N];
    memset(A, 0, sizeof(A)); memset(B, 0, sizeof(B)); memset(used, 0, sizeof(used));
    for (int i = 0; i < m; i++) {{
        memcpy(&A[i][0], &D[S_MSG + i][S_MSG], (size_t)m * 2);
        memcpy(&A[i][m], &D[S_MSG + i][0], (size_t)S_MSG * 2);
    }}
    for (int i = 0; i < S_MSG; i++) {{
        memcpy(&B[i][0], &D[i][S_MSG], (size_t)m * 2);
        memcpy(&B[i][m], &D[i][0], (size_t)S_MSG * 2);
    }}
    for (int col = 0; col < m; col++) {{
        int16_t found = 0, piv_val = 0;
        for (int i = 0; i < m; i++) {{
            int16_t v = mod1021_s16(A[i][col]);
            col_val[i] = v;
            int16_t tk = (int16_t)((~used[i]) & (~ct_is_zero_i16(v)) & (~found));
            take_arr[i] = tk;
            found   = (int16_t)(found | tk);
            used[i] = (int16_t)(used[i] | tk);
            piv_val = (int16_t)(piv_val | (v & tk));
        }}
        __m256i vinv = _mm256_set1_epi16(inv_to_mont_ct(piv_val));
        int b0 = col >> 4;
        switch (b0) {{"""]
    for b0 in range(NBLKS):
        bs = list(range(b0, NBLKS))
        lines.append(f"        case {b0}: {{")
        lines.append("            __m256i " + ", ".join(f"rc{b}=_mm256_setzero_si256(), rd{b}=_mm256_setzero_si256()" for b in bs) + ";")
        lines.append("            int i = 0;")
        lines.append("            for (; i + 1 < m; i += 2) {")
        lines.append("                __m256i vm0 = _mm256_set1_epi16(take_arr[i]), vm1 = _mm256_set1_epi16(take_arr[i+1]);")
        for b in bs:
            lines.append(f"                rc{b} = _mm256_or_si256(rc{b}, _mm256_and_si256(_mm256_load_si256((__m256i*)&A[i][{b*16}]), vm0));")
            lines.append(f"                rd{b} = _mm256_or_si256(rd{b}, _mm256_and_si256(_mm256_load_si256((__m256i*)&A[i+1][{b*16}]), vm1));")
        lines.append("            }")
        lines.append("            if (i < m) { __m256i vm0 = _mm256_set1_epi16(take_arr[i]);")
        for b in bs:
            lines.append(f"                rc{b} = _mm256_or_si256(rc{b}, _mm256_and_si256(_mm256_load_si256((__m256i*)&A[i][{b*16}]), vm0));")
        lines.append("            }")
        for b in bs:
            lines.append(f"            rc{b} = fqmul_avx2(barrett_signed_avx2(_mm256_or_si256(rc{b}, rd{b}), barv, q), vinv, qinv, q);")
        lines.append("            i = 0;")
        lines.append("            for (; i + 1 < m; i += 2) {")
        lines.append("                int16_t f0 = (int16_t)(col_val[i] & (~used[i])), f1 = (int16_t)(col_val[i+1] & (~used[i+1]));")
        lines.append("                __m256i vf0 = _mm256_set1_epi16(fqmul_s(f0, NEG_R2)), vf1 = _mm256_set1_epi16(fqmul_s(f1, NEG_R2));")
        for b in bs:
            lines.append(f"                _mm256_store_si256((__m256i*)&A[i][{b*16}],   _mm256_add_epi16(_mm256_load_si256((__m256i*)&A[i][{b*16}]),   fqmul_avx2(vf0, rc{b}, qinv, q)));")
            lines.append(f"                _mm256_store_si256((__m256i*)&A[i+1][{b*16}], _mm256_add_epi16(_mm256_load_si256((__m256i*)&A[i+1][{b*16}]), fqmul_avx2(vf1, rc{b}, qinv, q)));")
        lines.append("            }")
        lines.append("            if (i < m) {")
        lines.append("                int16_t f0 = (int16_t)(col_val[i] & (~used[i])); __m256i vf0 = _mm256_set1_epi16(fqmul_s(f0, NEG_R2));")
        for b in bs:
            lines.append(f"                _mm256_store_si256((__m256i*)&A[i][{b*16}], _mm256_add_epi16(_mm256_load_si256((__m256i*)&A[i][{b*16}]), fqmul_avx2(vf0, rc{b}, qinv, q)));")
        lines.append("            }")
        lines.append("            for (int j = 0; j < S_MSG; j += 2) {")
        lines.append("                int16_t f0 = mod1021_s16(B[j][col]), f1 = mod1021_s16(B[j+1][col]);")
        lines.append("                __m256i vf0 = _mm256_set1_epi16(fqmul_s(f0, NEG_R2)), vf1 = _mm256_set1_epi16(fqmul_s(f1, NEG_R2));")
        for b in bs:
            lines.append(f"                _mm256_store_si256((__m256i*)&B[j][{b*16}],   _mm256_add_epi16(_mm256_load_si256((__m256i*)&B[j][{b*16}]),   fqmul_avx2(vf0, rc{b}, qinv, q)));")
            lines.append(f"                _mm256_store_si256((__m256i*)&B[j+1][{b*16}], _mm256_add_epi16(_mm256_load_si256((__m256i*)&B[j+1][{b*16}]), fqmul_avx2(vf1, rc{b}, qinv, q)));")
        lines.append("            }")
        lines.append("            if ((col & 7) == 7) {")
        lines.append("                for (int r = 0; r < m; r++) {")
        for b in bs:
            lines.append(f"                    _mm256_store_si256((__m256i*)&A[r][{b*16}], barrett_signed_avx2(_mm256_load_si256((__m256i*)&A[r][{b*16}]), barv, q));")
        lines.append("                }")
        lines.append("                for (int j = 0; j < S_MSG; j++) {")
        for b in bs:
            lines.append(f"                    _mm256_store_si256((__m256i*)&B[j][{b*16}], barrett_signed_avx2(_mm256_load_si256((__m256i*)&B[j][{b*16}]), barv, q));")
        lines.append("                }")
        lines.append("            }")
        lines.append("            break; }")
    lines.append("""        }
    }
    for (int i = 0; i < S_MSG; i++) for (int j = 0; j < S_MSG; j++) M_rec[i][j] = mod1021_s16(B[i][m + j]);
}""")
    return "\n".join(lines)


SHKEM_BODY = r'''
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
static inline void sha3_512(const uint8_t *in, size_t inlen, uint8_t out[64]) { keccak_sponge(in, inlen, out, 64, 72, 0x06); }

static void shake256_x4_multi(
    const uint8_t *in0, size_t l0, uint8_t *out0, size_t o0,
    const uint8_t *in1, size_t l1, uint8_t *out1, size_t o1,
    const uint8_t *in2, size_t l2, uint8_t *out2, size_t o2,
    const uint8_t *in3, size_t l3, uint8_t *out3, size_t o3)
{
    uint8_t b0[136]={0}, b1[136]={0}, b2[136]={0}, b3[136]={0};
    memcpy(b0, in0, l0); b0[l0]=0x1F; b0[135]|=0x80;
    memcpy(b1, in1, l1); b1[l1]=0x1F; b1[135]|=0x80;
    memcpy(b2, in2, l2); b2[l2]=0x1F; b2[135]|=0x80;
    memcpy(b3, in3, l3); b3[l3]=0x1F; b3[135]|=0x80;
    __m256i st[25];
    for (int i = 0; i < 17; i++) {
        uint64_t w0,w1,w2,w3; memcpy(&w0,b0+8*i,8); memcpy(&w1,b1+8*i,8); memcpy(&w2,b2+8*i,8); memcpy(&w3,b3+8*i,8);
        st[i] = _mm256_set_epi64x((long long)w3, (long long)w2, (long long)w1, (long long)w0);
    }
    for (int i = 17; i < 25; i++) st[i] = _mm256_setzero_si256();
    size_t max_o = o0; if (o1 > max_o) max_o = o1; if (o2 > max_o) max_o = o2; if (o3 > max_o) max_o = o3;
    size_t pos = 0;
    while (pos < max_o) {
        keccakf_x4_avx2(st);
        uint64_t lanes[4];
        for (int i = 0; i < 17; i++) {
            _mm256_storeu_si256((__m256i*)lanes, st[i]);
            size_t off = pos + (size_t)i * 8;
            if (off < o0) memcpy(out0 + off, &lanes[0], (o0 - off < 8) ? (o0 - off) : 8);
            if (off < o1) memcpy(out1 + off, &lanes[1], (o1 - off < 8) ? (o1 - off) : 8);
            if (off < o2) memcpy(out2 + off, &lanes[2], (o2 - off < 8) ? (o2 - off) : 8);
            if (off < o3) memcpy(out3 + off, &lanes[3], (o3 - off < 8) ? (o3 - off) : 8);
        }
        pos += 136;
    }
}

#define P 1021
#define S_MSG 8
#define MAX_N 96
#define STRIDE 96

static int16_t MONT_QINV, NEG_R2;
static void init_mont(void) {
    uint32_t inv = 1;
    for (int i = 0; i < 15; i++) inv = (inv * (2 - P * inv)) & 0xFFFF;
    MONT_QINV = (int16_t)(inv & 0xFFFF);
    uint32_t r2 = (uint32_t)((1ULL << 32) % P);
    NEG_R2 = (int16_t)((P - r2) % P);
}
static inline int16_t mod1021_u32(uint32_t x) {
    uint32_t q = (uint32_t)(((uint64_t)x * 4206628ULL) >> 32);
    int32_t r = (int32_t)(x - q * P); r -= P; r += (r >> 31) & P; return (int16_t)r;
}
static inline int16_t mod1020p1_u32(uint32_t x) {
    uint32_t q = (uint32_t)(((uint64_t)x * 4210752ULL) >> 32);
    int32_t r = (int32_t)(x - q * 1020U); r -= 1020; r += (r >> 31) & 1020; return (int16_t)(r + 1);
}
static inline int16_t mod1021_s16(int16_t a) {
    int32_t t = ((int32_t)a * 16432) >> 24;
    int32_t r = (int32_t)a - t * P;
    r += (r >> 31) & P; r -= P; r += (r >> 31) & P; return (int16_t)r;
}
static inline int16_t to_mont_ct(int16_t a) { return mod1021_u32((uint32_t)(uint16_t)a << 16); }
static inline int16_t fqmul_s(int16_t a, int16_t b) {
    int32_t prod = (int32_t)a * (int32_t)b;
    int16_t t = (int16_t)((int16_t)prod * MONT_QINV);
    int32_t r = (prod - (int32_t)t * P) >> 16; r += (r >> 31) & P; return (int16_t)r;
}
static inline int16_t inv_to_mont_ct(int16_t a) {
    int16_t am = to_mont_ct(a);
    int16_t a2 = fqmul_s(am, am), a3 = fqmul_s(a2, am);
    int16_t a6 = fqmul_s(a3, a3), a7 = fqmul_s(a6, am);
    int16_t a14 = fqmul_s(a7, a7), a15 = fqmul_s(a14, am);
    int16_t a30 = fqmul_s(a15, a15), a31 = fqmul_s(a30, am);
    int16_t a62 = fqmul_s(a31, a31), a63 = fqmul_s(a62, am);
    int16_t a126 = fqmul_s(a63, a63), a127 = fqmul_s(a126, am);
    int16_t a254 = fqmul_s(a127, a127), a508 = fqmul_s(a254, a254);
    int16_t a1016 = fqmul_s(a508, a508);
    return fqmul_s(a1016, a3);
}
static inline int16_t ct_is_zero_i16(int16_t x) {
    uint32_t u = (uint32_t)(uint16_t)x; uint32_t nz = (u | (0U - u)) >> 31; return (int16_t)(nz - 1U);
}
static inline __m256i fqmul_avx2(__m256i a, __m256i b, __m256i qinv, __m256i q) {
    __m256i lo = _mm256_mullo_epi16(a, b), hi = _mm256_mulhi_epi16(a, b);
    return _mm256_sub_epi16(hi, _mm256_mulhi_epi16(_mm256_mullo_epi16(lo, qinv), q));
}
static inline __m256i barrett_signed_avx2(__m256i a, __m256i barv, __m256i q) {
    __m256i t = _mm256_srai_epi16(_mm256_mulhi_epi16(a, barv), 8);
    return _mm256_sub_epi16(a, _mm256_mullo_epi16(t, q));
}
static inline __m256i csub_pos_avx2(__m256i a, __m256i q) {
    a = _mm256_add_epi16(a, _mm256_and_si256(_mm256_srai_epi16(a, 15), q));
    __m256i sub = _mm256_sub_epi16(a, q);
    return _mm256_add_epi16(sub, _mm256_and_si256(_mm256_srai_epi16(sub, 15), q));
}
static inline __m256i barrett_pos_avx2(__m256i a, __m256i q) {
    const __m256i v = _mm256_set1_epi16(16432);
    return csub_pos_avx2(barrett_signed_avx2(a, v, q), q);
}
'''

SHKEM_TAIL = r'''
typedef struct { const char *name; int n, r, w, wC, t_err, nblks, sym_entries, mat_bytes, pk_bytes, ct_bytes; } sh_cfg_t;
static void init_sh_cfg(sh_cfg_t *c, const char *name, int n, int r, int w, int wC) {
    c->name=name; c->n=n; c->r=r; c->w=w; c->wC=wC; c->t_err=2*r*w+wC; c->nblks=(n+15)/16;
    c->sym_entries=n*(n+1)/2; c->mat_bytes=(c->sym_entries*10+7)/8; c->pk_bytes=32+c->mat_bytes; c->ct_bytes=2*c->mat_bytes;
}

static void pack_sym10(const sh_cfg_t *c, const int16_t M[MAX_N][STRIDE], uint8_t *out) {
    uint16_t flat[4096]; int idx = 0;
    for (int i = 0; i < c->n; i++)
        for (int j = i; j < c->n; j++) flat[idx++] = (uint16_t)M[i][j] & 0x3FFU;
    while (idx & 3) flat[idx++] = 0;
    uint8_t tmp[5120]; int o = 0;
    for (int k = 0; k < idx; k += 4) {
        uint64_t v = (uint64_t)flat[k] | ((uint64_t)flat[k+1] << 10) | ((uint64_t)flat[k+2] << 20) | ((uint64_t)flat[k+3] << 30);
        memcpy(tmp + o, &v, 5); o += 5;
    }
    memcpy(out, tmp, (size_t)c->mat_bytes);
}

static void unpack_sym10_upper_fast(const sh_cfg_t *c, const uint8_t *in, int16_t M[MAX_N][STRIDE]) {
    uint16_t flat[4096] __attribute__((aligned(32)));
    int full_quads = c->mat_bytes / 5, k = 0;
    const uint8_t *p = in;
    for (int q = 0; q < full_quads; q++) {
        uint32_t lo; memcpy(&lo, p, 4); uint32_t hi = p[4]; p += 5;
        flat[k]   = (uint16_t)(lo & 0x3FFU);
        flat[k+1] = (uint16_t)((lo >> 10) & 0x3FFU);
        flat[k+2] = (uint16_t)((lo >> 20) & 0x3FFU);
        flat[k+3] = (uint16_t)(((lo >> 30) | (hi << 2)) & 0x3FFU);
        k += 4;
    }
    int rem = c->mat_bytes - full_quads * 5;
    if (rem > 0) {
        uint64_t v = 0; memcpy(&v, p, (size_t)rem);
        flat[k]   = (uint16_t)(v & 0x3FFU);
        flat[k+1] = (uint16_t)((v >> 10) & 0x3FFU);
        flat[k+2] = (uint16_t)((v >> 20) & 0x3FFU);
        flat[k+3] = (uint16_t)((v >> 30) & 0x3FFU);
    }
    const __m256i q = _mm256_set1_epi16(P);
    for (int i = 0; i < c->sym_entries; i += 16) {
        __m256i v = _mm256_load_si256((const __m256i*)(flat + i));
        __m256i sub = _mm256_sub_epi16(v, q);
        v = _mm256_add_epi16(sub, _mm256_and_si256(_mm256_srai_epi16(sub, 15), q));
        _mm256_store_si256((__m256i*)(flat + i), v);
    }
    int idx = 0;
    for (int i = 0; i < c->n; i++) {
        int cnt = c->n - i;
        memcpy(&M[i][i], flat + idx, (size_t)cnt * 2);
        idx += cnt;
    }
}

static void mirror_sym_tiled(const sh_cfg_t *c, int16_t M[MAX_N][STRIDE]) {
    int n = c->n;
    for (int ii = 0; ii < n; ii += 8) {
        int imax = (ii + 8 < n) ? (ii + 8) : n;
        for (int jj = ii; jj < n; jj += 8) {
            int jmax = (jj + 8 < n) ? (jj + 8) : n;
            for (int i = ii; i < imax; i++) {
                int j0 = (jj > i + 1) ? jj : (i + 1);
                for (int j = j0; j < jmax; j++) M[j][i] = M[i][j];
            }
        }
    }
}

static void expand_G_mont_x4(const sh_cfg_t *c, const uint8_t rho[32], int16_t Gm[MAX_N][STRIDE]) {
    uint8_t in0[39]={'S','H','K','-','G','0','|'}, in1[39]={'S','H','K','-','G','1','|'},
            in2[39]={'S','H','K','-','G','2','|'}, in3[39]={'S','H','K','-','G','3','|'};
    memcpy(in0+7,rho,32); memcpy(in1+7,rho,32); memcpy(in2+7,rho,32); memcpy(in3+7,rho,32);
    size_t per_lane = (size_t)(((c->sym_entries + 3) / 4) * 3);
    uint8_t r0[3200], r1[3200], r2[3200], r3[3200];
    shake256_x4_multi(in0,39,r0,per_lane, in1,39,r1,per_lane, in2,39,r2,per_lane, in3,39,r3,per_lane);
    const uint8_t *lanes[4] = {r0, r1, r2, r3}; size_t pos[4] = {0,0,0,0};
    int cnt = 0;
    for (int i = 0; i < c->n; i++) {
        int16_t *row = Gm[i];
        for (int j = i; j < c->n; j++) {
            int L = cnt & 3; cnt++; const uint8_t *p = lanes[L] + pos[L]; pos[L] += 3;
            uint32_t w = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
            row[j] = to_mont_ct(mod1020p1_u32(w));
        }
    }
}

static void build_sym_rank_k_upper(const sh_cfg_t *c, const uint8_t *raw, int k, int16_t M[MAX_N][STRIDE]) {
    const __m256i qinv = _mm256_set1_epi16(MONT_QINV), q = _mm256_set1_epi16(P);
    int16_t A[8][STRIDE] __attribute__((aligned(32))), dA[8][STRIDE] __attribute__((aligned(32)));
    memset(A, 0, sizeof(A)); size_t pos = 0;
    for (int t = 0; t < k; t++) {
        uint32_t w0 = (uint32_t)raw[pos] | ((uint32_t)raw[pos+1] << 8) | ((uint32_t)raw[pos+2] << 16); pos += 3;
        int16_t dtm = to_mont_ct(mod1020p1_u32(w0));
        for (int j = 0; j < c->n; j++) {
            uint32_t wj = (uint32_t)raw[pos] | ((uint32_t)raw[pos+1] << 8) | ((uint32_t)raw[pos+2] << 16); pos += 3;
            int16_t v = mod1021_u32(wj); A[t][j] = v; dA[t][j] = to_mont_ct(fqmul_s(v, dtm));
        }
    }
    for (int i = 0; i < c->n; i++) {
        int b0 = i >> 4;
        for (int b = b0; b < c->nblks; b++) {
            __m256i acc = _mm256_setzero_si256();
            for (int t = 0; t < k; t++)
                acc = _mm256_add_epi16(acc, fqmul_avx2(_mm256_set1_epi16(dA[t][i]), _mm256_load_si256((__m256i*)&A[t][b*16]), qinv, q));
            _mm256_store_si256((__m256i*)&M[i][b*16], barrett_pos_avx2(acc, q));
        }
    }
}

static void hadamard_add_upper(const sh_cfg_t *c, int16_t Out[MAX_N][STRIDE], const int16_t A[MAX_N][STRIDE], const int16_t Bm[MAX_N][STRIDE], const int16_t E[MAX_N][STRIDE]) {
    const __m256i qinv = _mm256_set1_epi16(MONT_QINV), q = _mm256_set1_epi16(P);
    for (int i = 0; i < c->n; i++) {
        int b0 = i >> 4;
        for (int b = b0; b < c->nblks; b++) {
            __m256i pr = csub_pos_avx2(fqmul_avx2(_mm256_load_si256((__m256i*)&A[i][b*16]), _mm256_load_si256((__m256i*)&Bm[i][b*16]), qinv, q), q);
            _mm256_store_si256((__m256i*)&Out[i][b*16], csub_pos_avx2(_mm256_add_epi16(pr, _mm256_load_si256((__m256i*)&E[i][b*16])), q));
        }
    }
}

static void msg40_to_block(const uint8_t env40[40], int16_t M[S_MSG][S_MSG]) {
    int bp = 0;
    for (int i = 0; i < S_MSG; i++) for (int j = i; j < S_MSG; j++) {
        uint16_t v = 0;
        for (int b = 0; b < 9; b++) { if (bp < 320) v |= (uint16_t)(((env40[bp >> 3] >> (bp & 7)) & 1U) << b); bp++; }
        M[i][j] = (int16_t)v; M[j][i] = (int16_t)v;
    }
}
static void block_to_msg40(const int16_t M[S_MSG][S_MSG], uint8_t env40[40]) {
    memset(env40, 0, 40); int bp = 0;
    for (int i = 0; i < S_MSG; i++) for (int j = i; j < S_MSG; j++) {
        uint16_t v = (uint16_t)M[i][j];
        for (int b = 0; b < 9; b++) { if (bp < 320) env40[bp >> 3] |= (uint8_t)(((v >> b) & 1U) << (bp & 7)); bp++; }
    }
}

typedef struct {
    uint8_t z_rej[32], h_pk[32];
    int16_t Gm[MAX_N][STRIDE] __attribute__((aligned(32)));
    int16_t Sm[MAX_N][STRIDE] __attribute__((aligned(32)));
    int16_t Ym_neg[MAX_N][STRIDE] __attribute__((aligned(32)));
} sh_sk_t;

static void shkem_keygen(const sh_cfg_t *c, const uint8_t seed96[96], uint8_t *pk, sh_sk_t *sk) {
    const uint8_t *rho = seed96, *sk_seed = seed96 + 32, *z_rej = seed96 + 64;
    int16_t Y[MAX_N][STRIDE] __attribute__((aligned(32))), EB[MAX_N][STRIDE] __attribute__((aligned(32))), S[MAX_N][STRIDE] __attribute__((aligned(32)));
    memset(Y, 0, sizeof(Y)); memset(EB, 0, sizeof(EB)); memset(S, 0, sizeof(S)); memset(sk->Gm, 0, sizeof(sk->Gm));
    expand_G_mont_x4(c, rho, sk->Gm);
    uint8_t iy[38]={'S','H','K','-','Y','|'}, ieb[39]={'S','H','K','-','E','B','|'};
    memcpy(iy+6,sk_seed,32); memcpy(ieb+7,sk_seed,32);
    size_t ly=(size_t)(c->r*(c->n+1)*3), leb=(size_t)(c->w*(c->n+1)*3);
    uint8_t ry[1800], reb[1800], dum[8];
    shake256_x4_multi(iy,38,ry,ly, ieb,39,reb,leb, iy,38,dum,8, iy,38,dum,8);
    build_sym_rank_k_upper(c, ry, c->r, Y); build_sym_rank_k_upper(c, reb, c->w, EB);
    hadamard_add_upper(c, S, Y, sk->Gm, EB);
    memcpy(pk, rho, 32); pack_sym10(c, S, pk + 32); memcpy(sk->z_rej, z_rej, 32);
    uint8_t hpi[5200]; memcpy(hpi, "SHK-PK|", 7); memcpy(hpi + 7, pk, (size_t)c->pk_bytes);
    sha3_256(hpi, (size_t)(7 + c->pk_bytes), sk->h_pk);
    memset(sk->Sm, 0, sizeof(sk->Sm)); memset(sk->Ym_neg, 0, sizeof(sk->Ym_neg));
    for (int i = 0; i < c->n; i++) for (int j = i; j < c->n; j++) {
        sk->Sm[i][j] = to_mont_ct(S[i][j]);
        sk->Ym_neg[i][j] = fqmul_s(Y[i][j], NEG_R2);
    }
}

static void pke_enc_pre(const sh_cfg_t *c, const int16_t Gm[MAX_N][STRIDE], const int16_t Sm[MAX_N][STRIDE],
                        const int16_t M_blk[S_MSG][S_MSG], const uint8_t coins[32], uint8_t *ct) {
    int16_t U[MAX_N][STRIDE] __attribute__((aligned(32))), EA[MAX_N][STRIDE] __attribute__((aligned(32))), EC[MAX_N][STRIDE] __attribute__((aligned(32)));
    int16_t C1[MAX_N][STRIDE] __attribute__((aligned(32))), C2[MAX_N][STRIDE] __attribute__((aligned(32)));
    uint8_t iu[38]={'S','H','K','-','U','|'}, iea[39]={'S','H','K','-','E','A','|'}, iec[39]={'S','H','K','-','E','C','|'};
    memcpy(iu+6,coins,32); memcpy(iea+7,coins,32); memcpy(iec+7,coins,32);
    size_t lu=(size_t)(c->r*(c->n+1)*3), la=(size_t)(c->w*(c->n+1)*3), lc=(size_t)(c->wC*(c->n+1)*3);
    uint8_t ru[1800], ra[1800], rc[1800], dum[8];
    shake256_x4_multi(iu,38,ru,lu, iea,39,ra,la, iec,39,rc,lc, iu,38,dum,8);
    build_sym_rank_k_upper(c, ru, c->r, U); build_sym_rank_k_upper(c, ra, c->w, EA); build_sym_rank_k_upper(c, rc, c->wC, EC);
    hadamard_add_upper(c, C1, U, Gm, EA); hadamard_add_upper(c, C2, U, Sm, EC);
    for (int i = 0; i < S_MSG; i++) for (int j = i; j < S_MSG; j++) {
        int16_t v = (int16_t)(C2[i][j] + M_blk[i][j]), sub = (int16_t)(v - P);
        C2[i][j] = (int16_t)(sub + ((sub >> 15) & P));
    }
    pack_sym10(c, C1, ct); pack_sym10(c, C2, ct + c->mat_bytes);
}

static void shkem_encaps(const sh_cfg_t *c, const uint8_t m32[32], const uint8_t *pk, uint8_t *ct, uint8_t ss[32]) {
    uint8_t pad_in[40]={'S','H','K','-','P','A','D','|'}, tag[32], env40[40];
    memcpy(pad_in+8, m32, 32); sha3_256(pad_in, 40, tag); memcpy(env40, m32, 32); memcpy(env40+32, tag, 8);
    int16_t M_blk[S_MSG][S_MSG]; msg40_to_block(env40, M_blk);
    uint8_t hpi[5200], hpk[32], fi[71]={'S','H','K','-','F','O','|'}, kr[64];
    memcpy(hpi,"SHK-PK|",7); memcpy(hpi+7,pk,(size_t)c->pk_bytes); sha3_256(hpi,(size_t)(7+c->pk_bytes),hpk);
    memcpy(fi+7,m32,32); memcpy(fi+39,hpk,32); sha3_512(fi,71,kr);
    int16_t Gm[MAX_N][STRIDE] __attribute__((aligned(32))), S[MAX_N][STRIDE] __attribute__((aligned(32))), Sm[MAX_N][STRIDE] __attribute__((aligned(32)));
    memset(Gm, 0, sizeof(Gm)); memset(S, 0, sizeof(S)); memset(Sm, 0, sizeof(Sm));
    expand_G_mont_x4(c, pk, Gm); unpack_sym10_upper_fast(c, pk + 32, S);
    for (int i = 0; i < c->n; i++) for (int j = i; j < c->n; j++) Sm[i][j] = to_mont_ct(S[i][j]);
    pke_enc_pre(c, Gm, Sm, M_blk, kr + 32, ct);
    uint8_t chi[10200], ch[32], si[71]={'S','H','K','-','S','S','|'};
    memcpy(chi,"SHK-CT|",7); memcpy(chi+7,ct,(size_t)c->ct_bytes); sha3_256(chi,(size_t)(7+c->ct_bytes),ch);
    memcpy(si+7,kr,32); memcpy(si+39,ch,32); sha3_256(si,71,ss);
}

static void shkem_decaps(const sh_cfg_t *c, const sh_sk_t *sk, const uint8_t *ct, uint8_t ss[32]) {
    int16_t C1[MAX_N][STRIDE] __attribute__((aligned(32))), C2[MAX_N][STRIDE] __attribute__((aligned(32))), D[MAX_N][STRIDE] __attribute__((aligned(32)));
    memset(C1, 0, sizeof(C1)); memset(C2, 0, sizeof(C2)); memset(D, 0, sizeof(D));
    unpack_sym10_upper_fast(c, ct, C1); unpack_sym10_upper_fast(c, ct + c->mat_bytes, C2);
    hadamard_add_upper(c, D, C1, sk->Ym_neg, C2);
    mirror_sym_tiled(c, D);
    int16_t M_rec[S_MSG][S_MSG];
    if (c->nblks == 5) schur_decode_ct_5(c->n, D, M_rec);
    else               schur_decode_ct_6(c->n, D, M_rec);
    uint8_t env40[40], pad_in[40]={'S','H','K','-','P','A','D','|'}, exp_tag[32];
    block_to_msg40(M_rec, env40); memcpy(pad_in+8, env40, 32); sha3_256(pad_in, 40, exp_tag);
    uint8_t fi[71]={'S','H','K','-','F','O','|'}, kr[64], ct_chk[10000];
    memcpy(fi+7, env40, 32); memcpy(fi+39, sk->h_pk, 32); sha3_512(fi, 71, kr);
    int16_t M_chk[S_MSG][S_MSG]; msg40_to_block(env40, M_chk);
    pke_enc_pre(c, sk->Gm, sk->Sm, M_chk, kr + 32, ct_chk);
    uint8_t diff = 0; for (int i = 0; i < 8; i++) diff |= (uint8_t)(env40[32+i] ^ exp_tag[i]);
    for (int i = 0; i < c->ct_bytes; i++) diff |= (uint8_t)(ct[i] ^ ct_chk[i]);
    uint8_t ok_mask = (uint8_t)(ct_is_zero_i16((int16_t)diff) & 0xFF);
    uint8_t chi[10200], ch[32], si[71]={'S','H','K','-','S','S','|'};
    memcpy(chi,"SHK-CT|",7); memcpy(chi+7,ct,(size_t)c->ct_bytes); sha3_256(chi,(size_t)(7+c->ct_bytes),ch);
    for (int i = 0; i < 32; i++) si[7+i] = (uint8_t)((sk->z_rej[i] & ~ok_mask) | (kr[i] & ok_mask));
    memcpy(si+39, ch, 32); sha3_256(si, 71, ss);
}

static int cmp_u64(const void *a, const void *b) { uint64_t x=*(const uint64_t*)a, y=*(const uint64_t*)b; return (x>y)-(x<y); }

static void print_kat(const sh_cfg_t *c) {
    uint8_t s96[96], m32[32], ss1[32], ss2[32];
    for (int i=0;i<96;i++) s96[i]=(uint8_t)((i*19+1)&0xFF);
    for (int i=0;i<32;i++) m32[i]=(uint8_t)((i*11+5)&0xFF);
    uint8_t *pk = malloc((size_t)c->pk_bytes), *ct = malloc((size_t)c->ct_bytes);
    sh_sk_t *sk = aligned_alloc(32, sizeof(sh_sk_t));
    shkem_keygen(c, s96, pk, sk);
    shkem_encaps(c, m32, pk, ct, ss1);
    shkem_decaps(c, sk, ct, ss2);
    if (memcmp(ss1, ss2, 32) != 0) { fprintf(stderr, "KAT fail %s\n", c->name); exit(1); }
    uint8_t hpk[32], hct[32]; sha3_256(pk, (size_t)c->pk_bytes, hpk); sha3_256(ct, (size_t)c->ct_bytes, hct);
    printf("KAT %s ", c->name);
    for (int i=0;i<32;i++) printf("%02x", hpk[i]);
    printf(" ");
    for (int i=0;i<32;i++) printf("%02x", hct[i]);
    printf(" ");
    for (int i=0;i<32;i++) printf("%02x", ss1[i]);
    printf("\n");
    free(pk); free(ct); free(sk);
}

static void run_suite(const sh_cfg_t *c, int trials) {
    uint8_t *pk = malloc((size_t)c->pk_bytes), *ct = malloc((size_t)c->ct_bytes);
    sh_sk_t *sk = aligned_alloc(32, sizeof(sh_sk_t));
    uint8_t ss1[32], ss2[32], ss_bad[32];
    uint64_t *kg_c = malloc((size_t)trials*8), *en_c = malloc((size_t)trials*8), *de_c = malloc((size_t)trials*8);
    double kg_us=0, en_us=0, de_us=0;
    for (int t = 0; t < trials; t++) {
        uint8_t s96[96], m32[32];
        for (int i=0;i<96;i++) s96[i]=(uint8_t)((t*73+i*19+1)&0xFF);
        for (int i=0;i<32;i++) m32[i]=(uint8_t)((t*37+i*11+5)&0xFF);
        struct timespec ts0, ts1;
        clock_gettime(CLOCK_MONOTONIC,&ts0); uint64_t c0=__rdtsc(); shkem_keygen(c,s96,pk,sk); uint64_t c1=__rdtsc(); clock_gettime(CLOCK_MONOTONIC,&ts1);
        kg_c[t]=c1-c0; kg_us+=(ts1.tv_sec-ts0.tv_sec)*1e6+(ts1.tv_nsec-ts0.tv_nsec)/1e3;
        clock_gettime(CLOCK_MONOTONIC,&ts0); c0=__rdtsc(); shkem_encaps(c,m32,pk,ct,ss1); c1=__rdtsc(); clock_gettime(CLOCK_MONOTONIC,&ts1);
        en_c[t]=c1-c0; en_us+=(ts1.tv_sec-ts0.tv_sec)*1e6+(ts1.tv_nsec-ts0.tv_nsec)/1e3;
        clock_gettime(CLOCK_MONOTONIC,&ts0); c0=__rdtsc(); shkem_decaps(c,sk,ct,ss2); c1=__rdtsc(); clock_gettime(CLOCK_MONOTONIC,&ts1);
        de_c[t]=c1-c0; de_us+=(ts1.tv_sec-ts0.tv_sec)*1e6+(ts1.tv_nsec-ts0.tv_nsec)/1e3;
        if (memcmp(ss1, ss2, 32) != 0) { printf("FAIL %s trial %d\n", c->name, t); exit(1); }
        ct[17] ^= 0x40; shkem_decaps(c, sk, ct, ss_bad);
        if (memcmp(ss1, ss_bad, 32) == 0) { printf("FAIL tamper %s\n", c->name); exit(1); }
    }
    qsort(kg_c,(size_t)trials,8,cmp_u64); qsort(en_c,(size_t)trials,8,cmp_u64); qsort(de_c,(size_t)trials,8,cmp_u64);
    printf("%-10s (%d/%d FO+Tamper OK): PK=%4dB CT=%4dB Tot=%5dB | Med kcyc: KG=%5.1f Enc=%5.1f Dec=%5.1f | Mean us: KG=%4.1f Enc=%5.1f Dec=%5.1f\n",
           c->name, trials, trials, c->pk_bytes, c->ct_bytes, c->pk_bytes+c->ct_bytes,
           kg_c[trials/2]/1000.0, en_c[trials/2]/1000.0, de_c[trials/2]/1000.0,
           kg_us/trials, en_us/trials, de_us/trials);
    free(pk); free(ct); free(sk); free(kg_c); free(en_c); free(de_c);
}

int main(int argc, char **argv) {
    init_mont();
    sh_cfg_t p55, p56;
    init_sh_cfg(&p55, "SH-KEM-55", 76, 5, 5, 5);
    init_sh_cfg(&p56, "SH-KEM-56", 87, 5, 6, 6);
    if (argc > 1 && strcmp(argv[1], "--kat") == 0) {
        print_kat(&p55); print_kat(&p56); return 0;
    }
    int trials = (argc > 1 && strcmp(argv[1], "--asan") == 0) ? 10 : 500;
    run_suite(&p55, trials);
    run_suite(&p56, trials);
    return 0;
}
'''


def build_shkem_v6_c() -> str:
    return (
        "#include <stdio.h>\n#include <stdint.h>\n#include <stdlib.h>\n#include <string.h>\n"
        "#include <math.h>\n#include <time.h>\n#include <immintrin.h>\n#include <x86intrin.h>\n\n"
        + gen_keccak_x1_x4() + "\n" + SHKEM_BODY + "\n"
        + gen_lazy_schur("schur_decode_ct_5", 5) + "\n"
        + gen_lazy_schur("schur_decode_ct_6", 6) + "\n"
        + SHKEM_TAIL
    )


if __name__ == "__main__":
    with open("shkem_v6.c", "w", encoding="utf-8") as f:
        f.write(build_shkem_v6_c())
    print("[OK] Wrote shkem_v6.c (compile: gcc -O3 -Wall -Wextra -mavx2 shkem_v6.c -lm -o shkem_v6)")