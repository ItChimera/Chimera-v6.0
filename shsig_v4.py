#!/usr/bin/env python3
"""Chimera-Schur Signature (SH-SIG-19f & SH-SIG-19s) — Pure Python 3 Reference (KAT-compatible with shsig_v4.c)."""

import hashlib
import hmac
import os

MASK128 = (1 << 128) - 1
OMEGA = [
    0x00000000000000000000000000000001,
    0x3D5BD35C94646A247573DA4A5F7710ED,
    0xA72EC17764D7CED55E2F716F4EDE412F,
    0x553E92E8BC0AE9A795ED1F57F3632D4D,
    0xC7BD33D0A58CF5B4740D6C968B842ACB,
    0x486FB01F93AA169AFD8EE716E990CF14,
    0xBEE4E4DC44629CF627B537F28935C282,
    0x549810E11A88DEA5252B49277B1B82B4,
]
PHI = [0] * 256
for _a in range(256):
    _v = 0
    for _b in range(8):
        if (_a >> _b) & 1:
            _v ^= OMEGA[_b]
    PHI[_a] = _v

N_MAT, SYM_E, L_HALF, L_WIT, L_EXT = 19, 190, 85, 170, 186
PK_BYTES = 32 + SYM_E
W_IDX = [[-1] * N_MAT for _ in range(5)]
_p = 0
for _k in range(5):
    for _i in range(N_MAT):
        if _i >= _k:
            W_IDX[_k][_i] = _p; _p += 1

SHSIG_PROFILES = {"SH-SIG-19f": [8] * 16, "SH-SIG-19s": [12] * 7 + [11] * 4}


def mul128(a: int, b: int) -> int:
    r = 0
    while b:
        if b & 1:
            r ^= a
        a <<= 1; b >>= 1
    hi = r >> 128
    while hi:
        r = (r & MASK128) ^ (hi << 7) ^ (hi << 2) ^ (hi << 1) ^ hi
        hi = r >> 128
    return r


def g8_mul(a: int, b: int) -> int:
    r = 0
    for _ in range(8):
        if b & 1:
            r ^= a
        a = ((a << 1) ^ 0x11B) if (a & 0x80) else (a << 1)
        b >>= 1
    return r


def _H32(d: bytes, x: bytes) -> bytes: return hashlib.sha3_256(d + x).digest()
def _XOF(d: bytes, x: bytes, n: int) -> bytes: return hashlib.shake_256(d + x).digest(n)


def _expand_G(rho: bytes) -> list:
    raw, G, p = _XOF(b"SHS-G|", rho, 256), [[0] * N_MAT for _ in range(N_MAT)], 0
    for i in range(N_MAT):
        for j in range(i, N_MAT):
            while raw[p] == 0:
                p += 1
            G[i][j] = G[j][i] = raw[p]; p += 1
    return G


class SHSIG:
    def __init__(self, profile: str = "SH-SIG-19f"):
        self.name = profile
        self.depths = list(SHSIG_PROFILES[profile])
        self.tau = len(self.depths)
        self.sig_bytes = 16 + 32 + L_WIT + 16 + 16 + (self.tau - 1) * L_EXT + 128 * 16 + self.tau * 32

    def keygen_det(self, seed64: bytes) -> tuple:
        G, w = _expand_G(seed64[:32]), bytearray(_XOF(b"SHS-SK|", seed64[32:], L_WIT))
        for k in range(5):
            ia = W_IDX[k][k]
            if w[ia] == 0: w[ia] = 1
            if w[L_HALF + ia] == 0: w[L_HALF + ia] = 1
        wb = bytes(w)
        S = [[0] * N_MAT for _ in range(N_MAT)]
        for i in range(N_MAT):
            for j in range(i, N_MAT):
                yij = eij = 0
                for k in range(5):
                    if i < k or j < k: continue
                    ia, ja = W_IDX[k][i], W_IDX[k][j]
                    yij ^= g8_mul(wb[ia], wb[ja]); eij ^= g8_mul(wb[L_HALF + ia], wb[L_HALF + ja])
                S[i][j] = S[j][i] = g8_mul(yij, G[i][j]) ^ eij
        pk = seed64[:32] + bytes(S[i][j] for i in range(N_MAT) for j in range(i, N_MAT))
        return pk, (pk, wb, G, S)

    def keygen(self) -> tuple: return self.keygen_det(os.urandom(64))

    def sign_det(self, sk: tuple, msg: bytes, rand32: bytes) -> bytes:
        pk, w, G, S = sk
        r_all = _XOF(b"SHS-RND|", rand32, 16 + self.tau * 16)
        salt = r_all[:16]
        all_coms = bytearray(b"SHS-COM|" + salt)
        trees, u_vecs, v_planes = [], [], []
        for e, D in enumerate(self.depths):
            N = 1 << D
            nodes = [None] * (2 * N); nodes[1] = r_all[16 + e * 16:32 + e * 16]
            for idx in range(1, N):
                out = _XOF(b"SHS-TR|", salt + bytes([e, idx >> 8, idx & 0xFF]) + nodes[idx], 32)
                nodes[2 * idx], nodes[2 * idx + 1] = out[:16], out[16:]
            trees.append(nodes)
            ue, vp = bytearray(L_EXT), [bytearray(L_EXT) for _ in range(D)]
            for j in range(N):
                raw = _XOF(b"SHS-LF|", salt + bytes([e, j >> 8, j & 0xFF]) + nodes[N + j], 32 + L_EXT)
                all_coms.extend(raw[:32]); rj = raw[32:]
                for idx in range(L_EXT): ue[idx] ^= rj[idx]
                for b in range(D):
                    if (j >> b) & 1:
                        vpb = vp[b]
                        for idx in range(L_EXT): vpb[idx] ^= rj[idx]
            u_vecs.append(bytes(ue)); v_planes.extend(vp)
        h_com = hashlib.sha3_256(bytes(all_coms)).digest()
        u0 = u_vecs[0]
        d_mask = bytes(w[i] ^ u0[i] for i in range(L_WIT))
        corrs = b"".join(bytes(u0[i] ^ u_vecs[e][i] for i in range(L_EXT)) for e in range(1, self.tau))
        h1 = _H32(b"SHS-CH1|", pk + msg + salt + h_com + d_mask + corrs)
        graw = _XOF(b"SHS-GAM|", h1, (SYM_E + L_EXT * 8) * 16)
        Gamma = [int.from_bytes(graw[i * 16:(i + 1) * 16], "little") for i in range(SYM_E)]
        H_chk = [int.from_bytes(graw[(SYM_E + i) * 16:(SYM_E + i + 1) * 16], "little") for i in range(L_EXT * 8)]
        V_bit = [0] * (L_EXT * 8)
        for bi in range(L_EXT):
            for s in range(8):
                val = 0
                for p in range(128):
                    if (v_planes[p][bi] >> s) & 1: val |= 1 << p
                V_bit[bi * 8 + s] = val
        V_byte = [0] * L_WIT
        for i in range(L_WIT):
            acc = 0
            for s in range(8): acc ^= mul128(OMEGA[s], V_bit[i * 8 + s])
            V_byte[i] = acc
        v_star = 0
        for b in range(128): v_star ^= mul128(1 << b, V_bit[L_WIT * 8 + b])
        u_tilde = v_tilde = 0
        for i in range(L_EXT * 8):
            if (u0[i >> 3] >> (i & 7)) & 1: u_tilde ^= H_chk[i]
            v_tilde ^= mul128(H_chk[i], V_bit[i])
        A0 = A1 = eidx = 0
        for i in range(N_MAT):
            for j in range(i, N_MAT):
                gam = Gamma[eidx]; eidx += 1; g_gam = mul128(PHI[G[i][j]], gam)
                c0y = c1y = c0e = c1e = 0
                for k in range(5):
                    if i < k or j < k: continue
                    ia, ja = W_IDX[k][i], W_IDX[k][j]; iu, ju = L_HALF + ia, L_HALF + ja
                    c0y ^= mul128(V_byte[ia], V_byte[ja]); c0e ^= mul128(V_byte[iu], V_byte[ju])
                    if i != j:
                        c1y ^= mul128(PHI[w[ja]], V_byte[ia]) ^ mul128(PHI[w[ia]], V_byte[ja])
                        c1e ^= mul128(PHI[w[ju]], V_byte[iu]) ^ mul128(PHI[w[iu]], V_byte[ju])
                A0 ^= mul128(g_gam, c0y) ^ mul128(gam, c0e)
                if i != j: A1 ^= mul128(g_gam, c1y) ^ mul128(gam, c1e)
        A0 ^= v_star; A1 ^= int.from_bytes(u0[L_WIT:], "little")
        h2 = _H32(b"SHS-CH2|", h1 + u_tilde.to_bytes(16, "little") + v_tilde.to_bytes(16, "little") + A0.to_bytes(16, "little") + A1.to_bytes(16, "little"))
        h2_int = int.from_bytes(h2[:16], "little")
        paths, mcoms, bit_off, c_off = bytearray(), bytearray(), 0, 24
        for e, D in enumerate(self.depths):
            N = 1 << D; hid = (h2_int >> bit_off) & (N - 1); bit_off += D; cur = N + hid
            for _ in range(D): paths.extend(trees[e][cur ^ 1]); cur >>= 1
            mcoms.extend(all_coms[c_off + hid * 32:c_off + (hid + 1) * 32]); c_off += N * 32
        return salt + h2 + d_mask + u_tilde.to_bytes(16, "little") + A1.to_bytes(16, "little") + corrs + bytes(paths) + bytes(mcoms)

    def sign(self, sk: tuple, msg: bytes) -> bytes: return self.sign_det(sk, msg, os.urandom(32))

    def verify(self, pk: bytes, msg: bytes, sig: bytes) -> bool:
        if len(pk) != PK_BYTES or len(sig) != self.sig_bytes: return False
        G, S, idx = _expand_G(pk[:32]), [[0] * N_MAT for _ in range(N_MAT)], 0
        for i in range(N_MAT):
            for j in range(i, N_MAT): S[i][j] = S[j][i] = pk[32 + idx]; idx += 1
        corrs_len = (self.tau - 1) * L_EXT
        sp = 0
        salt = sig[sp:sp + 16]; sp += 16
        h2 = sig[sp:sp + 32]; sp += 32
        d_mask = sig[sp:sp + L_WIT]; sp += L_WIT
        u_tilde_b = sig[sp:sp + 16]; u_tilde = int.from_bytes(u_tilde_b, "little"); sp += 16
        A1_b = sig[sp:sp + 16]; A1 = int.from_bytes(A1_b, "little"); sp += 16
        corrs = sig[sp:sp + corrs_len]; sp += corrs_len
        paths = sig[sp:sp + 128 * 16]; sp += 128 * 16
        mcoms = sig[sp:]
        Delta = int.from_bytes(h2[:16], "little")
        all_coms, q_planes, bit_off, p_off = bytearray(b"SHS-COM|" + salt), [], 0, 0
        for e, D in enumerate(self.depths):
            N = 1 << D; hid = (Delta >> bit_off) & (N - 1); bit_off += D
            nodes, cur = [None] * (2 * N), N + hid
            for lvl in range(D): nodes[cur ^ 1] = paths[p_off + lvl * 16:p_off + (lvl + 1) * 16]; cur >>= 1
            p_off += D * 16
            for n_i in range(1, N):
                if nodes[n_i] is not None:
                    out = _XOF(b"SHS-TR|", salt + bytes([e, n_i >> 8, n_i & 0xFF]) + nodes[n_i], 32)
                    nodes[2 * n_i], nodes[2 * n_i + 1] = out[:16], out[16:]
            qp = [bytearray(L_EXT) for _ in range(D)]
            for j in range(N):
                if j == hid: all_coms.extend(mcoms[e * 32:(e + 1) * 32])
                else:
                    raw = _XOF(b"SHS-LF|", salt + bytes([e, j >> 8, j & 0xFF]) + nodes[N + j], 32 + L_EXT)
                    all_coms.extend(raw[:32]); rj = raw[32:]; diff = j ^ hid
                    for b in range(D):
                        if (diff >> b) & 1:
                            qpb = qp[b]
                            for k in range(L_EXT): qpb[k] ^= rj[k]
            if e >= 1:
                ce = corrs[(e - 1) * L_EXT:e * L_EXT]
                for b in range(D):
                    if (hid >> b) & 1:
                        qpb = qp[b]
                        for k in range(L_EXT): qpb[k] ^= ce[k]
            q_planes.extend(qp)
        h_com = hashlib.sha3_256(bytes(all_coms)).digest()
        h1 = _H32(b"SHS-CH1|", pk + msg + salt + h_com + d_mask + corrs)
        graw = _XOF(b"SHS-GAM|", h1, (SYM_E + L_EXT * 8) * 16)
        Gamma = [int.from_bytes(graw[i * 16:(i + 1) * 16], "little") for i in range(SYM_E)]
        H_chk = [int.from_bytes(graw[(SYM_E + i) * 16:(SYM_E + i + 1) * 16], "little") for i in range(L_EXT * 8)]
        q_bit = [0] * (L_EXT * 8)
        for bi in range(L_EXT):
            for s in range(8):
                val = 0
                for p in range(128):
                    if (q_planes[p][bi] >> s) & 1: val |= 1 << p
                q_bit[bi * 8 + s] = val
        q_byte = [0] * L_WIT
        for i in range(L_WIT):
            acc = 0
            for s in range(8): acc ^= mul128(OMEGA[s], q_bit[i * 8 + s])
            q_byte[i] = acc
        q_star = 0
        for b in range(128): q_star ^= mul128(1 << b, q_bit[L_WIT * 8 + b])
        Q_byte = [q_byte[i] ^ mul128(Delta, PHI[d_mask[i]]) for i in range(L_WIT)]
        v_tilde_rec = mul128(Delta, u_tilde)
        for i in range(L_EXT * 8): v_tilde_rec ^= mul128(H_chk[i], q_bit[i])
        Qc, gs, eidx = q_star, 0, 0
        for i in range(N_MAT):
            for j in range(i, N_MAT):
                gam = Gamma[eidx]; eidx += 1; g_gam = mul128(PHI[G[i][j]], gam)
                qy = qe = 0
                for k in range(5):
                    if i < k or j < k: continue
                    ia, ja = W_IDX[k][i], W_IDX[k][j]
                    qy ^= mul128(Q_byte[ia], Q_byte[ja]); qe ^= mul128(Q_byte[L_HALF + ia], Q_byte[L_HALF + ja])
                Qc ^= mul128(g_gam, qy) ^ mul128(gam, qe); gs ^= mul128(PHI[S[i][j]], gam)
        Qc ^= mul128(mul128(Delta, Delta), gs)
        A0_rec = Qc ^ mul128(Delta, A1)
        return hmac.compare_digest(h2, _H32(b"SHS-CH2|", h1 + u_tilde_b + v_tilde_rec.to_bytes(16, "little") + A0_rec.to_bytes(16, "little") + A1_b))