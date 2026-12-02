#!/usr/bin/env python3
"""Chimera-Schur KEM (SH-KEM-55 & SH-KEM-56) — Pure Python 3 Reference (KAT-compatible with shkem_v6.c)."""

import hashlib
import hmac
import os

P = 1021
S_MSG = 8
SH_PROFILES = {
    "SH-KEM-55": {"n": 76, "r": 5, "w": 5, "wC": 5},
    "SH-KEM-56": {"n": 87, "r": 5, "w": 6, "wC": 6},
}


class SHKEM:
    def __init__(self, profile: str = "SH-KEM-55"):
        cfg = SH_PROFILES[profile]
        self.name = profile
        self.n, self.r, self.w, self.wC = cfg["n"], cfg["r"], cfg["w"], cfg["wC"]
        self.t_err = 2 * self.r * self.w + self.wC
        self.sym_entries = self.n * (self.n + 1) // 2
        self.mat_bytes = (self.sym_entries * 10 + 7) // 8
        self.pk_bytes = 32 + self.mat_bytes
        self.ct_bytes = 2 * self.mat_bytes

    def _pack_sym10(self, M: list) -> bytes:
        flat = [M[i][j] & 0x3FF for i in range(self.n) for j in range(i, self.n)]
        while len(flat) & 3:
            flat.append(0)
        out = bytearray()
        for k in range(0, len(flat), 4):
            v = flat[k] | (flat[k + 1] << 10) | (flat[k + 2] << 20) | (flat[k + 3] << 30)
            out.extend(v.to_bytes(5, "little"))
        return bytes(out[:self.mat_bytes])

    def _unpack_sym10(self, data: bytes) -> list:
        buf = data + b"\x00" * 16
        flat, o = [], 0
        for _ in range(0, self.sym_entries, 4):
            v = int.from_bytes(buf[o:o + 5], "little"); o += 5
            flat.extend([(v >> (10 * i)) & 0x3FF for i in range(4)])
        M = [[0] * self.n for _ in range(self.n)]
        idx = 0
        for i in range(self.n):
            for j in range(i, self.n):
                val = flat[idx]; idx += 1
                if val >= P:
                    val -= P
                M[i][j] = M[j][i] = val
        return M

    def _expand_G(self, rho: bytes) -> list:
        per_lane = ((self.sym_entries + 3) // 4) * 3
        lanes = [hashlib.shake_256(f"SHK-G{L}|".encode() + rho).digest(per_lane) for L in range(4)]
        pos = [0, 0, 0, 0]
        G = [[0] * self.n for _ in range(self.n)]
        cnt = 0
        for i in range(self.n):
            for j in range(i, self.n):
                L = cnt & 3; cnt += 1
                w = int.from_bytes(lanes[L][pos[L]:pos[L] + 3], "little"); pos[L] += 3
                G[i][j] = G[j][i] = (w % (P - 1)) + 1
        return G

    def _sample_sym_rank_k(self, tag: bytes, seed: bytes, k: int) -> list:
        raw = hashlib.shake_256(tag + seed).digest(k * (self.n + 1) * 3)
        pos, A, d = 0, [], []
        for _ in range(k):
            d.append((int.from_bytes(raw[pos:pos + 3], "little") % (P - 1)) + 1); pos += 3
            row = []
            for _ in range(self.n):
                row.append(int.from_bytes(raw[pos:pos + 3], "little") % P); pos += 3
            A.append(row)
        M = [[0] * self.n for _ in range(self.n)]
        for i in range(self.n):
            for j in range(i, self.n):
                M[i][j] = M[j][i] = sum(d[t] * A[t][i] * A[t][j] for t in range(k)) % P
        return M

    @staticmethod
    def _msg40_to_block(env40: bytes) -> list:
        M = [[0] * S_MSG for _ in range(S_MSG)]
        bp = 0
        for i in range(S_MSG):
            for j in range(i, S_MSG):
                v = 0
                for b in range(9):
                    if bp < 320:
                        v |= ((env40[bp >> 3] >> (bp & 7)) & 1) << b
                    bp += 1
                M[i][j] = M[j][i] = v
        return M

    @staticmethod
    def _block_to_msg40(M: list) -> bytes:
        env, bp = bytearray(40), 0
        for i in range(S_MSG):
            for j in range(i, S_MSG):
                v = M[i][j]
                for b in range(9):
                    if bp < 320:
                        env[bp >> 3] |= ((v >> b) & 1) << (bp & 7)
                    bp += 1
        return bytes(env)

    def _schur_decode(self, D: list) -> list:
        n, m = self.n, self.n - S_MSG
        A = [D[S_MSG + i][S_MSG:] + D[S_MSG + i][:S_MSG] for i in range(m)]
        B = [D[i][S_MSG:] + D[i][:S_MSG] for i in range(S_MSG)]
        used = [False] * m
        for col in range(m):
            piv = next((i for i in range(m) if not used[i] and A[i][col] != 0), None)
            if piv is None:
                continue
            used[piv] = True
            iv = pow(A[piv][col], P - 2, P)
            rc = [(A[piv][j] * iv) % P for j in range(n)]
            for i in range(m):
                if not used[i] and A[i][col]:
                    f, Ai = A[i][col], A[i]
                    for j in range(col, n):
                        Ai[j] = (Ai[j] - f * rc[j]) % P
            for i in range(S_MSG):
                if B[i][col]:
                    f, Bi = B[i][col], B[i]
                    for j in range(col, n):
                        Bi[j] = (Bi[j] - f * rc[j]) % P
        return [B[i][m:] for i in range(S_MSG)]

    def keygen_det(self, seed96: bytes) -> tuple:
        rho, sk_seed, z_rej = seed96[:32], seed96[32:64], seed96[64:96]
        G = self._expand_G(rho)
        Y = self._sample_sym_rank_k(b"SHK-Y|", sk_seed, self.r)
        EB = self._sample_sym_rank_k(b"SHK-EB|", sk_seed, self.w)
        S = [[(Y[i][j] * G[i][j] + EB[i][j]) % P for j in range(self.n)] for i in range(self.n)]
        pk = rho + self._pack_sym10(S)
        h_pk = hashlib.sha3_256(b"SHK-PK|" + pk).digest()
        return pk, (z_rej, h_pk, G, S, Y)

    def keygen(self) -> tuple:
        return self.keygen_det(os.urandom(96))

    def _pke_enc(self, G: list, S: list, M_blk: list, coins: bytes) -> bytes:
        U = self._sample_sym_rank_k(b"SHK-U|", coins, self.r)
        EA = self._sample_sym_rank_k(b"SHK-EA|", coins, self.w)
        EC = self._sample_sym_rank_k(b"SHK-EC|", coins, self.wC)
        C1 = [[(U[i][j] * G[i][j] + EA[i][j]) % P for j in range(self.n)] for i in range(self.n)]
        C2 = [[(U[i][j] * S[i][j] + EC[i][j]) % P for j in range(self.n)] for i in range(self.n)]
        for i in range(S_MSG):
            for j in range(S_MSG):
                C2[i][j] = (C2[i][j] + M_blk[i][j]) % P
        return self._pack_sym10(C1) + self._pack_sym10(C2)

    def encaps_det(self, pk: bytes, m32: bytes) -> tuple:
        tag = hashlib.sha3_256(b"SHK-PAD|" + m32).digest()[:8]
        M_blk = self._msg40_to_block(m32 + tag)
        h_pk = hashlib.sha3_256(b"SHK-PK|" + pk).digest()
        kr = hashlib.sha3_512(b"SHK-FO|" + m32 + h_pk).digest()
        ct = self._pke_enc(self._expand_G(pk[:32]), self._unpack_sym10(pk[32:]), M_blk, kr[32:])
        ch = hashlib.sha3_256(b"SHK-CT|" + ct).digest()
        return ct, hashlib.sha3_256(b"SHK-SS|" + kr[:32] + ch).digest()

    def encaps(self, pk: bytes) -> tuple:
        return self.encaps_det(pk, os.urandom(32))

    def decaps(self, sk: tuple, ct: bytes) -> bytes:
        z_rej, h_pk, G, S, Y = sk
        C1 = self._unpack_sym10(ct[:self.mat_bytes])
        C2 = self._unpack_sym10(ct[self.mat_bytes:])
        D = [[(C2[i][j] - Y[i][j] * C1[i][j]) % P for j in range(self.n)] for i in range(self.n)]
        env40 = self._block_to_msg40(self._schur_decode(D))
        m32, tag = env40[:32], env40[32:]
        exp_tag = hashlib.sha3_256(b"SHK-PAD|" + m32).digest()[:8]
        kr = hashlib.sha3_512(b"SHK-FO|" + m32 + h_pk).digest()
        ct_chk = self._pke_enc(G, S, self._msg40_to_block(env40), kr[32:])
        ch = hashlib.sha3_256(b"SHK-CT|" + ct).digest()
        ok = hmac.compare_digest(tag, exp_tag) and hmac.compare_digest(ct_chk, ct)
        return hashlib.sha3_256(b"SHK-SS|" + (kr[:32] if ok else z_rej) + ch).digest()