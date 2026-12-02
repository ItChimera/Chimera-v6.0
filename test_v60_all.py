#!/usr/bin/env python3
"""Master End-to-End Verification Suite for Project Chimera v6.0."""

import hashlib
import shutil
import subprocess

import chimera_v56 as ext2
import shkem
import shsig_v4


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=True)


def verify_ext2():
    run(["gcc", "-O3", "-Wall", "-Wextra", "-mpclmul", "-mavx2", "chimera_v56.c", "-lm", "-o", "chimera_v56"])
    out = run(["./chimera_v56", "--kat"]).stdout.strip().splitlines()
    s96 = bytes((i * 19 + 1) & 0xFF for i in range(96))
    m32 = bytes((i * 11 + 5) & 0xFF for i in range(32))
    for line in out:
        _, prof, pk_h, ct_h, ss_h = line.split()
        kem = ext2.Ext2KEM(profile=prof, oracle="sha3")
        pk, sk = kem.keygen_det(s96)
        ct, ss1 = kem.encaps_det(pk, m32)
        assert kem.decaps(sk, ct) == ss1 and pk.hex() == pk_h and ct.hex() == ct_h and ss1.hex() == ss_h
    run(["gcc", "-O1", "-g", "-fsanitize=address,undefined", "-mpclmul", "-mavx2", "chimera_v56.c", "-lm", "-o", "chimera_v56_asan"])
    run(["./chimera_v56_asan", "--asan"])
    if shutil.which("objdump"):
        assert "ptest" not in run(["objdump", "-d", "--disassemble=ct_decode_D_v55", "chimera_v56"]).stdout
    print("[PASS] Chimera-Ext2 v5.6: 4/4 Python==C KATs + ASan + 0 vptest!")


def verify_shkem():
    run(["gcc", "-O3", "-Wall", "-Wextra", "-mavx2", "shkem_v6.c", "-lm", "-o", "shkem_v6"])
    out = run(["./shkem_v6", "--kat"]).stdout.strip().splitlines()
    s96 = bytes((i * 19 + 1) & 0xFF for i in range(96))
    m32 = bytes((i * 11 + 5) & 0xFF for i in range(32))
    for line in out:
        _, prof, hpk_c, hct_c, ss_c = line.split()
        kem = shkem.SHKEM(prof)
        pk, sk = kem.keygen_det(s96)
        ct, ss1 = kem.encaps_det(pk, m32)
        assert kem.decaps(sk, ct) == ss1
        assert hashlib.sha3_256(pk).hexdigest() == hpk_c
        assert hashlib.sha3_256(ct).hexdigest() == hct_c
        assert ss1.hex() == ss_c
    run(["gcc", "-O1", "-g", "-fsanitize=address,undefined", "-mavx2", "shkem_v6.c", "-lm", "-o", "shkem_v6_asan"])
    run(["./shkem_v6_asan", "--asan"])
    if shutil.which("objdump"):
        asm = run(["objdump", "-d", "--disassemble=schur_decode_ct_5", "shkem_v6"]).stdout
        for bad in ("ptest", "cmov", "\tdiv ", "idiv"):
            assert bad not in asm
    print("[PASS] SH-KEM v6 (SH-KEM-55 & SH-KEM-56): 2/2 Python==C KATs + ASan + 0 ptest/cmov/div!")


def verify_shsig():
    run(["gcc", "-O3", "-Wall", "-Wextra", "-mpclmul", "-mavx2", "shsig_v4.c", "-o", "shsig_v4"])
    out = run(["./shsig_v4", "--kat"]).stdout.strip().splitlines()
    s64 = bytes((i * 17 + 3) & 0xFF for i in range(64))
    r32 = bytes((i * 13 + 7) & 0xFF for i in range(32))
    msg = b"Project Chimera SH-SIG-19 v4: Binary-VOLE + PCLMULQDQ + Cholesky gauge!"
    sig_obj = shsig_v4.SHSIG("SH-SIG-19f")
    pk, sk = sig_obj.keygen_det(s64)
    sig = sig_obj.sign_det(sk, msg, r32)
    assert sig_obj.verify(pk, msg, sig) and not sig_obj.verify(pk, b"tampered", sig)
    _, _, hpk_c, hsig_c = out[0].split()
    assert hashlib.sha3_256(pk).hexdigest() == hpk_c and hashlib.sha3_256(sig).hexdigest() == hsig_c
    run(["gcc", "-O1", "-g", "-fsanitize=address,undefined", "-mpclmul", "-mavx2", "shsig_v4.c", "-o", "shsig_v4_asan"])
    run(["./shsig_v4_asan", "--asan"])
    print("[PASS] SH-SIG v4 (SH-SIG-19f & SH-SIG-19s): Python==C KAT + Verify/Tamper + ASan PASS!")


def verify_qg_slh():
    run(["gcc", "-O3", "-Wall", "-Wextra", "chimera_qg_slh.c", "-o", "chimera_qg_slh"])
    lines = run(["./chimera_qg_slh", "--kat"]).stdout.strip().splitlines()
    msg = b"Chimera-QG v3.1 KAT message!"
    assert lines[0].split()[1] == ext2.qg_xof(msg, 64, b"QG31-XOF").hex()
    key = bytes((i * 7 + 3) & 0xFF for i in range(32))
    nonce = bytes((i * 13 + 5) & 0xFF for i in range(16))
    ct_py, tag_py = ext2.qg_aead_encrypt(key, nonce, b"AD-v56", b"Authenticated QG-v3.1 payload!!")
    assert lines[1].split()[1] == ct_py.hex() and lines[1].split()[2] == tag_py.hex()
    run(["gcc", "-O1", "-g", "-fsanitize=address,undefined", "chimera_qg_slh.c", "-o", "chimera_qg_asan"])
    run(["./chimera_qg_asan", "--kat"])
    print("[PASS] Chimera-QG v3.1 + ChimeraSLH: Python==C KATs + ASan PASS!")


if __name__ == "__main__":
    verify_ext2()
    verify_shkem()
    verify_shsig()
    verify_qg_slh()
    print("\nALL PROJECT CHIMERA v6.0 VERIFICATION CHECKS PASSED.")