# Project Chimera v6.0

**Non-Classical Post-Quantum Cryptography: Alternating 2-Form Frobenius Congruence (`Chimera-Ext2`), Hadamard–Schur Matrix Completion (`SH-KEM` + `SH-SIG`), and Non-Group-Isotopic Quasigroup Primitives (`Chimera-QG v3.1` + `ChimeraSLH`)**

Author: Daniel Jimenez (`djimenez03@fisher.edu`)

## Architecture & Live AVX2+PCLMULQDQ Benchmarks

| Primitive | Hard Problem | Sizes | Live AVX2+PCLMUL C Speed | Verification |
| :--- | :--- | :--- | :--- | :--- |
| **`Chimera-Ext2` v5.6** (`ext2-103-r3`) | AFFCD on $\Lambda^2(\mathbb{F}_{2^{103}})$ | **612 B PK / 1,160 B CT** (DFR=0) | **26.5 / 51.9 / 177.7 kcyc** (`73.8 µs`) | 100% Py==C KAT, ASan PASS, `0` `vptest` |
| **`SH-KEM-55`** (v6) | HTLRD ($S = Y \odot G + E_B$) over $\mathbb{F}_{1021}$ | 3,690 B PK / 7,316 B CT (DFR $\le 2^{-139}$) | **166.8 / 259.4 / 312.9 kcyc** (`137.6 µs`) | 100% Py==C KAT, ASan PASS, `0` `ptest/cmov/div` |
| **`SH-KEM-56`** (v6, Conservative) | HTLRD over $\mathbb{F}_{1021}$ | 4,817 B PK / 9,570 B CT (DFR $\le 2^{-139}$) | **224.0 / 344.6 / 430.4 kcyc** (`190.1 µs`) | 100% Py==C KAT, ASan PASS, $2^{150.2+}$ Wiedemann |
| **`SH-SIG-19f`** (v4, Fast) | Albert-HTLRD + Binary-VOLE | **222 B PK / 5,600 B Sig** | KG `0.02 ms` / **Sign `5.25 ms` / Ver `5.18 ms`** | 100% Py==C KAT, ASan PASS, zero secret tables |
| **`SH-SIG-19s`** (v4, Small) | Albert-HTLRD + Binary-VOLE | **222 B PK / 4,510 B Sig** | KG `0.02 ms` / **Sign `39.35 ms` / Ver `38.63 ms`** | ASan PASS, zero secret tables |
| **`Chimera-QG v3.1` + `ChimeraSLH`** | Degree-5 Quasigroup over $\mathbb{F}_{2^{64}-59}^2$ | 64 B PK / 35,072 B Sig (`slh-128f`) | `686 cyc/B` AEAD / `110 ms` Verify | 100% Py==C KAT, ASan PASS |

## Quick Start (Linux / WSL / macOS x86-64)

```bash
python3 patch_v55_to_v56.py
python3 gen_shkem_v6_c.py
python3 gen_shsig_v4_c.py
python3 test_v60_all.py