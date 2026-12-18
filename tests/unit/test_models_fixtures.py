"""Fixtures shared by the ``test_models_*`` tests: fake system outputs.

This module contains no test; it is imported by the other ``test_models_*`` modules.
Outputs are trimmed but follow the real format of each tool.
"""

from __future__ import annotations

# /proc/cpuinfo: 1 socket, 2 physical cores, 4 threads, AVX2 + AVX-512 + AMX (Sapphire Rapids-like).
CPUINFO_AVX512_AMX = """\
processor\t: 0
vendor_id\t: GenuineIntel
model name\t: Intel(R) Xeon(R) Gold 6430
physical id\t: 0
core id\t\t: 0
flags\t\t: fpu sse sse2 avx avx2 fma avx512f avx512bw avx512vl avx512_bf16 amx_bf16 amx_tile amx_int8
vmx flags\t: vnmi preemption_timer

processor\t: 1
vendor_id\t: GenuineIntel
model name\t: Intel(R) Xeon(R) Gold 6430
physical id\t: 0
core id\t\t: 1
flags\t\t: fpu sse sse2 avx avx2 fma avx512f avx512bw avx512vl avx512_bf16 amx_bf16 amx_tile amx_int8

processor\t: 2
vendor_id\t: GenuineIntel
model name\t: Intel(R) Xeon(R) Gold 6430
physical id\t: 0
core id\t\t: 0
flags\t\t: fpu sse sse2 avx avx2 fma avx512f avx512bw avx512vl avx512_bf16 amx_bf16 amx_tile amx_int8

processor\t: 3
vendor_id\t: GenuineIntel
model name\t: Intel(R) Xeon(R) Gold 6430
physical id\t: 0
core id\t\t: 1
flags\t\t: fpu sse sse2 avx avx2 fma avx512f avx512bw avx512vl avx512_bf16 amx_bf16 amx_tile amx_int8
"""

# /proc/cpuinfo: old CPU without AVX2.
CPUINFO_NO_AVX2 = """\
processor\t: 0
model name\t: Intel(R) Core(TM)2 Duo CPU     E8400  @ 3.00GHz
physical id\t: 0
core id\t\t: 0
flags\t\t: fpu sse sse2 ssse3 sse4_1

processor\t: 1
model name\t: Intel(R) Core(TM)2 Duo CPU     E8400  @ 3.00GHz
physical id\t: 0
core id\t\t: 1
flags\t\t: fpu sse sse2 ssse3 sse4_1
"""

# /proc/cpuinfo: ARM64 (no "model name", "Features" key).
CPUINFO_ARM = """\
processor\t: 0
BogoMIPS\t: 48.00
Features\t: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics
CPU implementer\t: 0x41

processor\t: 1
BogoMIPS\t: 48.00
Features\t: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics
CPU implementer\t: 0x41
"""

MEMINFO = """\
MemTotal:       16303740 kB
MemFree:         1203456 kB
MemAvailable:   11534336 kB
Buffers:          204800 kB
SwapTotal:       2097148 kB
"""

# nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version,compute_cap
#            --format=csv,noheader,nounits
NVIDIA_SMI_TWO = """\
NVIDIA GeForce RTX 4090, 24564, 1024, 550.54.15, 8.9
NVIDIA RTX A500 Laptop GPU, 4096, 17, 580.196.07, 8.6
"""

# Memory not reported ("[N/A]"), as on some unified-memory GPUs.
NVIDIA_SMI_NA = "NVIDIA Example GPU, [N/A], [N/A], 580.00.00, 12.1\n"

ROCM_SMI_JSON = """{
  "card0": {"Card Series": "Radeon RX 7900 XTX", "VRAM Total Memory (B)": "25753026560",
            "VRAM Total Used Memory (B)": "1073741824"},
  "system": {"Driver version": "6.8.0"}
}"""

LSPCI_MM = """\
00:02.0 "VGA compatible controller" "Intel Corporation" "Raptor Lake-P [Iris Xe Graphics]" -r04 "Lenovo" "Device 22e4"
01:00.0 "3D controller" "NVIDIA Corporation" "GA107GLM [RTX A500 Laptop GPU]" -ra1 "Lenovo" "Device 22e4"
00:1f.3 "Audio device" "Intel Corporation" "Raptor Lake-P/U/H cAVS" -r01 "Lenovo" "Device 22e4"
"""
