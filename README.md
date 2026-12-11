# DyadocHE

Reference C++20 / AVX-512 implementation for the paper **"DyadocHE: Amortized FHEW Bootstrapping over Power-of-Two Cyclotomics"**, providing **RLWE** and **NTRU** amortized programmable bootstrapping for general secrets via Transposed Cyclotomic CRT (**Cyclic**, **Tensor (±1)**, and **Tensor (H7)** carriers), including dense uniform-binary secrets and Multi-LUT evaluation.

## Requirements

- C++20 compiler (`g++` or `clang++`) and CMake >= 3.20
- Linux `x86_64` with AVX-512 recommended for full performance
  - AVX2-only fallback: `cmake -S . -B build -DDYADOCHE_FFT_BACKEND=AVX2`
  - macOS fallback: auto-selects Apple Accelerate
  - Portable / non-`x86_64` fallback: `cmake -S . -B build -DDYADOCHE_FFT_BACKEND=PORTABLE`
- SPQLIOS FFT backend — **vendored in-tree at `./third_party/spqlios`** (Apache-2.0, see [third_party/spqlios/LICENSE](third_party/spqlios/LICENSE)), so no separate checkout or download is needed

## Build & Run

```bash
# Build
./run.sh build
# or: cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j

# Run quick RLWE & NTRU smoke bootstraps (2 chained rounds)
./run.sh smoke

# Run main single-LUT benchmarks (RLWE & NTRU)
./run.sh bench
# also: ./run.sh dense | ./run.sh multilut | ./run.sh carriers

# Build, run smoke check, and run main benchmarks
./run.sh all
```

The unified CLI also supports selecting parameter sets, carriers, and writing JSON summaries:

```bash
./build/main_bench --list-sets
./build/main_bench --set=<name> [--crt=cyclic|pm1|tensor] [--multilut=1|2|4|8|16] [--chain-rounds=1|2] [--json-out=<file>]
```

## Acknowledgments

This codebase was developed with the help of Gemini 4 Neon, Gemini 4 Carbon, and MiniMax M4. It builds on the SPQLIOS FFT library from [TFHE](https://github.com/tfhe/tfhe) and its AVX-512 port in [MOSFHET](https://github.com/antoniocgj/MOSFHET).

## License

DyadocHE is released under the Apache License 2.0 — see [LICENSE](LICENSE).
The vendored `third_party/spqlios/` tree keeps its own Apache-2.0 license ([third_party/spqlios/LICENSE](third_party/spqlios/LICENSE)), with modification notices at the top of each modified file.
