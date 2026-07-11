# WISER 2025 High-Performance Computing Project

This repository contains my Julia benchmarking work from the **WISER 2025 High-Performance Computing project**. The project explores how different implementations, thread configurations, matrix or vector sizes, tile sizes, and CPU/GPU hardware affect numerical-computing performance.

## Collaboration

During this project, I worked with **Kadir Akbudak, David Keyes, and Hatem Ltaief**.

## Project work

The work developed from learning Julia and basic array operations into benchmarking larger high-performance computing problems. The main stages recorded in my process journal were:

- learning Julia syntax, arrays, command-line input, and timing tools;
- implementing **BLAS Level 1** dot-product operations;
- implementing **BLAS Level 2** matrix-vector operations;
- implementing **BLAS Level 3** matrix-matrix multiplication;
- comparing manual `for` loops, Julia built-in operations, and library-based implementations;
- calculating execution time and estimated GFLOPS;
- testing different vector and matrix sizes and thread-labelled configurations;
- running CPU benchmarks on the KAUST **Qaysar** system;
- exploring tiled CPU matrix multiplication with different tile sizes;
- running Float32 matrix-multiplication tests on a GPU using CUDA; and
- graphing and analysing how implementation choice, input size, threading, and tile size affect performance.

## Main learning outcomes

The process journal records several broad observations from the experiments:

1. Optimized library routines were generally the most efficient and scalable for larger numerical operations.
2. Manual loops were useful for understanding the algorithms, but became impractical for large inputs.
3. Performance differences became more visible as vector and matrix sizes increased.
4. Thread count alone did not guarantee better performance; workload size and implementation also mattered.
5. Tiling and GPU execution introduced additional optimization choices, including tile size, memory behaviour, and numerical precision.

These are experimental observations from this project rather than universal performance guarantees.

## Repository structure

```text
.
├── Code/
│   ├── cpu_blas/
│   │   ├── blas1_dot_product/
│   │   ├── blas2_matrix_vector/
│   │   └── blas3_matrix_matrix/
│   ├── cpu_tiled/
│   └── gpu/
├── Results/
├── .gitignore
└── README.md
```

### CPU BLAS organization

Each BLAS operation is divided into configurations named:

```text
default_threads
thread_01
thread_02
...
thread_08
```

Each configuration contains up to three implementations:

- `forloop.jl` — manually written loop implementation;
- `builtin.jl` — Julia built-in or vectorized implementation; and
- `library.jl` — implementation intended to use numerical libraries.

### Other folders

- `Code/cpu_tiled/` contains the tiled CPU matrix-multiplication experiments.
- `Code/gpu/` contains the CUDA GPU matrix-multiplication experiments.
- `Results/` contains the original saved CPU BLAS, tiled CPU, and GPU output logs.

## Requirements

- Julia
- `BenchmarkTools.jl`
- `CUDA.jl` for GPU benchmarks
- a CUDA-compatible GPU for GPU execution

Install the packages in the Julia REPL:

```julia
using Pkg
Pkg.add("BenchmarkTools")
Pkg.add("CUDA")
```

## Running a benchmark

Run Julia from the repository root.

Example BLAS Level 1 benchmark:

```bash
julia Code/cpu_blas/blas1_dot_product/thread_01/builtin.jl
```

Example BLAS Level 3 benchmark:

```bash
julia Code/cpu_blas/blas3_matrix_matrix/thread_04/library.jl
```

Example tiled CPU benchmark:

```bash
julia Code/cpu_tiled/thread_01/forloop.jl
```

Example GPU benchmark with a matrix size of 1024:

```bash
julia Code/gpu/builtin.jl 1024
```

Some programs ask for input interactively, while others use command-line arguments. Check the selected file before running it.

## Important limitations

The source code has been reorganized, but its benchmark logic has not been rewritten. Keep these limitations in mind when interpreting the files and results:

- A thread-labelled folder describes the original experimental configuration, but several manual-loop files do not use `Threads.@threads`.
- Some configurations set both Julia and BLAS threads, so the displayed effective thread count may not represent independent physical CPU cores.
- The BLAS Level 1 `library.jl` implementation is not clearly different from the built-in implementation.
- Some GPU implementations do not use every supplied tile-size argument.
- The manual GPU implementation is not a conventional shared-memory tiled kernel.
- Some saved result logs may contain incomplete runs.

## Files intentionally excluded

The organized repository excludes:

- shell scripts;
- embedded `.git` metadata;
- macOS `.DS_Store` files; and
- empty files with no project logic.
