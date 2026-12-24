# High-Performance Smith-Waterman Alignment

[![CI](https://github.com/Mistbornk/High-Performance-Smith-Waterman-Alignment/actions/workflows/ci.yml/badge.svg?event=pull_request)](https://github.com/Mistbornk/High-Performance-Smith-Waterman-Alignment/actions/workflows/ci.yml)

Pairwise DNA alignment with affine gaps, implemented three times behind one interface: a plain
scalar reference, a striped SSE4.1 kernel and a CUDA kernel that scores two pairs per warp.
Every backend is tested for identical scores.

> **Scope:** the alignment is *global* (end to end, the Needleman-Wunsch-Gotoh recurrence). The
> repository name refers to the Smith-Waterman family of dynamic programs this work started
> from; local alignment is not implemented.

| Backend | Technique | Output |
| --- | --- | --- |
| `scalar` | Gotoh recurrence, one 32-bit cell at a time | score + CIGAR |
| `striped` | striped query layout, 16 lanes of 8-bit score *differences* | score + CIGAR |
| `cuda` | anti-diagonal wavefront per warp, half-precision differences, two pairs at once | score |

## Results

Score-only throughput in GCUPS (10⁹ dynamic programming cells per second), median of 3 runs:

| Dataset | scalar, 1 thread | scalar, 8 threads | striped, 1 thread | striped, 8 threads | cuda |
| --- | ---: | ---: | ---: | ---: | ---: |
| 50,000 pairs, 150 bp | 0.17 | 1.14 | 0.29 | 1.96 | **564** |
| 20,000 pairs, 512 bp | 0.15 | 1.12 | 0.41 | 2.53 | **850** |
| 2,000 pairs, 2,000 bp | 0.15 | 0.87 | 0.48 | 2.94 | **853** |
| 5,000 pairs, 100-2,000 bp | 0.14 | 0.90 | 0.47 | 2.92 | **780** |

Measured with `scripts/run_benchmarks.py` on one RTX 3090 and a Xeon E5-2620 v4 limited to 8 CPUs
by its container. GPU times include copying the scores back but not the one-time upload. The host
was shared and busy (load average about 75 on 32 logical CPUs), so read the CPU columns as a lower
bound and do not quote the GPU/CPU ratio as a general speedup. [Benchmark](#benchmark) shows how
to repeat the measurement.

## How it works

- **Differences instead of scores.** Absolute scores grow with sequence length; differences
  between neighbouring cells do not. They fit in 8 bits on the CPU and are exact in half
  precision on the GPU, whatever the length. Scoring values outside the exact range are
  rejected, never computed wrongly.
- **Two pairs per warp.** Each GPU state variable is a `half2` holding one value for each of two
  pairs, so one instruction and one shuffle advance both.
- **Tasks grouped by length.** The GPU batch pairs tasks of similar shape to limit padding, picks
  the number of query columns per lane from the query length, and keeps very long references in
  launches of their own so they do not reduce the parallelism of the short ones.
- **Checked against an oracle.** An independent 64-bit implementation checks the CPU backends,
  including a replay of every CIGAR; the CUDA backend is compared with `scalar`. CI also runs the
  address, undefined-behaviour and thread sanitizers.

Current limits: the CUDA backend returns scores only, and it runs on a single GPU.

## Environment

- CMake 3.18 or newer.
- GCC or Clang with C++20 support for the striped SIMD backend.
- An x86 CPU with SSE4.1 support for the striped SIMD backend.
- A CMake-compatible build tool, such as GNU Make or Ninja.

The public API requires C++17. The striped kernel requires C++20.
The libsimdpp headers are included in `third_party/`; no separate installation
is required. The CUDA toolkit is only needed with `-DSW_ENABLE_CUDA=ON`.

## Build

```sh
git clone https://github.com/Mistbornk/High-Performance-Smith-Waterman-Alignment.git
cd High-Performance-Smith-Waterman-Alignment
cmake -S . -B build          # Release unless CMAKE_BUILD_TYPE says otherwise
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
build/sw-align ACGT ACTGT    # backend=striped model=global score=-2 cigar=2M1I2M
```

The default build produces the `sw` library, the `sw-align` example, the
`sw-bench` benchmark driver, and tests.

Optional CMake flags:

- `-DSW_BUILD_EXAMPLES=OFF`: disable the command-line example.
- `-DSW_BUILD_BENCHMARKS=OFF`: disable `sw-bench`.
- `-DBUILD_TESTING=OFF`: disable tests.
- `-DSW_ENABLE_STRIPED=OFF`: build without the striped backend on platforms without
  SSE4.1; the scalar backend is still available.
- `-DSW_ENABLE_CUDA=ON`: build the score-only CUDA backend (CUDA toolkit 12; defaults to
  `CMAKE_CUDA_ARCHITECTURES=86`, override for other GPUs).

## Layout

```text
include/sw/sw.hpp      encoding, Cigar, Scoring, Alignment, per-backend functions, parallel_for
include/sw/io.hpp      FASTA/FASTQ -> SequenceSet, Workload (zip | all_vs_all)
src/io.cpp             IO and Workload
src/limits.hpp         input and score range checks shared by the backends
src/scalar.cpp         sw::scalar::align / score   (naive Gotoh; the reference)
src/striped.cpp        sw::striped::align / score  (SSE4.1; only file built with C++20/libsimdpp)
src/striped/           striped SIMD kernel internals
src/cuda.cu            sw::cuda::Batch             (two pairs per warp via half2; score-only)
benchmarks/sw_bench.cpp  timing driver (one CSV row per run)
tests/                 align_test (CPU backends vs. an oracle), cuda_test (vs. scalar), io_test,
                       bench_flow_test.py
```

A CPU backend is a pair of free functions with the same signature:

```cpp
#include <sw/sw.hpp>
auto ref = sw::encode_sequence("ACGT"), query = sw::encode_sequence("ACTGT");
sw::Alignment a = sw::scalar::align(ref, query, {1, -4, -6, -1});  // score + CIGAR
std::int32_t s = sw::scalar::score(ref, query);                     // score only
```

The GPU works on whole batches, so its interface is a class that uploads once and scores many times:

```cpp
#include <sw/io.hpp>
sw::Workload work(sw::io::read_sequences("R.fa"), sw::io::read_sequences("Q.fa"), sw::Pairing::zip);
sw::cuda::Batch batch(work);           // throws when no usable GPU is present
std::vector<std::int32_t> scores;
batch.score({1, -4, -6, -1}, scores);  // scores[i] belongs to task i
```

Adding a CPU backend means one source file plus one `case` in `sw-bench`.

## Benchmark

```sh
python3 scripts/gen_dataset.py --out data/len512 --pairs 2000 --length 512
python3 scripts/run_benchmarks.py --bench build/sw-bench --dataset data/len512 \
  --threads 1,4,16 --out results/run1
```

The CUDA backend runs with `--score-only`; `--regs N` (1, 2, 4, 8 or 16) sets how many query
columns each lane owns; by default tasks are grouped by query length and each group picks its own:

```sh
build/sw-bench --reference R.fa --query Q.fa --backend cuda --score-only --regs 8
```

See [docs/benchmark.md](docs/benchmark.md) for the IO and timing contract.
