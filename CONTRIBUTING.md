# Contributing to remat-zero

Thanks for helping improve `remat-zero`!

## Development Setup

Requirements: any C++20 compiler (`g++` or `clang++`) and Python 3 for tests.

```bash
make
make test
```

## Guidelines

- **Keep it zero-dependency:** `remat_zero.cpp` should compile standalone with only the C++20 standard library and `-Wall -Wextra -Werror`.
- **Verify every schedule:** Any algorithmic change must preserve exact feasibility (`peak_mem <= budget`) and pass `make test`.
- **Share benchmarks on algorithmic PRs:** Include before/after compute overhead and wall-clock time on reproducible DAGs.
