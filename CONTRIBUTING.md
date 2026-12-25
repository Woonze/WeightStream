# Contributing to WeightStream

A useful benchmark includes the slow steps. A useful bug report includes the smallest reproducible configuration.

## Local checks

Use a fresh Python 3.11+ environment on an x86-64 machine with a C compiler.

```console
python -m pip install -e .
python -m unittest discover -s tests -v
python benchmarks/summarize.py
python benchmarks/analyze_cuda.py
python benchmarks/plot.py
weightstream demo
weightstream selftest
```

These checks run without CUDA. To exercise the adapter, follow the [setup guide](docs/setup.md) on an idle Windows GPU. Keep a record of the Musubi source revision.

## Changes

- Add a failing test before changing a codec, planner guard or callback. Preserve all BF16 bit patterns, including signed zeros and NaN payloads.
- Include both passes and failures in benchmark comparisons. Follow the [replication protocol](docs/research.md#replication-protocol).
- Separate integration fixes from tuning changes so regressions are easier to trace.
- Keep generated native libraries, weights, credentials, personal images, paths, raw logs and device UUIDs out of commits and issues.
- Share aggregate measurements using the benchmark form. Use the repository's private vulnerability reporting channel if enabled for sensitive findings.

By contributing you agree to make your contribution available under the project's [MIT License](LICENSE).
