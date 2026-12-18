# Contributing to `muse-inference`

## Develop and test

The Python client, CLI and serving code live in `python/src/muse_inference/`; wheel build and validation tools live in `packaging/`. Follow **Install from source** in the [README](README.md) for platform prerequisites and setup of the [ExecuTorch submodule](third-party/executorch).

From the repository root, in an active virtual environment:

```sh
uv pip install -e '.[dev]'
python -m pytest tests
```

To run just the CLI tests, use `python -m pytest tests/test_cli.py`.

## Issues and pull requests

For bugs, include your OS, GPU, `muse-inference` version, the command you ran, and what you expected. Report security issues through [Meta's bug bounty program](https://bugbounty.meta.com/), not a public issue.

Start your branch from `main`. Keep the change focused, add a regression test for a bug fix, and update the relevant guide when user-facing behavior changes. In your pull request, state how you tested the change, including which platforms you exercised. Before your first contribution, complete the [Meta Contributor License Agreement](https://code.facebook.com/cla).

By contributing, you agree that your contributions will be licensed under this repository's [Apache 2.0 license](LICENSE). All participants are expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
