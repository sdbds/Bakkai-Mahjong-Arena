# Contributing to Bakkai-Mahjong-Arena

Thank you for your interest in contributing to **Bakkai-Mahjong-Arena**!

## Prerequisites

- **Python**: 3.11+
- **Rust**: 1.92.0 (pinned via [`rust-toolchain.toml`](rust-toolchain.toml), Edition 2024)
- **Maturin**: `maturin>=1.9,<2.0`

If you use `rustup`, running any `cargo` command inside this repository automatically activates the pinned toolchain from `rust-toolchain.toml`.

## Local Development Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 2. Install build, server, and test dependencies
python -m pip install --upgrade pip "maturin>=1.9,<2.0"
python -m pip install -e ".[arena,dev]" --no-build-isolation
```

Alternatively, compile the native PyO3 extension directly into `python/bakkai_arena/` with `maturin develop`:

```bash
maturin develop --release --locked --extras arena,dev
```

## Running Tests & Checks

`tests/conftest.py` automatically adds `python/` to `sys.path` when needed, so `pytest` works directly from the repository root once the native extension is built.

```bash
# Rust workspace lints and unit/integration tests
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings -D clippy::allow_attributes_without_reason
cargo test --workspace --exclude arena-py --locked
cargo test -p arena-py --lib --locked  # Requires a linkable Python runtime

# Python SDK & arena server tests
pytest -m "not slow and not cuda"
```

If you modify Rust code in `crates/`, rebuild the extension before running `pytest`:

```bash
maturin develop --release --locked
```

### Incremental Rust Audit

CI runs the same [pinned ohmyrust scanner](https://github.com/agnogad/ohmyrust/blob/cef2cfad6eb46ae067082b5cf0d89f9810903cf9/skills/ohmyrust/scripts/audit.mjs)
on the PR base (or the previous main revision) and the working tree. All unwaived
errors block the build. Existing warnings may move, but a new warning cannot be
offset by deleting another. For files flagged for clone density, the count must
not grow. Use a local lint reason when an exception is necessary; avoid broad waivers.

To check locally, supply the scanner and a clean source snapshot of the base revision:

```bash
node --test .ohmyrust/check.test.mjs
node .ohmyrust/check.mjs /path/to/audit.mjs /path/to/base-tree
```

For changes to rollout branching, `cargo run --release --locked -p arena-env --example bench_rollout_spawn`
reports single-threaded spawn-and-drop timings with and without event history.
Compare runs on the same machine with the same build profile.

## Pull Request Guidelines

- Keep changes focused and add regression tests for bug fixes or new behavior.
- Ensure Rust changes pass `cargo test --workspace --exclude arena-py --locked` and `cargo clippy`.
- Ensure Python and server changes pass `pytest -m "not slow and not cuda"`.
- Never log or commit secrets, OAuth credentials, or API keys.
- Security issues must be reported privately following [`SECURITY.md`](SECURITY.md) rather than opened as public issues or PRs.

## Licensing

By contributing to this repository, you agree that your contributions will be licensed under the **GNU Affero General Public License v3.0 or later** (`AGPL-3.0-or-later`; see [`LICENSE`](LICENSE)). Upstream Apache-2.0 attribution notices in [`NOTICE`](NOTICE) and [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt) must be preserved.
