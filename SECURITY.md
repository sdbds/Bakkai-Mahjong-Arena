# Security Policy

## Supported Versions

Security fixes are applied to the `main` branch and the latest `0.1.x` release.

| Version | Supported |
| ------- | --------- |
| `0.1.x` / `main` | Yes |

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues.**

Bakkai-Mahjong-Arena is licensed under `AGPL-3.0-or-later` and includes networked server components, WebSocket protocol parsers, cryptographic P2P shuffles, and PyO3 native FFI boundaries. Publicly disclosing an unpatched vulnerability exposes live deployments before a fix is available.

Please report vulnerabilities privately using **GitHub Private Vulnerability Reporting**:

- Open a private advisory at: <https://github.com/sdbds/Bakkai-Mahjong-Arena/security/advisories/new>

When submitting a report, please include:

- The affected subsystem or file path (for example: arena server auth/WebSockets, `.bkr`/JSON/BAP1 parsers, `crates/arena-p2p`, or `crates/arena-py` FFI).
- A clear description of the vulnerability and its potential security impact.
- Minimal reproduction steps or a proof-of-concept test case.
- Any suggested remediation or mitigation, if you have one.

## Response & Disclosure Process

- We aim to acknowledge receipt of private security reports within **72 hours**.
- Once confirmed, we will work on a fix, coordinate a release, and credit reporters in the advisory unless anonymity is requested.
- Please allow a reasonable coordinated disclosure window before sharing details publicly.

## Security Scope Highlights

Reports are especially welcome for:

- Authentication, session handling, OAuth PKCE/CSRF, or bot API key exposure in `bakkai_arena.server`.
- Denial-of-service vectors (unbounded memory allocation, event-loop blocking, slow consumer stalls, or oversized frame handling).
- Concealed-hand or wall-order information leaks in public snapshots, `seat_view`, `BAP1`, or spectator broadcasts.
- Panics, out-of-bounds indexing, or undefined behavior across the Rust / PyO3 boundary (`crates/arena-py`).
- Cryptographic or protocol flaws in `crates/arena-p2p` (`ML-DSA-87`, `ML-KEM-1024 + AES-256-GCM`, and interim `NIST P-384` mental-deck group; noting that Stage A permutation integrity is currently post-kyoku audited, as documented in `docs/reference.md`).
