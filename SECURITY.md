# Security policy

Photo Studio runs entirely on your own Mac and serves its UI on `127.0.0.1` only. Photos are never
uploaded anywhere.

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub:
**Security > Report a vulnerability** on this repository. Do not open a public issue for them.

Include the version (commit), what an attacker can do, and steps to reproduce. You will get an
answer within a week.

## Scope

- The local web server (`photo-studio`) and its API.
- Model weight downloads: every file is pinned by SHA-256 in `src/photo_studio/weights.py`, and a
  mismatch aborts the download.

Running the server on a non-loopback address (for example with a reverse proxy) is not supported.
