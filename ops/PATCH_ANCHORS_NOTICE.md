# Upstream patch-anchor notice

This notice scopes the literal upstream context used only to locate insertion
points in these delivery-time installers:

- `mac/install_faynt_dolphin_neutral2.py`
- `wsl/install_faynt_dolphin_risk1.py`

Both installers target `mateo19182/melee-llm` revision
`ef8ff4ac180722a63bc623c90b3e0f57395bb0d6`. The original files remain
recoverable from that fixed revision:

- [`melee_llm/bots/__init__.py`](https://github.com/mateo19182/melee-llm/blob/ef8ff4ac180722a63bc623c90b3e0f57395bb0d6/melee_llm/bots/__init__.py),
  SHA-256 `5c5e4b1ad017c9b7f333a97ba4daecc2e6f1706c24085d7df631e2481001d86f`.
- [`melee_llm/bots/bot_faynt.py`](https://github.com/mateo19182/melee-llm/blob/ef8ff4ac180722a63bc623c90b3e0f57395bb0d6/melee_llm/bots/bot_faynt.py),
  SHA-256 `c1fb0826a7d63bcad0e2c9aca7d56efc69ad9abe2146b16a6fdc4827f61ac348`.

The two installers carry the same five locator strings. Each occurs exactly
once in the pinned source. Their exact extent, measured as UTF-8 text including
newlines, is:

| Locator | Pinned file | Exact extent |
| --- | --- | --- |
| Faynt class | `__init__.py` | 134 bytes; 3 physical lines, 2 nonblank |
| bot imports | `bot_faynt.py` | 72 bytes; 4 physical lines, 3 nonblank |
| bot state | `bot_faynt.py` | 97 bytes; 2 physical lines, 2 nonblank |
| bot info | `bot_faynt.py` | 58 bytes; 1 physical line, 1 nonblank |
| controller proposal | `bot_faynt.py` | 116 bytes; 1 physical line, 1 nonblank |

That is 477 bytes across 11 physical lines (9 nonblank) per installer, with
identical locator text duplicated between the macOS and WSL installers. These
are minimal match contexts needed for fail-closed interoperability, not copied
implementations or long upstream sections. The installers verify the complete
upstream-file hashes before matching them.

The installer bytes are preserved. In particular, completed preregistrations
record the macOS installer's SHA-256 as
`3c38ceb4d2d22987ecc193d50a709a0543d1a491d3e097d7bac7eb59c2f1600b`.
No generator or rewrite is added: doing so would invalidate those attestations
without reducing any substantial copied section. This factual scope notice
does not select a license for this repository and does not add a license grant
for the pinned upstream repository.
