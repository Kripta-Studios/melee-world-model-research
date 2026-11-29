# Timestamp errata (append-only)

Recorded at `2026-11-29T14:51:02.6908834+01:00`, before any first-hit label
generation or inspection.

The `frozen_at` strings in `prereg.json` (`15:06:00+01:00`) and
`protocol_amendment.json` (`15:18:00+01:00`) were entered manually and are
impossible future times. They are not valid temporal attestations and are not
being silently rewritten. The authoritative local creation/last-write times are:

- `prereg.json`: `2026-11-29T14:49:49+01:00`; original SHA-256
  `84762daacf141db890c701685dd30ebb608be668dc24650138f81db22d37dacf`.
- `PREREG.md`: `2026-11-29T14:49:49+01:00`; original SHA-256
  `452ee79e8322737ec36a8cc7e6f58c3b06dfb0d623be427abb5ae58b9d2b9b3f`.
- `protocol_amendment.json`: `2026-11-29T14:50:45+01:00`; its embedded future
  time is likewise invalid; the file's pre-run hash is captured by the result.

No first-hit experiment had been run when these files and this erratum were
written. This erratum changes no hypotheses, seeds, labels, metrics or gates.
