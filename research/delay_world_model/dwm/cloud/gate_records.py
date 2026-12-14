"""Publish one local R3 gate record for two verified pytest invocations.

The caller authenticates the worker receipt, image and inventory. Only digests
and test summaries cross into the local gate log. No remote process writes it.
"""
import hashlib
import os
import re
import subprocess

from dwm.registry import access, gates, records, runtime


_GATES = ("G-ARNES", "G-RNG", "G-ORACULOS")
_IDENTITY = {"code_rev", "inventory_sha256", "image_sha256"}
_PROOF = _IDENTITY | {"gate", "command_sha256", "stdout_sha256", "exit_code", "receipt_sha256"}
_SHA = re.compile(r"[0-9a-f]{64}")
_PYTEST = (r'\$PY -m pytest (?:(?:train/)?tests/test_[a-z0-9_]+\.py )+'
           r'-q -k (?:[a-z0-9_]+|"[a-z0-9_ ]+")')
_COMMAND = re.compile(r"(cd \$MD && (?:DWM_ARMS=A )?" + _PYTEST + r") && (cd \$DWM && " + _PYTEST + r")")
_STATUS = re.compile(r"\b\d+ (?:passed|failed|skipped|errors?|xfailed|xpassed)\b")
_PASS = re.compile(r"\b[1-9]\d* passed\b")
_FAIL = re.compile(r"\b[1-9]\d* (?:failed|skipped|errors?|xfailed|xpassed)\b")
_COUNT = r"\d+ (?:passed|failed|skipped|errors?|xfailed|xpassed|deselected|warnings?|rerun)"
_SUMMARY = re.compile(r"=* *" + _COUNT + r"(?:, " + _COUNT + r")*"
                      r"(?: in [\d.]+s(?: \([\d:]+\))?)? *=*")


def segment(command: str) -> tuple[str, str]:
    """Split the two literal shell segments without expanding their variables."""
    parts = _COMMAND.fullmatch(command) if type(command) is str else None
    if not parts:
        raise ValueError("expected exactly one MD and one DWM pytest segment")
    return parts.groups()


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_digest(value):
    return type(value) is str and _SHA.fullmatch(value) is not None


def _result(origin, command, status, output):
    if type(status) is not int or type(output) is not str:
        raise ValueError("invalid pytest exit or output")
    summaries = []
    passes = 0
    for line in output.splitlines():
        counts = _STATUS.findall(line)
        if not counts:
            continue
        # A diagnostic might mention a count alongside a path or worker ID.
        # Retain only the counts in that case, and never credit a diagnostic.
        if _SUMMARY.fullmatch(line):
            summaries.append(line)
            passes += bool(_PASS.search(line))
        else:
            summaries.append(", ".join(counts))
    passed = (status == 0 and passes >= command.count("-m pytest")
              and not any(_FAIL.search(line) for line in summaries))
    return dict(origin=origin, command_sha256=_digest(command), stdout_sha256=_digest(output),
                exit_code=status, summary=summaries, passed=passed)


def _remote(gate, command, identity, response):
    if type(response) is not tuple or len(response) != 3:
        raise ValueError("invalid remote response")
    status, output, proof = response
    part = _result("runpod", command, status, output)
    if (type(proof) is not dict or set(proof) != _PROOF
            or not _is_digest(proof["receipt_sha256"]) or type(proof["exit_code"]) is not int
            or proof["exit_code"] != status or proof["gate"] != gate
            or any(proof[k] != identity[k] for k in _IDENTITY)
            or any(proof[k] != part[k] for k in ("command_sha256", "stdout_sha256"))):
        raise ValueError("remote proof does not match the gate, identity or output")
    return dict(part, receipt_sha256=proof["receipt_sha256"])


def run(gate: str, invoke, *, identity: dict) -> dict:
    """Run a split gate, append to the local gate log and return its record.

    identity contains lowercase SHA-256 values code_rev, inventory_sha256 and
    image_sha256. invoke(gate, literal_md_command) returns (exit_code, stdout,
    proof). The verified proof repeats the identity plus gate, command_sha256,
    stdout_sha256, exit_code and receipt_sha256. Text hashes use unmodified
    UTF-8 bytes. Receipt authentication belongs to invoke.

    Test failures return a negative record. Unverified evidence raises before
    publication. A nonzero remote exit short-circuits the local command as in
    the original shell expression.
    """
    if gate not in _GATES:
        raise ValueError("not a split gate")
    if (type(identity) is not dict or set(identity) != _IDENTITY
            or not all(_is_digest(v) for v in identity.values())):
        raise ValueError("invalid split gate identity")
    pinned = identity.copy()
    registry = access.registry().resolve(strict=True)
    command = gates.commands()[gate]
    remote, local = segment(command)
    log = gates.gate_log()
    arms = os.environ.get("DWM_ARMS", "")

    def check_revision():
        if (identity != pinned or gates.gate_log() != log or log.is_symlink()
                or access.registry().resolve(strict=True) != registry or os.environ.get("DWM_ARMS", "") != arms
                or records.code_revision() != pinned["code_rev"] or gates.commands()[gate] != command):
            raise ValueError("gate identity, revision, command or registry changed")

    check_revision()
    runtime.preflight()
    first = _remote(gate, remote, pinned, invoke(gate, remote))
    check_revision()
    parts = [first]
    if first["exit_code"] == 0:
        # The remote job can take minutes. Recheck local resources on return.
        runtime.preflight()
        proc = subprocess.run(["bash", "-euo", "pipefail", "-c", local], cwd=os.environ["DWM"],
                              text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        parts.append(_result("wsl", local, proc.returncode, proc.stdout))
        check_revision()

    row = dict(gate=gate, fecha_utc=records.utc(), code_rev=pinned["code_rev"], command=command,
               summary=[s for part in parts for s in part["summary"]], DWM_ARMS="A" if gate == "G-ARNES" else arms,
               exit_code=parts[-1]["exit_code"], passed=len(parts) == 2 and all(p["passed"] for p in parts),
               identity=pinned, segments=parts)
    records.append(log, row)
    return row
