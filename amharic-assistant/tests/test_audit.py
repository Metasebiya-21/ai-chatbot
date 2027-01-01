"""How long the log is kept, and who can read it."""

import json
import time
from pathlib import Path

from bank_assistant.adapters import audit
from bank_assistant.adapters.audit import DAY, JsonlAudit


def line(days_ago, **more):
    return {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - days_ago * DAY)), **more}


def test_old_lines_are_deleted_at_the_start_and_words_sooner(tmp_path):
    file = tmp_path / "audit.jsonl"
    kept = [line(29, n=1), line(6, n=2, text="x")]
    file.write_text("\n".join(map(json.dumps, [line(31), *kept, line(8, text="x")])) + '\n{"at": "20')
    file.chmod(0o644)
    log = JsonlAudit(file)
    log.record(line(0, n=3))
    assert [json.loads(x).get("n") for x in file.read_text().splitlines()] == [1, 2, 3]
    assert file.stat().st_mode & 0o777 == 0o600 and [f.name for f in tmp_path.iterdir()] == ["audit.jsonl"]


def test_a_server_that_runs_for_weeks_also_deletes(tmp_path, monkeypatch):
    log = JsonlAudit(tmp_path / "audit.jsonl")
    log.record(line(0, n=1))
    assert (tmp_path / "audit.jsonl").stat().st_mode & 0o777 == 0o600
    now = time.time()
    monkeypatch.setattr(audit.time, "time", lambda: now + 31 * DAY)
    log.record(line(0, n=2))
    assert [json.loads(x)["n"] for x in (tmp_path / "audit.jsonl").read_text().splitlines()] == [2]


def test_a_device_is_left_alone():
    JsonlAudit(Path("/dev/null")).record(line(0))
    assert Path("/dev/null").is_char_device()
