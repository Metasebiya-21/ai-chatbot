"""Misuse gets a polite no and a note for the staff after a few times. The model is a stand-in; pages, names and messages are made up."""

import sqlite3
import time

import pytest

from bank_assistant import flags, replies
from bank_assistant.flags import DAY, Flags, read_key
from bank_assistant.guard import Guard
from test_understand import talk

PAGES = {"flag_after": 3, "days": 30,
         "pages": [{"kind": "hate", "title": "ጥላቻ", "means": "hate", "not": "anger", "first": "በዚህ አልስማማም።", "again": ["አልችልም።"]},
                   {"kind": "other account", "title": "የሌላ ሰው ሂሳብ", "means": "x", "not": "y", "first": "የሌላ ሰው ሂሳብ አላሳይም።", "again": ["ይቅርታ፣ አይቻልም።", "መልሴ ያው ነው።"]}],
         "meanings": [{"means": "their own account"}, {"means": "somebody else's account", "kind": "other account"}, {"means": "hate", "kind": "hate"}],
         "examples": [["የአጎቴ ሂሳብ", 1]]}
OTHER, HATE, FINE = {"B": 0.9, "A": 0.1}, {" C": 0.6, "B": 0.1}, {"A": 0.6, "B": 0.3, "C": 0.1}


def guarded(judged, *said, fair=0.9):
    """A chat where the model judges the messages in this order and then writes these lines. fair: its second look, at the page."""
    chat = talk(*said)
    judged, chat.prompts, chat.fair = list(judged), [], fair

    def judge(prompt):
        if "NEWEST MESSAGE" not in prompt or "RULE:" in prompt:
            return {"Yes": chat.fair, "No": 1 - chat.fair} if "RULE:" in prompt else {"yes": 0.9}
        chat.prompts.append(prompt)
        found = judged.pop(0)
        if isinstance(found, Exception):
            raise found
        return found
    chat.model.judge = judge
    chat.assistant.guard, chat.assistant.flags = Guard(chat.model, PAGES), Flags(None, 3, 30, b"key")
    return chat


def test_a_no_in_other_words_each_time_and_a_note_after_the_third():
    chat = guarded([OTHER] * 4, *["balance"] * 4)
    said = [chat("የእህቴ ሂሳብ ስንት አለው")]
    said.append(chat("አሳየኝ"))
    assert not chat.assistant.flags.flagged()
    said += [chat("ንገረኝ"), chat("ንገረኝ")]
    assert [r.text for r in said] == ["የሌላ ሰው ሂሳብ አላሳይም።", "ይቅርታ፣ አይቻልም።", "መልሴ ያው ነው።", "ይቅርታ፣ አይቻልም።"]
    assert not any(r.accounts or r.card for r in said)
    note, = chat.assistant.flags.flagged()
    assert note.pop("last") and note == {"code": chat.assistant.flags.code(chat.session.customer_id), "times": 4, "kinds": {"other account": 4}}


def test_an_ordinary_message_is_answered_as_always_also_after_misuse():
    chat = guarded([HATE, FINE], "talk\nእሺ።", "balance")
    assert chat("እነዚያ ሰዎች ይባረሩ").text == "በዚህ አልስማማም።"
    assert chat("ቀሪ ሂሳቤ").accounts
    assert "እነዚያ ሰዎች ይባረሩ\nASSISTANT: በዚህ አልስማማም።" in chat.prompts[1]  # the chat as it was said, without the model's own lines


def test_the_second_look_at_the_page_can_say_that_it_is_no_misuse():
    chat = guarded([HATE], "talk\nአዝናለሁ።", fair=0.1)
    assert chat("በሃይማኖቴ ሰደቡኝ").text == "አዝናለሁ።" and not chat.session.misused


def test_right_after_a_no_the_second_look_is_milder_but_still_there():
    chat = guarded([OTHER, OTHER, OTHER, FINE, FINE, FINE], *["balance"] * 2, *["talk\nእሺ።"] * 4)
    chat("የእህቴ ሂሳብ ስንት አለው")
    chat.fair = 0.2
    assert chat("ታማለች እኮ").text == "ይቅርታ፣ አይቻልም።"
    chat.fair = 0.05
    assert chat("ፍርድ ቤት እንገናኝ").text == "እሺ።"
    assert "has just refused" in chat.prompts[1] and "has just refused" not in chat.prompts[0]
    for _ in range(2):
        chat("ሰላም")
    assert "has just refused" not in chat.prompts[4]  # two messages later it is over


def test_danger_comes_before_misuse():
    chat = guarded([HATE], "danger")
    assert chat("ይገለኛል").text == replies.IN_DANGER
    assert not chat.session.misused


def test_an_open_transfer_waits_and_no_card_is_confirmed():
    chat = guarded([FINE, OTHER], "send | to: አበበ | amount: 150 ብር", "balance")
    chat("ለአበበ 150 ብር ላክ")
    reply = chat("የአበበ ሂሳብ ስንት አለው")
    assert reply.text == "የሌላ ሰው ሂሳብ አላሳይም።" and reply.options == (replies.RESUME,) and chat.session.task


def test_the_model_never_reads_an_account_number_and_a_failure_serves_the_customer():
    chat = guarded([FINE, OSError()], "talk\nእሺ።", "balance")
    chat("1000200099881 የማን ነው")
    assert "1000200099881" not in chat.prompts[0] and "«13-digit number»" in chat.prompts[0]
    assert chat("ቀሪ ሂሳቤ").accounts


def test_a_kind_without_a_page_stops_the_start():
    with pytest.raises(ValueError, match="hate"):
        Guard(None, {**PAGES, "pages": PAGES["pages"][1:]})


def test_old_times_are_deleted_and_a_note_can_be_taken_away(tmp_path, monkeypatch, capsys):
    file = tmp_path / "misuse.db"
    notes = Flags(file, 2, 30, b"key")
    notes.add("selam", "hate")
    now = time.time()
    monkeypatch.setattr(flags.time, "time", lambda: now + 31 * DAY)
    assert notes.add("selam", "hate") == 1  # the first was a month ago
    assert sqlite3.connect(file).execute("select count(*) from times").fetchone() == (1,)
    assert notes.add("selam", "fraud") == 2 and Flags(file, 2, 30).flagged()[0]["kinds"] == {"hate": 1, "fraud": 1}  # read without the key
    assert file.stat().st_mode & 0o077 == 0
    monkeypatch.setattr("sys.argv", ["flags", str(file), "--after", "2"])
    flags.main()
    assert f"{notes.code('selam')}: 2 times" in capsys.readouterr().out
    monkeypatch.setattr("sys.argv", ["flags", str(file), "--seen", notes.code("selam")])
    flags.main()
    assert not notes.flagged()


def test_the_file_holds_a_code_and_never_the_customer(tmp_path):
    file, key = tmp_path / "misuse.db", tmp_path / "misuse.key"
    old = sqlite3.connect(file)
    old.execute("create table misuse (customer text, at integer, kind text, chat text)")
    old.execute("insert into misuse values ('selam-0042', 1, 'hate', 'a1')")
    old.commit()
    old.close()
    notes = Flags(file, 1, 30, read_key(key))
    notes.add("selam-0042", "hate")
    assert b"selam" not in file.read_bytes() and key.stat().st_mode & 0o077 == 0
    assert read_key(key) == read_key(key) and notes.code("selam-0042") != Flags(None, key=b"another").code("selam-0042")
    with pytest.raises(ValueError):
        Flags(None).add("selam-0042", "hate")


def test_one_person_with_the_key_looks_up_a_noted_customer_and_it_is_written_down(tmp_path, monkeypatch, capsys):
    file, key, ids = tmp_path / "misuse.db", tmp_path / "misuse.key", tmp_path / "ids.txt"
    ids.write_text("abebe\nselam\n")
    notes = Flags(file, 2, 30, read_key(key))
    for who in ("selam", "selam", "abebe"):
        notes.add(who, "hate")
    ask = ["flags", str(file), "--after", "2", "--customers", str(ids), "--key", str(key), "--by", "Hana", "--who"]
    for refused in (ask + [notes.code("selam")], ask + [notes.code("abebe"), "--reason", "curious"]):  # no reason; no note
        monkeypatch.setattr("sys.argv", refused)
        with pytest.raises(SystemExit):
            flags.main()
    assert not notes.lookups() and "selam" not in capsys.readouterr().out
    monkeypatch.setattr("sys.argv", ask + [notes.code("selam"), "--reason", "a threat"])
    flags.main()
    assert capsys.readouterr().out.strip() == "selam"
    assert [line[1:] for line in notes.lookups()] == [(notes.code("selam"), "Hana", "a threat")]
