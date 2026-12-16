"""Target matching on a mail page: English and German, tabs, rows, the live log."""

import asyncio
import json
import os
import stat

from freefall.config import Config
from freefall.live.log import KEEP, open_log
from freefall.live.resolve import Resolver, match_ax, words


def el(role, title, x, y, w=200, h=24, **kw):
    return dict(role=role, title=title, x=x, y=y, w=w, h=h, **kw)


CHROME = [
    el("AXRadioButton", "Inbox (12) - Gmail", 80, 10, id="tab-gmail"),
    el("AXRadioButton", "Quarterly report - Docs", 300, 10, id="tab-docs"),
    el("AXTextField", "Address and search bar", 200, 50, w=600, id="address"),
]
MAIL = CHROME + [
    el("AXTextField", "Search mail", 300, 100, w=500, id="mail-search"),
    el("AXButton", "Compose", 20, 150, w=90, id="compose"),
    el("AXLink", "Sent", 20, 260, w=90, id="sent"),
    el("AXRow", "Anna Example Invoice March 10:12", 220, 200, w=900, id="row-1"),
    el("AXRow", "Ben Sample Meeting notes Tuesday", 220, 240, w=900, id="row-2"),
    el("AXRow", "Travel Desk Your booking is confirmed", 220, 280, w=900, id="row-3"),
]
GERMAN = [
    el("AXRadioButton", "Posteingang (12) - Gmail", 80, 10, id="tab-gmail"),
    el("AXTextField", "Adress- und Suchleiste", 200, 50, w=600, id="address"),
    el("AXTextField", "In E-Mails suchen", 300, 100, w=500, id="mail-search"),
    el("AXButton", "Schreiben", 20, 150, w=90, id="compose"),
    el("AXButton", "Einstellungen", 1100, 100, w=40, id="settings"),
    el("AXRow", "Anna Beispiel Rechnung März", 220, 200, w=900, id="row-1"),
    el("AXRow", "Reisebüro Buchung bestätigt", 220, 240, w=900, id="row-2"),
]


def hit(target, cands):
    return (match_ax(target, cands) or ({},))[0].get("id")


def test_words_keep_umlauts_whole():
    assert words("Öffne die E-Mails für Müller") == ["offne", "die", "email", "fur", "muller"]


def test_a_tab_is_not_half_matched():
    # Chrome before it exposes the page: only tabs and its own toolbar.
    for target in ("first email in Gmail", "email from Anna", "erste E-Mail", "the email in Gmail", "compose button"):
        assert hit(target, CHROME) is None, target
    assert hit("Gmail tab", CHROME) == "tab-gmail"
    assert hit("der Gmail Reiter", CHROME) == "tab-gmail"
    assert hit("Gmail", CHROME) == "tab-gmail"


def test_mail_page_in_english():
    want = {
        "first email": "row-1",
        "second email in Gmail": "row-2",
        "last email": "row-3",
        "email from Ben Sample": "row-2",
        "the email about booking": "row-3",
        "search field": "mail-search",
        "Gmail search bar": "mail-search",
        "address bar": "address",
        "compose button": "compose",
    }
    assert {t: hit(t, MAIL) for t in want} == want


def test_mail_page_in_german_and_across_languages():
    want = {
        "Suchfeld": "mail-search",
        "Gmail Suchfeld": "mail-search",
        "search field": "mail-search",
        "Adressleiste": "address",
        "erste E-Mail": "row-1",
        "die zweite E-Mail im Posteingang": "row-2",
        "letzte Nachricht": "row-2",
        "E-Mail von Anna Beispiel": "row-1",
        "Rechnung März": "row-1",
        "compose button": "compose",
        "Einstellungen": "settings",
        "settings button": "settings",
        "Schaltfläche Schreiben": "compose",
    }
    assert {t: hit(t, GERMAN) for t in want} == want
    assert hit("Suchfeld", MAIL) == "mail-search" and hit("Schreiben Knopf", MAIL) == "compose"


def test_resolver_says_how_it_looked():
    async def run():
        async def query():
            return MAIL

        r = Resolver(query, None, lambda: None)
        assert "Anna Example" in (await r.find("first email")).label
        assert r.last["via"] == "ax" and r.last["elements"] == len(MAIL) and r.last["in_lists"] == 3
        assert await r.find("purple elephant") is None
        assert r.last["via"] == "not found"

    asyncio.run(run())


def test_live_log_is_private_scrubbed_and_bounded(tmp_path):
    for _ in range(KEEP + 3):
        log = open_log(Config(data_dir=str(tmp_path)))
        log.write({"user": "öffne Gmail", "note": "sk-abcdefghijklmnop"})
        log.close()
        log.write({"late": 1})  # ignored after close
    files = list((tmp_path / "live-log").glob("*.jsonl"))
    assert len(files) == KEEP
    if os.name != "nt":  # Windows has no POSIX modes
        assert stat.S_IMODE(log.path.stat().st_mode) == 0o600
        assert stat.S_IMODE(log.dir.stat().st_mode) == 0o700
    rows = [json.loads(line) for line in log.path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1 and rows[0]["user"] == "öffne Gmail" and "sk-abc" not in rows[0]["note"]
    assert open_log(Config(data_dir=str(tmp_path), live_log=False)) is None
