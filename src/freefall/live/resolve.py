"""Resolve a spoken target ("the search field", "the second result") to a point.

Order, cheapest first:
1. the accessibility tree from the client (zero model cost, a few ms);
2. a grounding model on the newest frame (configurable: Gemini computer use,
   any vision model through a provider spec, or a local MLX/LM Studio server
   through `openai-compatible:` / `lmstudio:`).

The live model never sends raw coordinates it is unsure of: it names the
target and this module finds it.
"""

from __future__ import annotations

import asyncio
import re
import time
import unicodedata
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from ..commands import POINTER, Command, parse_line
from ..elements import ElementStore, ElementTable
from ..providers.base import Message
from ..types import Frame

TEXT_ROLES = {"AXTextField", "AXTextArea", "AXSearchField", "AXComboBox"}
BUTTON_ROLES = {
    "AXButton",
    "AXMenuButton",
    "AXPopUpButton",
    "AXLink",
    "AXCheckBox",
    "AXRadioButton",
    "AXTab",
    "AXMenuItem",
}
ROW_ROLES = {"AXRow", "AXCell"}
TAB_ROLES = {"AXTab", "AXRadioButton"}
# Keys are normalized like `words` does: lower case, no accents, no plural s.
ROLE_WORDS: dict[str, set[str]] = {
    **dict.fromkeys(
        ("field", "box", "input", "textbox", "searchbox", "bar", "feld", "textfeld", "eingabefeld", "leiste"),
        TEXT_ROLES,
    ),
    **dict.fromkeys(("button", "knopf", "schaltflache", "taste"), BUTTON_ROLES),
    **dict.fromkeys(("link", "verknupfung"), {"AXLink"}),
    **dict.fromkeys(("checkbox", "kastchen", "kontrollkastchen"), {"AXCheckBox"}),
    **dict.fromkeys(("tab", "reiter", "registerkarte"), TAB_ROLES),
    **dict.fromkeys(("menu",), {"AXMenuItem", "AXMenuButton", "AXPopUpButton", "AXMenuBarItem"}),
    **dict.fromkeys(("row", "zeile"), ROW_ROLES),
}
# Words for one entry of a list. They name a row unless the target also names
# another kind of element ("email field").
ROW_WORDS = {"email", "mail", "message", "nachricht"}
# German compounds -> what they say separately.
COMPOUNDS = {
    "suchfeld": ["suche", "feld"],
    "suchleiste": ["suche", "leiste"],
    "adressleiste": ["adresse", "leiste"],
    "adresszeile": ["adresse", "feld"],
}
ORDINALS = {
    "first": 1,
    "1st": 1,
    "second": 2,
    "2nd": 2,
    "third": 3,
    "3rd": 3,
    "fourth": 4,
    "4th": 4,
    "fifth": 5,
    "5th": 5,
    "sixth": 6,
    "6th": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "last": -1,
    "newest": 1,
    "latest": 1,
    **{
        stem + end: n
        for stem, n in (
            ("erste", 1),
            ("oberste", 1),
            ("neueste", 1),
            ("neuste", 1),
            ("zweite", 2),
            ("dritte", 3),
            ("vierte", 4),
            ("funfte", 5),
            ("letzte", -1),
        )
        for end in ("", "n", "r")
    },
}
STOP = {
    "the",
    "a",
    "an",
    "on",
    "in",
    "of",
    "to",
    "at",
    "for",
    "please",
    "that",
    "this",
    "it",
    "one",
    "item",
    "element",
    "named",
    "called",
    "labeled",
    "with",
    "list",
    "page",
    "screen",
    "window",
    "click",
    "open",
    "press",
    "tap",
    "from",
    "by",
    "about",
    "titled",
    "subject",
    "sender",
    "der",
    "die",
    "das",
    "den",
    "dem",
    "des",
    "ein",
    "eine",
    "einen",
    "einer",
    "im",
    "auf",
    "am",
    "von",
    "vom",
    "mit",
    "zu",
    "zum",
    "zur",
    "fur",
    "und",
    "bitte",
    "offne",
    "offnen",
    "klick",
    "klicke",
    "liste",
    "seite",
    "fenster",
    "bildschirm",
    "betreff",
    "absender",
    "namen",
}
# Where a row is, not what it says: "the first email in Gmail".
PLACES = {"gmail", "outlook", "chrome", "browser", "safari", "inbox", "posteingang"}
INTERACTIVE = (
    TEXT_ROLES | BUTTON_ROLES | {"AXCell", "AXRow", "AXMenuBarItem", "AXDisclosureTriangle", "AXImage", "AXStaticText"}
)


def words(text: str) -> list[str]:
    """Lower-case words without accents ("Öffnen" -> "offnen") or a plural s."""
    plain = unicodedata.normalize("NFKD", text.casefold())
    plain = "".join(ch for ch in plain if not unicodedata.combining(ch))
    out = []
    for w in re.findall(r"[^\W_]+", re.sub(r"\be-mail", "email", plain)):
        out.append(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w)
    return out


# The user, the model and the app may each use English or German.
_SAME: dict[str, frozenset[str]] = {}
for _group in (
    "search suche suchen durchsuchen",
    "inbox posteingang",
    "compose schreiben verfassen",
    "send senden absenden",
    "sent gesendet",
    "draft entwurf entwurfe",
    "settings einstellung einstellungen",
    "close schliessen",
    "back zuruck",
    "save speichern",
    "delete loschen",
    "reply antworten",
    "new neu neue neuer neues",
    "next weiter nachste",
    "cancel abbrechen",
    "login anmelden",
    "download herunterladen",
    "email mail message nachricht nachrichten",
    "file datei dateien",
    "address adresse",
    "share teilen freigeben",
    "attachment anhang anhange",
):
    _set = frozenset(words(_group))
    for _w in _set:
        _SAME[_w] = _set


def same_word(w: str, have: set[str]) -> bool:
    """Is `w`, a longer or shorter form of it, or its translation in `have`?"""
    for v in _SAME.get(w, (w,)):
        if v in have or (len(v) > 2 and any(len(x) > 2 and (x.startswith(v) or v.startswith(x)) for x in have)):
            return True
    return False


def is_address_bar(c: dict) -> bool:
    cw = set(words(candidate_text(c)))
    return (
        c.get("role") in TEXT_ROLES
        and any(x.startswith("adres") or x.startswith("addres") for x in cw)
        and any(x.startswith("such") or x.startswith("search") for x in cw)
    )


@dataclass
class Found:
    x: int
    y: int
    label: str
    via: str  # "ax" | "grounder:<name>"
    ms: float
    score: float = 1.0
    role: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"x": self.x, "y": self.y, "label": self.label, "via": self.via, "ms": round(self.ms, 1)}


def candidate_text(c: dict) -> str:
    return " ".join(str(c.get(k) or "") for k in ("title", "label", "placeholder", "id", "value"))


def describe(c: dict) -> str:
    name = next((c[k] for k in ("title", "label", "placeholder", "id") if c.get(k)), "")
    return f"{c.get('role', '')} '{name}'".strip()


def score_candidate(target_words: list[str], roles: set[str] | None, c: dict) -> float:
    cw = set(words(candidate_text(c)))
    if not target_words:
        s = 0.6 if roles else 0.0
    else:
        hit = sum(1 for w in target_words if same_word(w, cw))
        s = hit / len(target_words)
    role = c.get("role", "")
    if roles:
        s = s + 0.3 if role in roles else s * 0.5
    if role == "AXStaticText":
        s *= 0.8
    elif role not in INTERACTIVE:
        s *= 0.6
    if c.get("w", 1) <= 0 or c.get("h", 1) <= 0:
        s = 0.0
    s = min(s, 1.0)
    if role in TAB_ROLES and not (roles and role in roles):
        # A tab is named after its page, so it half matches everything on it
        # ("first email in Gmail"). Without the word "tab" only a full match
        # counts, and an element of the page wins over it.
        s = 0.9 if target_words and s >= 1.0 else 0.0
    elif is_address_bar(c) and not any(w.startswith(("adres", "addres", "url")) for w in target_words):
        s *= 0.7  # "search field" means the page's own field when there is one
    return s


def match_ax(target: str, candidates: list[dict], threshold: float = 0.6) -> tuple[dict, float] | None:
    """Best AX candidate for a description, with ordinals ("second result")."""
    toks = [p for t in words(target) for p in COMPOUNDS.get(t, [t])]
    ordinal = next((ORDINALS[t] for t in toks if t in ORDINALS), None)
    roles: set[str] | None = None
    for t in toks:
        if t in ROLE_WORDS:
            roles = (roles or set()) | ROLE_WORDS[t]
    content = [t for t in toks if t not in STOP and t not in ORDINALS and t not in ROLE_WORDS]
    if any(t in ROW_WORDS for t in content) and roles is None and (ordinal is not None or len(content) > 1):
        present = {c.get("role") for c in candidates}
        roles = {"AXRow"} if "AXRow" in present else {"AXCell"}
        content = [t for t in content if t not in ROW_WORDS and t not in PLACES]
        if not content and ordinal is None:
            return None  # "the email in Gmail": which one?
    scored = [(score_candidate(content, roles, c), c) for c in candidates]
    scored = [(s, c) for s, c in scored if s > 0]
    if not scored:
        return None
    best = max(s for s, _ in scored)
    if best < threshold:
        return None
    if ordinal is None:
        # Equal matches: what sits in an open menu, popover, sheet or dialog
        # wins (it is on top; the one behind may be covered), then the higher.
        s, c = max(scored, key=lambda sc: (sc[0], bool(sc[1].get("layer")), -sc[1].get("y", 0)))
        return c, s
    # Ordinals: among good matches, keep the most common role (rows of
    # results rather than the heading that also says "results"), then count
    # in reading order.
    group = [(s, c) for s, c in scored if s >= best - 0.15]
    counts: dict[str, int] = {}
    for _, c in group:
        counts[c.get("role", "")] = counts.get(c.get("role", ""), 0) + 1
    role = max(counts, key=lambda r: (counts[r], r in INTERACTIVE and r != "AXStaticText"))
    group = sorted(
        (c for _, c in group if c.get("role", "") == role), key=lambda c: (round(c.get("y", 0) / 8), c.get("x", 0))
    )
    if not group:
        return None
    i = len(group) - 1 if ordinal == -1 else ordinal - 1
    if i >= len(group):
        return None
    return group[i], best


class ProviderGrounder:
    """Ask a vision model for one `click X Y` line on the newest frame.

    Works with `gemini-computer-use:<model>` (native computer-use actions on
    a 0-999 grid, mapped back to frame pixels by the adapter), any provider
    that takes images, and local servers (MLX via `mlx_vlm.server` or LM
    Studio) through `openai-compatible:` / `lmstudio:` specs.
    """

    def __init__(self, spec: str, config):
        from ..providers import get_provider

        self.spec = spec
        self.provider = get_provider(spec, config)
        self.name = spec
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    async def locate(self, target: str, frame: Frame) -> tuple[int, int] | None:
        from ..commands import GRID, NORM1000, coordinate_space, grid_to_frame

        grid = coordinate_space(self.provider) == NORM1000  # e.g. Gemini models point on a 0-1000 grid
        units = (
            f"on a 0-{GRID} grid (0 0 top-left, {GRID} {GRID} bottom-right)"
            if grid
            else f"in screenshot pixels (the screenshot is {frame.width}x{frame.height})"
        )
        prompt = (
            f"Click the center of: {target}.\n"
            f'Reply with exactly one line `click X Y` {units}, or `say "not found"` if it is not visible.'
        )
        msgs = [
            Message("system", "You are a GUI grounding model. Output one command line only."),
            Message("user", prompt),
        ]
        text = ""
        self.calls += 1
        async for chunk in self.provider.stream(msgs, images=[frame], max_tokens=200):
            text += chunk
        t = getattr(self.provider, "timing", None)
        self.input_tokens += getattr(t, "input_tokens", 0) or 0
        self.output_tokens += getattr(t, "output_tokens", 0) or 0
        for line in text.splitlines():
            if grid:
                p = parse_line(line, width=GRID + 1, height=GRID + 1)
                p = grid_to_frame(p, frame.width, frame.height) if isinstance(p, Command) else p
            else:
                p = parse_line(line, width=frame.width, height=frame.height)
            if isinstance(p, Command) and p.verb in POINTER and "x" in p.args:
                return int(p.args["x"]), int(p.args["y"])
        return None


AxQuery = Callable[[], Awaitable[list[dict] | None]]
AX_POLL_S = 0.25


class Resolver:
    """Tiers: AX fuzzy match (free, ms) -> a choice question over the numbered
    AX table (Decisions API, text only) -> pixel grounder on the frame."""

    def __init__(
        self,
        ax_query: AxQuery | None,
        grounder: ProviderGrounder | None,
        frame: Callable[[], Frame | None],
        chooser=None,
        max_choices: int = 40,
        *,
        elements: ElementStore | None = None,
    ):
        self.ax_query = ax_query
        self.elements = elements
        self.grounder = grounder
        self.frame = frame
        self.chooser = chooser  # a Decider; None disables the choice tier
        self.max_choices = max_choices
        self.stats = {"ax": 0, "ax_choice": 0, "grounder": 0, "miss": 0}
        self.last: dict[str, Any] = {}  # how the last target was looked up, for the live log

    def _found(self, c: dict, via: str, t0: float, score: float) -> Found:
        return Found(
            int(c["x"] + c["w"] / 2),
            int(c["y"] + c["h"] / 2),
            describe(c),
            via,
            (time.perf_counter() - t0) * 1000,
            score,
            c.get("role", ""),
        )

    async def _choose(self, target: str, cands: list[dict]) -> dict | None:
        from ..decide.base import Question

        usable = [c for c in cands if c.get("w", 0) > 0 and c.get("h", 0) > 0][: self.max_choices]
        if not usable:
            return None
        # Reading order, numbered, so "second" and "below X" are answerable.
        usable.sort(key=lambda c: (round(c.get("y", 0) / 8), c.get("x", 0)))
        options = [
            f"{i + 1}. {describe(c)}" + (f" = {c['value'][:40]!r}" if c.get("value") else "")
            for i, c in enumerate(usable)
        ]
        options.append("none of these")
        q = Question(
            name="target",
            kind="choice",
            instructions=f"Elements of the app on screen, in reading order (top to bottom). Which one does the user mean by: {target!r}?",
            options=options,
        )
        try:
            async with asyncio.timeout(6):
                answers = await self.chooser.decide([q])
        except Exception:
            return None
        a = answers[0] if answers else None
        if a is None or not a.choice or a.choice == "none of these":
            return None
        p = (a.probabilities or {}).get(a.choice, a.confidence if a.confidence is not None else 1.0)
        if p is not None and p < 0.4:
            return None
        return usable[options.index(a.choice)] if a.choice in options else None

    async def _wait_for_retry(self, target: str, previous: ElementTable | None, delay: float) -> None:
        """A matching push wakes a fresh AX query; never act on the pushed coordinates."""
        if self.elements is None:
            await asyncio.sleep(delay)
            return
        try:
            async with asyncio.timeout(delay):
                while True:
                    previous = await self.elements.next_table(previous)
                    if match_ax(target, list(previous.elements.values())):
                        return
        except TimeoutError:
            pass  # The table can be truncated or the client may not push one.

    async def find(self, target: str, *, wait_s: float = 1.5) -> Found | None:
        """AX first (retrying briefly: the element may be about to appear),
        then the grounder."""
        t0 = time.perf_counter()
        deadline = t0 + wait_s
        cands: list[dict] | None = None
        while self.ax_query is not None:
            # A table can arrive while the client is answering ax.query.
            previous = self.elements.latest if self.elements is not None else None
            cands = await self.ax_query()
            self.last = {
                "target": target,
                "elements": None if cands is None else len(cands),
                "in_lists": sum(1 for c in cands or [] if c.get("role") in ROW_ROLES),
            }
            if cands is None:  # client cannot answer AX queries
                break
            m = match_ax(target, cands)
            if m:
                c, s = m
                self.stats["ax"] += 1
                self.last.update(via="ax", label=describe(c)[:120], score=round(s, 2))
                return self._found(c, "ax", t0, s)
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            await self._wait_for_retry(target, previous, min(AX_POLL_S, remaining))
        if cands and self.chooser is not None:
            c = await self._choose(target, cands)
            if c is not None:
                self.stats["ax_choice"] += 1
                self.last.update(via="ax+choice", label=describe(c)[:120])
                return self._found(c, "ax+choice", t0, 0.8)
        frame = self.frame()
        if self.grounder is not None and frame is not None:
            try:
                async with asyncio.timeout(15):
                    pt = await self.grounder.locate(target, frame)
            except Exception as exc:
                self.last["grounder_error"] = f"{type(exc).__name__}: {exc}"[:200]
                pt = None
            if pt:
                self.last.update(via="picture", x=pt[0], y=pt[1])
                self.stats["grounder"] += 1
                return Found(
                    pt[0], pt[1], target, f"grounder:{self.grounder.name}", (time.perf_counter() - t0) * 1000, 0.7
                )
        self.stats["miss"] += 1
        self.last.update(via="not found", target=target)
        return None
