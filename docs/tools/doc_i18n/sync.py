# Copyright 2018-2027 the samurai's authors
# SPDX-License-Identifier:  BSD-3-Clause

"""Keep the English and the French documentation in step, in both directions.

Layout:

- ``docs/source``: the English pages, with the Sphinx configuration.
- ``docs/fr``: the French pages, at the same paths, only for the pages that are
  translated, and the configuration of the French site. A page that is not
  translated yet shows in English on the French site.
- ``docs/i18n/fr.lock.json``: for every translated page, the fingerprints of its
  blocks, English and French, as they were when the two last agreed.

A sync compares each translated page with the lock. The blocks changed on one
side only are translated to the other side; the blocks changed on both sides are a
conflict, which is reported and left to a person. Nothing is written for a page
unless all of its translations passed their checks.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

from .invariants import compare, page_definitions
from .markdown import Block, Page, parse, render
from .translator import Job, Translator

DOCS = Path(__file__).resolve().parents[2]
SOURCE = DOCS / "source"
LOCK_VERSION = 1


@dataclass
class Tree:
    """The two trees of one translation, and its lock."""

    target: str = "fr"
    source_lang: str = "en"
    source: Path = SOURCE
    docs: Path = DOCS

    @property
    def translated(self) -> Path:
        return self.docs / self.target

    @property
    def lock_path(self) -> Path:
        return self.docs / "i18n" / f"{self.target}.lock.json"

    @property
    def glossary(self) -> Path:
        return self.docs / "i18n" / "glossary.toml"

    def path(self, lang: str, page: str) -> Path:
        return (self.source if lang == self.source_lang else self.translated) / page


# -- Lock --------------------------------------------------------------------


def read_lock(tree: Tree) -> dict[str, list[list[str]]]:
    """Return the lock pairs of each translated page, empty without a lock file."""
    if not tree.lock_path.exists():
        return {}
    data = json.loads(tree.lock_path.read_text(encoding="utf-8"))
    if data.get("version") != LOCK_VERSION:
        raise SystemExit(f"{tree.lock_path}: unknown lock version {data.get('version')}")
    return data["pages"]


def write_lock(tree: Tree, pages: dict[str, list[list[str]]]) -> None:
    """Write one pair per line, so that a change of one block is a one-line diff."""
    lines = [
        "{",
        f'  "version": {LOCK_VERSION},',
        f'  "languages": ["{tree.source_lang}", "{tree.target}"],',
        '  "pages": {',
    ]
    names = sorted(pages)
    for n, name in enumerate(names):
        lines.append(f"    {json.dumps(name)}: [")
        pairs = pages[name]
        for k, pair in enumerate(pairs):
            lines.append(f"      {json.dumps(pair)}" + ("," if k + 1 < len(pairs) else ""))
        lines.append("    ]" + ("," if n + 1 < len(names) else ""))
    lines += ["  }", "}", ""]
    tree.lock_path.parent.mkdir(parents=True, exist_ok=True)
    tree.lock_path.write_text("\n".join(lines), encoding="utf-8")


def pairs_of(source: Page, translation: Page) -> list[list[str]]:
    """Return the lock pairs of a page and its translation, block by block."""
    return [[a.digest, b.digest] for a, b in zip(source.blocks, translation.blocks)]


def translated_pages(tree: Tree) -> list[str]:
    """Return the pages that have a translation, as paths relative to docs/source."""
    return sorted(p.relative_to(tree.translated).as_posix() for p in tree.translated.rglob("*.md"))


# -- Merge -------------------------------------------------------------------


@dataclass
class Hunk:
    """On side ``lang``, the lock blocks ``[i1, i2)`` became the blocks ``[j1, j2)``."""

    lang: str
    i1: int
    i2: int
    j1: int
    j2: int


def changes(lang: str, page: Page, locked: list[str]) -> list[Hunk]:
    """Return the hunks of one language since the lock."""
    current = [b.digest for b in page.blocks]
    matcher = SequenceMatcher(a=locked, b=current, autojunk=False)
    return [Hunk(lang, *op[1:]) for op in matcher.get_opcodes() if op[0] != "equal"]


def _overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    """Whether two changed lock ranges touch the same blocks.

    Two insertions at the same place overlap: nothing says which goes first.
    """
    if a[0] == a[1] and b[0] == b[1]:
        return a[0] == b[0]
    if a[0] == a[1]:
        return b[0] < a[0] < b[1]
    if b[0] == b[1]:
        return a[0] < b[0] < a[1]
    return a[0] < b[1] and b[0] < a[1]


@dataclass
class Change:
    """The lock range ``[i1, i2)``, changed by ``hunks`` of one language, or of two
    (a conflict)."""

    i1: int
    i2: int
    hunks: list[Hunk]

    @property
    def langs(self) -> set[str]:
        return {h.lang for h in self.hunks}

    def length(self, lang: str) -> int:
        """How many current blocks of ``lang`` the range covers."""
        return (
            self.i2
            - self.i1
            + sum((h.j2 - h.j1) - (h.i2 - h.i1) for h in self.hunks if h.lang == lang)
        )


def merge(hunks: list[Hunk]) -> list[Change]:
    """Group the hunks of both languages where they overlap, in page order."""
    hunks = sorted(hunks, key=lambda h: (h.i1, h.i2 != h.i1, h.i2))
    merged: list[Change] = []
    for hunk in hunks:
        if merged and _overlap((merged[-1].i1, merged[-1].i2), (hunk.i1, hunk.i2)):
            last = merged[-1]
            last.i1, last.i2 = min(last.i1, hunk.i1), max(last.i2, hunk.i2)
            last.hunks.append(hunk)
        else:
            merged.append(Change(hunk.i1, hunk.i2, [hunk]))
    return merged


@dataclass
class Plan:
    """What a sync does to one page."""

    page: str
    langs: tuple[str, str]
    pages: dict[str, Page]
    lock_length: int
    changes: list[Change]

    def conflicts(self) -> list[Change]:
        """Return the changes made in both languages."""
        return [c for c in self.changes if len(c.langs) == 2]

    def segments(self):
        """Walk the page: yield ``(change or None, {lang: (j1, j2)})`` for every
        unchanged run (``None``) and every change, with the current blocks each
        covers in both languages."""
        cursor = {lang: 0 for lang in self.langs}
        k = 0

        def advance(lengths):
            ranges = {lang: (cursor[lang], cursor[lang] + n) for lang, n in lengths.items()}
            for lang, n in lengths.items():
                cursor[lang] += n
            return ranges

        for change in self.changes:
            if change.i1 > k:
                yield None, advance({lang: change.i1 - k for lang in self.langs})
            yield change, advance({lang: change.length(lang) for lang in self.langs})
            k = change.i2
        if self.lock_length > k:
            yield None, advance({lang: self.lock_length - k for lang in self.langs})
        for lang in self.langs:
            assert cursor[lang] == len(self.pages[lang].blocks), (self.page, lang)


def plan_page(tree: Tree, page: str, lock_pairs: list[list[str]]) -> Plan:
    """Compare both versions of a page with the lock."""
    langs = (tree.source_lang, tree.target)
    pages = {lang: parse(tree.path(lang, page).read_text(encoding="utf-8")) for lang in langs}
    hunks = changes(langs[0], pages[langs[0]], [p[0] for p in lock_pairs])
    hunks += changes(langs[1], pages[langs[1]], [p[1] for p in lock_pairs])
    return Plan(page, langs, pages, len(lock_pairs), merge(hunks))


@dataclass
class Replacement:
    """A change of a page: its blocks in the language it was made in, and what
    replaces the matching blocks of the other language."""

    origin: str
    other: str
    source: list[Block]
    prose: list[int]  # the indices in ``source`` of the blocks to translate
    job: Job
    result: list[Block] = field(default_factory=list)

    def __post_init__(self):
        # Until translated, the other language gets a copy: right for the
        # verbatim blocks, and the whole result of a change without prose.
        self.result = [Block(b.text, b.sep, b.verbatim) for b in self.source]

    def translate(self, texts: list[str]) -> None:
        """Put the translations of the prose blocks in the result."""
        for i, text in zip(self.prose, texts, strict=True):
            self.result[i] = Block(text, self.source[i].sep, False)


def apply_plan(
    tree: Tree, plan: Plan, translator: Translator, prefer: str | None = None
) -> list[list[str]]:
    """Translate the changes of a page, write both versions, return the new lock pairs.

    A change made in both languages is a conflict: ``prefer`` names the language
    that wins it, and the other one is translated again from it.
    """
    if plan.conflicts() and prefer is None:
        raise ValueError(f"{plan.page} has conflicts")
    segments = list(plan.segments())
    replacements: dict[int, Replacement] = {}
    for n, (change, ranges) in enumerate(segments):
        if change is None:
            continue
        origin = prefer if len(change.langs) == 2 else next(iter(change.langs))
        other = plan.langs[1] if origin == plan.langs[0] else plan.langs[0]
        source = plan.pages[origin].blocks[slice(*ranges[origin])]
        previous = plan.pages[other].blocks[slice(*ranges[other])]
        prose = [i for i, b in enumerate(source) if not b.verbatim]
        job = Job([source[i].text for i in prose], [b.text for b in previous if not b.verbatim])
        replacements[n] = Replacement(origin, other, source, prose, job)

    # A change without prose (code, deletions) is copied without a request.
    for origin in plan.langs:
        todo = [r for r in replacements.values() if r.origin == origin and r.job.sources]
        if not todo:
            continue
        results = translator.translate(
            render(plan.pages[origin]), [r.job for r in todo], origin, todo[0].other
        )
        for replacement, texts in zip(todo, results):
            replacement.translate(texts)

    blocks: dict[str, list[Block]] = {lang: [] for lang in plan.langs}
    for n, (change, ranges) in enumerate(segments):
        if change is None:
            for lang in plan.langs:
                blocks[lang] += plan.pages[lang].blocks[slice(*ranges[lang])]
            continue
        replacement = replacements[n]
        blocks[replacement.origin] += replacement.source
        blocks[replacement.other] += replacement.result

    _align_separators(blocks[plan.langs[0]], blocks[plan.langs[1]], plan)
    result = {lang: Page(plan.pages[lang].prefix, blocks[lang]) for lang in plan.langs}
    for lang in plan.langs:
        _write(tree.path(lang, plan.page), render(result[lang]))
    return pairs_of(result[plan.langs[0]], result[plan.langs[1]])


def _align_separators(first: list[Block], second: list[Block], plan: Plan) -> None:
    """Give paired blocks the same blank lines, and each page its old ending.

    A block that moved, such as the old last block of a page now followed by a
    new one, keeps the separator of its old place: the separator of its partner,
    written by a person in the other language, is the right one.
    """
    for k, (a, b) in enumerate(zip(first, second)):
        sep = max(a.sep, b.sep, key=lambda s: s.count("\n"))
        first[k] = Block(a.text, sep, a.verbatim)
        second[k] = Block(b.text, sep, b.verbatim)
    for blocks, lang in ((first, plan.langs[0]), (second, plan.langs[1])):
        old = plan.pages[lang].blocks
        if blocks and old:
            last = blocks[-1]
            blocks[-1] = Block(last.text, old[-1].sep, last.verbatim)


def _write(path: Path, text: str) -> None:
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")


# -- Checks ------------------------------------------------------------------


def check_pair(tree: Tree, page: str) -> list[str]:
    """Return the structural problems between a page and its translation, offline."""
    source = parse(tree.path(tree.source_lang, page).read_text(encoding="utf-8"))
    translation = parse(tree.path(tree.target, page).read_text(encoding="utf-8"))
    definitions = page_definitions(render(source))
    if len(source.blocks) != len(translation.blocks):
        return [
            f"{page}: {len(source.blocks)} blocks in {tree.source_lang}, {len(translation.blocks)} in {tree.target}"
        ]
    problems = []
    for k, (a, b) in enumerate(zip(source.blocks, translation.blocks)):
        if a.verbatim != b.verbatim or (a.verbatim and a.text != b.text):
            problems.append(f"{page}, block {k + 1}: the verbatim block differs")
        for problem in compare(a.text, b.text, definitions):
            first = a.text.splitlines()[0][:60] if a.text else ""
            problems.append(f"{page}, block {k + 1} ({first!r}): {problem}")
    return problems


def _blocks(lang: str, first: int, end: int) -> str:
    if end == first:
        return f"no {lang} block"
    return f"{lang} block {first + 1}" if end == first + 1 else f"{lang} blocks {first + 1}-{end}"


def describe(plan: Plan) -> list[str]:
    """Return one line per change of a page, for the report of check and sync."""
    lines = []
    for change, ranges in plan.segments():
        if change is None:
            continue
        where = ", ".join(_blocks(lang, a, b) for lang, (a, b) in ranges.items())
        if len(change.langs) == 2:
            lines.append(f"{plan.page}: conflict, both languages changed ({where})")
        else:
            (lang,) = change.langs
            lines.append(f"{plan.page}: changed in {lang} ({where})")
    return lines
