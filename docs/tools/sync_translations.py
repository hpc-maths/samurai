#!/usr/bin/env python3
# Copyright 2018-2027 the samurai's authors
# SPDX-License-Identifier:  BSD-3-Clause

"""Keep the English (docs/source) and the French (docs/fr) documentation in step.

Commands:

    check               offline: report what a sync would do, conflicts and broken
                        translations; fails if anything is left
    sync                translate what changed on either side since the last sync
    add PAGE...         translate an English page that has no translation yet
                        (--all: every such page); with --from fr, translate a
                        new French page into English
    record PAGE...      accept both versions of a page as they are, after a person
                        edited both sides or fixed a translation by hand; a page
                        whose two versions were deleted leaves the lock

Run it from anywhere, on a workstation: it needs the samurai-doc environment, and
the ``claude`` command (or the ``anthropic`` package) to translate. See "Translate the documentation"
in docs/CONTRIBUTING.md.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from doc_i18n.markdown import Page, parse, render  # noqa: E402
from doc_i18n.sync import (  # noqa: E402
    Tree,
    apply_plan,
    check_pair,
    describe,
    pairs_of,
    plan_page,
    read_lock,
    translated_pages,
    write_lock,
)
from doc_i18n.translator import DEFAULT_MODEL, Job, TranslationError, Translator  # noqa: E402


def _missing(tree: Tree, page: str) -> str | None:
    """Return what is wrong with a page of the lock whose files are not both there."""
    english = tree.path(tree.source_lang, page).exists()
    translated = tree.path(tree.target, page).exists()
    if english and translated:
        return None
    if not english and not translated:
        return f"{page}: both versions were deleted; run record {page} to drop it from the lock"
    gone = "English" if not english else "French"
    return (
        f"{page}: the {gone} page is missing; restore it, or delete the other one as well"
        f" and run record {page}"
    )


def _status(tree: Tree, lock: dict) -> tuple[list[str], list[str]]:
    """Return the pending changes and the problems of the whole tree."""
    pending, problems = [], []
    for page in translated_pages(tree):
        if page not in lock:
            problems.append(f"{page}: a French page that the lock does not know; run add or record")
    for page in sorted(lock):
        if missing := _missing(tree, page):
            problems.append(missing)
            continue
        plan = plan_page(tree, page, lock[page])
        if plan.changes:
            pending += describe(plan)
        else:
            problems += check_pair(tree, page)
    return pending, problems


def cmd_check(tree: Tree, args) -> int:
    """Report what is out of step, without translating anything."""
    lock = read_lock(tree)
    pending, problems = _status(tree, lock)
    for line in pending + problems:
        print(line)
    if pending:
        print("\nThe two languages are out of step: run docs/tools/sync_translations.py sync.")
    if not pending and not problems:
        print(f"{len(lock)} translated pages in step.")
    return 1 if pending or problems else 0


def cmd_sync(tree: Tree, args) -> int:
    """Translate the changes of every translated page."""
    lock = read_lock(tree)
    translator = Translator(args.backend, tree.glossary, args.model)
    status = 0
    for page in sorted(lock):
        if args.pages and page not in args.pages:
            continue
        if missing := _missing(tree, page):
            print(missing)
            status = 1
            continue
        plan = plan_page(tree, page, lock[page])
        if not plan.changes:
            continue
        for line in describe(plan):
            print(line)
        if plan.conflicts() and args.prefer is None:
            print(f"{page}: left as is; edit one side back, or rerun with --prefer en|fr")
            status = 1
            continue
        if args.dry_run:
            continue
        try:
            lock[page] = apply_plan(tree, plan, translator, args.prefer)
        except TranslationError as error:
            print(f"{page}: not written, {error}")
            status = 1
            continue
        problems = check_pair(tree, page)
        for problem in problems:
            print(problem)
        status = status or bool(problems)
        write_lock(tree, lock)  # after every page: an interrupted sync keeps its work
    return status


def _translate_page(translator: Translator, source: Page, origin: str, other: str) -> Page:
    """Return the translation of a whole page; its verbatim blocks are copied."""
    prose = [b for b in source.blocks if not b.verbatim]
    (texts,) = translator.translate(
        render(source), [Job([b.text for b in prose], [])], origin, other
    )
    it = iter(texts)
    return Page(
        source.prefix,
        [b if b.verbatim else type(b)(next(it), b.sep, False) for b in source.blocks],
    )


def cmd_add(tree: Tree, args) -> int:
    """Translate whole pages that have no counterpart yet, several at a time."""
    lock = read_lock(tree)
    translator = Translator(args.backend, tree.glossary, args.model)
    origin = args.origin
    other = tree.target if origin == tree.source_lang else tree.source_lang
    pages = list(args.pages)
    if args.all:
        root = tree.path(origin, "")
        pages += [
            p.relative_to(root).as_posix()
            for p in sorted(root.rglob("*.md"))
            if "_ext" not in p.relative_to(root).parts
            and not tree.path(other, p.relative_to(root).as_posix()).exists()
        ]
    sources = {}
    for page in pages:
        if page in lock:
            print(f"{page}: already translated")
            return 1
        source_path = tree.path(origin, page)
        if not source_path.is_file():
            print(f"{page}: {source_path} is not a page")
            return 1
        if tree.path(other, page).exists():
            print(
                f"{page}: {tree.path(other, page)} already exists; to keep it as the translation,"
                f" run record {page}"
            )
            return 1
        sources[page] = parse(source_path.read_text(encoding="utf-8"))

    status = 0
    # The requests run in parallel; the pages and the lock are written here, one
    # page at a time, as each translation arrives.
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {
            pool.submit(_translate_page, translator, source, origin, other): page
            for page, source in sources.items()
        }
        for future in as_completed(futures):
            page = futures[future]
            try:
                translation = future.result()
            except TranslationError as error:
                print(f"{page}: not written, {error}")
                status = 1
                continue
            target_path = tree.path(other, page)
            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_text(render(translation), encoding="utf-8")
            both = {origin: sources[page], other: translation}
            lock[page] = pairs_of(both[tree.source_lang], both[tree.target])
            write_lock(tree, lock)
            for problem in check_pair(tree, page):
                print(problem)
                status = 1
            print(f"{page}: translated from {origin} into {other}", flush=True)
    return status


def cmd_record(tree: Tree, args) -> int:
    """Accept pages as in step, after a check of their structure.

    A page whose two versions were deleted leaves the lock.
    """
    lock = read_lock(tree)
    status = 0
    for page in args.pages:
        english = tree.path(tree.source_lang, page).exists()
        translated = tree.path(tree.target, page).exists()
        if not english and not translated:
            if lock.pop(page, None) is not None:
                print(f"{page}: dropped from the lock")
            else:
                print(f"{page}: no such page")
                status = 1
            continue
        if not (english and translated):
            print(_missing(tree, page))
            status = 1
            continue
        problems = check_pair(tree, page)
        if problems:
            for problem in problems:
                print(problem)
            status = 1
            continue
        lock[page] = pairs_of(
            parse(tree.path(tree.source_lang, page).read_text(encoding="utf-8")),
            parse(tree.path(tree.target, page).read_text(encoding="utf-8")),
        )
        print(f"{page}: recorded as in step")
    write_lock(tree, lock)
    return status


def main(argv=None) -> int:
    """Run one command of the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--lang", default="fr", help="the translated language (default: fr)")
    commands = parser.add_subparsers(dest="command", required=True)

    def translating(sub):
        sub.add_argument(
            "--backend",
            choices=["anthropic", "claude-cli", "identity"],
            default="claude-cli",
            help="claude-cli: the claude command, signed in to Claude Code; "
            "anthropic: the Claude API, with ANTHROPIC_API_KEY",
        )
        sub.add_argument("--model", default=DEFAULT_MODEL)

    commands.add_parser("check").set_defaults(run=cmd_check)
    sync = commands.add_parser("sync")
    translating(sync)
    sync.add_argument("pages", nargs="*", help="only these pages (paths under docs/source)")
    sync.add_argument("--dry-run", action="store_true", help="print the plan, translate nothing")
    sync.add_argument("--prefer", choices=["en", "fr"], help="the side that wins a conflict")
    sync.set_defaults(run=cmd_sync)
    add = commands.add_parser("add")
    translating(add)
    add.add_argument("pages", nargs="*")
    add.add_argument("--all", action="store_true", help="every page without a translation")
    add.add_argument("--jobs", type=int, default=1, help="pages translated at the same time")
    add.add_argument("--from", dest="origin", choices=["en", "fr"], default="en")
    add.set_defaults(run=cmd_add)
    record = commands.add_parser("record")
    record.add_argument("pages", nargs="+")
    record.set_defaults(run=cmd_record)

    args = parser.parse_args(argv)
    return args.run(Tree(target=args.lang), args)


if __name__ == "__main__":
    sys.exit(main())
