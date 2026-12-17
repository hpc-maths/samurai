#!/usr/bin/env python3
"""Keep the English (docs/source) and the French (docs/fr) documentation in step.

Commands:

    check               offline: report what a sync would do, conflicts and broken
                        translations; fails if anything is left
    sync                translate what changed on either side since the last sync
    add PAGE...         translate an English page that has no translation yet;
                        with --from fr, translate a new French page into English
    record PAGE...      accept both versions of a page as they are, after a person
                        edited both sides or fixed a translation by hand

Run it from anywhere, on a workstation: it needs the samurai-doc environment, and
the ``claude`` command (or the ``anthropic`` package) to translate. See "Translate the documentation"
in docs/CONTRIBUTING.md.
"""

from __future__ import annotations

import argparse
import sys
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


def _status(tree: Tree, lock: dict) -> tuple[list[str], list[str]]:
    """Return the pending changes and the problems of the whole tree."""
    pending, problems = [], []
    pages = translated_pages(tree)
    for page in pages:
        if page not in lock:
            problems.append(f"{page}: a French page that the lock does not know; run add or record")
        elif not tree.path(tree.source_lang, page).exists():
            problems.append(f"{page}: the English page is missing")
    for page in sorted(lock):
        if page not in pages:
            problems.append(f"{page}: in the lock, but the translated page is missing")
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


def cmd_add(tree: Tree, args) -> int:
    """Translate whole pages that have no counterpart yet."""
    lock = read_lock(tree)
    translator = Translator(args.backend, tree.glossary, args.model)
    origin = args.origin
    other = tree.target if origin == tree.source_lang else tree.source_lang
    for page in args.pages:
        if page in lock:
            print(f"{page}: already translated")
            return 1
        source_path = tree.path(origin, page)
        if not source_path.is_file():
            print(f"{page}: {source_path} is not a page")
            return 1
        source = parse(source_path.read_text(encoding="utf-8"))
        prose = [b for b in source.blocks if not b.verbatim]
        try:
            (texts,) = translator.translate(
                render(source), [Job([b.text for b in prose], [])], origin, other
            )
        except TranslationError as error:
            print(f"{page}: not written, {error}")
            return 1
        it = iter(texts)
        translation = Page(
            source.prefix,
            [b if b.verbatim else type(b)(next(it), b.sep, False) for b in source.blocks],
        )
        target_path = tree.path(other, page)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(render(translation), encoding="utf-8")
        pages = {origin: source, other: translation}
        lock[page] = pairs_of(pages[tree.source_lang], pages[tree.target])
        write_lock(tree, lock)
        for problem in check_pair(tree, page):
            print(problem)
        print(f"{page}: translated from {origin} into {other}")
    return 0


def cmd_record(tree: Tree, args) -> int:
    """Accept pages as in step, after a check of their structure."""
    lock = read_lock(tree)
    status = 0
    for page in args.pages:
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
    add.add_argument("pages", nargs="+")
    add.add_argument("--from", dest="origin", choices=["en", "fr"], default="en")
    add.set_defaults(run=cmd_add)
    record = commands.add_parser("record")
    record.add_argument("pages", nargs="+")
    record.set_defaults(run=cmd_record)

    args = parser.parse_args(argv)
    return args.run(Tree(target=args.lang), args)


if __name__ == "__main__":
    sys.exit(main())
