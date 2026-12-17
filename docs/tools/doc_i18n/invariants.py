"""What a translation must leave untouched in a block.

A translated block keeps the code, the math, the link targets, the role targets,
the directive names and options, the substitutions and the heading level of its
source. ``invariants`` lists them; a block and its translation must give the same
list, which catches a translator that edits a formula or drops a reference.
"""

from __future__ import annotations

import re
from collections import Counter

from .markdown import VERBATIM_DIRECTIVES, fence_directive

# Options whose value is prose: they are translated with the rest of the block.
TRANSLATED_OPTIONS = {"alt", "caption"}

FENCE = re.compile(r"^(?P<indent>\s*)(?P<mark>`{3,}|~{3,}|:{3,})(?P<info>.*)$")
OPTION = re.compile(r"^\s*:(?P<key>[\w-]+):(?P<value>.*)$")
ROLE = re.compile(r"\{(?P<name>[^}\s]+)\}(?P<ticks>`+)(?P<content>.+?)(?P=ticks)")
CODE = re.compile(r"(?P<ticks>`+)(?P<content>.+?)(?P=ticks)")
DISPLAY_MATH = re.compile(r"\$\$(?P<content>.+?)\$\$", re.S)
INLINE_MATH = re.compile(r"(?<![\\$])\$(?=\S)(?P<content>[^$\n]+?)(?<=\S)\$(?!\$)")
LINK_TARGET = re.compile(r"\]\((?P<target>[^)\s]*)(?:\s+\"[^\"]*\")?\)")
AUTOLINK = re.compile(r"<(?P<target>https?://[^>\s]+)>")
ATTRIBUTES = re.compile(r"\]\{(?P<attrs>[^}]*)\}")
SUBSTITUTION = re.compile(r"\{\{\s*(?P<name>[^}]+?)\s*\}\}")
HEADING = re.compile(r"^(?P<marks>#{1,6})\s")
EXPLICIT_TARGET = re.compile(r"^(?P<text>.*?)\s*<(?P<target>[^<>]+)>$", re.S)


def _role_target(content: str) -> str:
    """The target of ``{doc}`text <target>```, or the whole content without text."""
    match = EXPLICIT_TARGET.match(content.strip())
    return match.group("target") if match else content.strip()


def _split_fences(text: str, found: Counter) -> str:
    """Record the fences of a block and return its prose, code bodies removed.

    The body of a code fence is recorded whole. A directive fence keeps its body,
    which may hold prose and further fences; its name and options are recorded.
    """
    prose: list[str] = []
    stack: list[tuple[str, str]] = []  # open directive fences: (character, length)
    lines = text.split("\n")
    k = 0
    while k < len(lines):
        line = lines[k]
        match = FENCE.match(line)
        if match is None:
            prose.append(line)
            k += 1
            continue
        mark, info = match.group("mark"), match.group("info").strip()
        if stack and not info and mark[0] == stack[-1][0] and len(mark) >= len(stack[-1][1]):
            stack.pop()
            k += 1
            continue
        name = fence_directive(info)
        if name is None or name in VERBATIM_DIRECTIVES:
            # A code fence or a verbatim directive: everything to its closing fence.
            body = [line]
            k += 1
            while k < len(lines):
                close = FENCE.match(lines[k])
                body.append(lines[k])
                k += 1
                if (
                    close
                    and not close.group("info").strip()
                    and close.group("mark")[0] == mark[0]
                    and len(close.group("mark")) >= len(mark)
                ):
                    break
            found[("code block", "\n".join(body).strip())] += 1
            continue
        found[("directive", name)] += 1
        stack.append((mark[0], mark))
        k += 1
        # The options right after the opening line.
        while k < len(lines) and (option := OPTION.match(lines[k])):
            key = option.group("key")
            if key in TRANSLATED_OPTIONS:
                prose.append(option.group("value"))
            else:
                found[("option", f"{key}: {option.group('value').strip()}")] += 1
            k += 1
        if name == "toctree":
            # Each entry links to a page: the title may change, the page may not.
            while k < len(lines) and not FENCE.match(lines[k]):
                entry = lines[k].strip()
                if entry:
                    found[("toctree entry", _role_target(entry))] += 1
                k += 1
    return "\n".join(prose)


def invariants(text: str) -> Counter:
    """Return the elements of a block that its translation must keep, with their counts."""
    found: Counter = Counter()
    prose = _split_fences(text, found)

    def take(pattern, kind, value):
        nonlocal prose

        def record(match):
            found[(kind, value(match))] += 1
            return " "

        prose = pattern.sub(record, prose)

    take(ROLE, "role", lambda m: f"{{{m.group('name')}}}{_role_target(m.group('content'))}")
    take(CODE, "code", lambda m: m.group("content").strip())
    take(DISPLAY_MATH, "math", lambda m: m.group("content").strip())
    take(INLINE_MATH, "math", lambda m: m.group("content").strip())
    take(LINK_TARGET, "link", lambda m: m.group("target"))
    take(AUTOLINK, "link", lambda m: m.group("target"))
    take(ATTRIBUTES, "attributes", lambda m: m.group("attrs").strip())
    take(SUBSTITUTION, "substitution", lambda m: m.group("name"))
    for line in prose.split("\n"):
        if heading := HEADING.match(line):
            found[("heading", len(heading.group("marks")))] += 1
    return found


def compare(source: str, translation: str) -> list[str]:
    """Return the differences between the invariants of a block and of its translation."""
    expected, actual = invariants(source), invariants(translation)
    problems = []
    for key in sorted(expected.keys() | actual.keys(), key=repr):
        if expected[key] != actual[key]:
            kind, value = key
            problems.append(
                f"{kind} {value!r}: {expected[key]} in the source, {actual[key]} in the translation"
            )
    return problems
