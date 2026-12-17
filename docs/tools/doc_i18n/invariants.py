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

OPTION_KEY = re.compile(r"[\w-]+")
ROLE_NAME = re.compile(r"\{(?P<name>[^{}\s]+)\}$")
INLINE_MATH = re.compile(r"(?<![\\$])\$(?=\S)(?P<content>[^$\n]+?)(?<=\S)\$(?!\$)")
LINK_TARGET = re.compile(r"\]\((?P<target>[^)\s]*)(?:\s+\"[^\"]*\")?\)")
AUTOLINK = re.compile(r"<(?P<target>https?://[^>\s]+)>")
ATTRIBUTES = re.compile(r"\]\{(?P<attrs>[^}]*)\}")
SUBSTITUTION = re.compile(r"\{\{(?P<name>[^}]*)\}\}")
HEADING = re.compile(r"^(?P<marks>#{1,6})\s")


def _role_target(content: str) -> str:
    """Return the target of ``{doc}`text <target>```, or the whole content without text."""
    content = content.strip()
    start = content.rfind("<")
    if content.endswith(">") and start >= 0 and ">" not in content[start + 1 : -1]:
        return content[start + 1 : -1]
    return content


def _fence(line: str) -> tuple[str, str] | None:
    """Return the mark (```` ``` ````, ``~~~``, ``:::``...) and the info of a fence line."""
    stripped = line.lstrip()
    if not stripped or stripped[0] not in "`~:":
        return None
    length = len(stripped) - len(stripped.lstrip(stripped[0]))
    if length < 3:
        return None
    return stripped[:length], stripped[length:].strip()


def _option(line: str) -> tuple[str, str] | None:
    """Return the key and the value of a directive option line ``:key: value``."""
    stripped = line.lstrip()
    if not stripped.startswith(":"):
        return None
    key, colon, value = stripped[1:].partition(":")
    if not colon or not OPTION_KEY.fullmatch(key):
        return None
    return key, value


def _take_code(prose: str, found: Counter) -> str:
    """Record the inline code and the roles of some prose, and return it without them.

    A code span opens with a run of backticks and closes at the next run of the
    same length (CommonMark); ``{name}`` right before it makes it a role.
    """
    out: list[str] = []
    i, n = 0, len(prose)
    while i < n:
        if prose[i] != "`":
            out.append(prose[i])
            i += 1
            continue
        j = i
        while j < n and prose[j] == "`":
            j += 1
        k = j
        close = -1
        while k < n:
            if prose[k] != "`":
                k += 1
                continue
            m = k
            while m < n and prose[m] == "`":
                m += 1
            if m - k == j - i:
                close = k
                break
            k = m
        if close < 0:
            out.extend(prose[i:j])
            i = j
            continue
        content = prose[j:close]
        role = ROLE_NAME.search(prose, max(0, i - 64), i)
        if role:
            del out[len(out) - len(role.group(0)) :]
            found[("role", f"{{{role.group('name')}}}{_role_target(content)}")] += 1
        else:
            found[("code", content.strip())] += 1
        out.append(" ")
        i = close + j - i
    return "".join(out)


def _take_display_math(prose: str, found: Counter) -> str:
    """Record the ``$$ ... $$`` math of some prose, and return it without them."""
    out = []
    while (start := prose.find("$$")) >= 0 and (end := prose.find("$$", start + 2)) >= 0:
        found[("math", prose[start + 2 : end].strip())] += 1
        out.append(prose[:start] + " ")
        prose = prose[end + 2 :]
    out.append(prose)
    return "".join(out)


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
        fence = _fence(line)
        if fence is None:
            prose.append(line)
            k += 1
            continue
        mark, info = fence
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
                close = _fence(lines[k])
                body.append(lines[k])
                k += 1
                if close and not close[1] and close[0][0] == mark[0] and len(close[0]) >= len(mark):
                    break
            found[("code block", "\n".join(body).strip())] += 1
            continue
        found[("directive", name)] += 1
        stack.append((mark[0], mark))
        k += 1
        # The options right after the opening line.
        while k < len(lines) and (option := _option(lines[k])):
            key, value = option
            if key in TRANSLATED_OPTIONS:
                prose.append(value)
            else:
                found[("option", f"{key}: {value.strip()}")] += 1
            k += 1
        if name == "toctree":
            # Each entry links to a page: the title may change, the page may not.
            while k < len(lines) and not _fence(lines[k]):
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

    prose = _take_code(prose, found)
    prose = _take_display_math(prose, found)
    take(INLINE_MATH, "math", lambda m: m.group("content").strip())
    take(LINK_TARGET, "link", lambda m: m.group("target"))
    take(AUTOLINK, "link", lambda m: m.group("target"))
    take(ATTRIBUTES, "attributes", lambda m: m.group("attrs").strip())
    take(SUBSTITUTION, "substitution", lambda m: m.group("name").strip())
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
