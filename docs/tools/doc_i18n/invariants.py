# Copyright 2018-2027 the samurai's authors
# SPDX-License-Identifier:  BSD-3-Clause

"""What a translation must leave untouched in a block.

The invariants of a block are read from the token stream of the MyST parser
that cuts the pages (``markdown.py``), so they follow the syntax Sphinx reads:

- the structure: the sequence of block tokens (headings and their level,
  paragraphs, lists and their items, tables and their cells, quotes...);
- the inline code, the math, the substitutions, the raw HTML;
- the targets of links, images and reference definitions, and the attributes
  of every element; the text of a link and the alternative text of an image
  are prose;
- the name and the target of a role (``{doc}`text <target>``` keeps
  ``target``; a role without explicit target keeps its whole content);
- for a directive: its name, every option it has, and its argument and option
  values unless ``markdown.PROSE_DIRECTIVES`` and ``TRANSLATED_OPTIONS`` say
  they are prose. The body of a prose directive is read like a page; the body
  of any other directive must be copied as is.

A block is read with the definitions of its whole page (``page_definitions``):
the parser makes ``[text][label]`` a link and ``[^label]`` a footnote reference
only when it knows their definition, which may lie in another block. A
translation that changes the label then loses the link or the reference. A
block and its translation, read with the same definitions, must give the same
invariants, the labels of the footnotes among them.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from myst_parser.parsers.options import TokenizeError, options_to_items

from .markdown import PROSE_DIRECTIVES, TRANSLATED_OPTIONS, _parser, fence_directive

# Block tokens whose content is code or markup, kept whole.
VERBATIM_CONTENT = {
    "amsmath",
    "code_block",
    "front_matter",
    "html_block",
    "math_block",
    "math_block_label",
    "myst_line_comment",
    "myst_target",
    "substitution_block",
}

# Inline tokens whose content is kept whole.
INLINE_CONTENT = {"code_inline", "html_inline", "math_inline", "math_inline_double"}

# Attributes that are prose.
PROSE_ATTRIBUTES = {"alt", "title"}


def _role_target(content: str) -> str:
    """Return the target of ``{doc}`text <target>```, or the whole content without text."""
    content = content.strip()
    start = content.rfind("<")
    if content.endswith(">") and start >= 0 and ">" not in content[start + 1 : -1]:
        return content[start + 1 : -1]
    return content


def split_directive(content: str) -> tuple[list[tuple[str, str]] | None, str, str]:
    """Return the options of a directive body, their raw text, and the rest of the body.

    The options come first, either as ``:key: value`` lines or as a ``---``
    block, as MyST reads them (``myst_parser.parsers.directives``). The options
    are None when MyST could not read them.
    """
    lines = content.split("\n")
    raw: list[str] = []
    if lines and lines[0].strip() == "---":
        end = next((k for k in range(1, len(lines)) if lines[k].strip() == "---"), None)
        if end is None:
            return None, content, ""
        raw, rest = lines[1:end], lines[end + 1 :]
    else:
        k = 0
        while k < len(lines) and lines[k].lstrip().startswith(":"):
            raw.append(lines[k].lstrip()[1:])
            k += 1
        rest = lines[k:]
    text = "\n".join(raw)
    try:
        options, _ = options_to_items(text)
    except TokenizeError:
        options = None
    return options, text, "\n".join(rest)


@dataclass(frozen=True)
class Definitions:
    """The link references and the footnote labels that a page defines."""

    references: dict = field(default_factory=dict)
    footnotes: frozenset = frozenset()

    def merged(self, other: "Definitions") -> "Definitions":
        return Definitions(
            {**other.references, **self.references}, self.footnotes | other.footnotes
        )

    def env(self) -> dict:
        """Return a fresh parser environment that knows these definitions."""
        return {
            "references": dict(self.references),
            "footnotes": {"refs": {f":{label}": -1 for label in self.footnotes}, "list": {}},
        }


def page_definitions(text: str) -> Definitions:
    """Return the definitions of a page, as the parser keeps them."""
    env: dict = {}
    _parser().parse(text, env)
    labels = env.get("footnotes", {}).get("refs", {})
    return Definitions(env.get("references", {}), frozenset(k[1:] for k in labels))


class _Signature:
    """The invariants of a text, collected token by token."""

    def __init__(self, definitions: Definitions):
        self.found: Counter = Counter()
        self.structure: list[str] = []
        self.definitions = definitions

    def add(self, kind: str, value: str) -> None:
        self.found[(kind, value)] += 1

    def text(self, text: str) -> None:
        # The definitions of this text, then its tokens with those of the page.
        own = page_definitions(text)
        for label, reference in sorted(own.references.items()):
            self.add("reference", f"[{label}]: {reference['href']}")
        for token in _parser().parse(text, self.definitions.merged(own).env()):
            self.token(token)

    def token(self, token) -> None:
        if token.type == "inline":
            self.inline(token.children or [])
            return
        if token.nesting >= 0:
            self.structure.append(f"{token.type}:{token.tag}" if token.tag else token.type)
        self.attributes(token)
        if token.type == "footnote_reference_open":
            self.add("footnote definition", token.meta["label"])
        if token.type in ("fence", "colon_fence"):
            self.fence(token)
        elif token.type in VERBATIM_CONTENT:
            self.add(token.type, f"{token.info} {token.content}".strip())

    def attributes(self, token) -> None:
        for key, value in sorted(token.attrs.items()):
            if key in PROSE_ATTRIBUTES:
                continue
            if key in ("href", "src"):
                self.add("target", str(value))
            else:
                self.add("attribute", f"{token.type} {key}={value}")

    def inline(self, children) -> None:
        for child in children:
            self.attributes(child)
            if child.type in INLINE_CONTENT:
                self.add(child.type, child.content.strip())
            elif child.type == "myst_role":
                self.add("role", f"{{{child.meta['name']}}}{_role_target(child.content)}")
            elif child.type == "footnote_ref":
                self.add("footnote reference", child.meta["label"])
            elif child.type == "substitution_inline":
                self.add("substitution", child.content.strip())
            elif child.type == "image":
                self.structure.append("image")
            if child.children:
                self.inline(child.children)

    def fence(self, token) -> None:
        name = fence_directive(token.info)
        if name not in PROSE_DIRECTIVES:
            # A code fence, or a directive whose body is code or markup.
            self.add("verbatim fence", f"{token.info.strip()}\n{token.content}")
            return
        self.add("directive", name)
        argument = token.info.strip()[len(name) + 2 :].strip()
        if not PROSE_DIRECTIVES[name]:
            self.add("argument", f"{name} {argument}")
        elif argument:
            # A title: its words are prose, its code, math, roles and links are not.
            self.add("argument", f"{name} (prose)")
            for inline in _parser().parseInline(argument, self.definitions.env()):
                self.inline(inline.children or [])
        options, raw, body = split_directive(token.content)
        if options is None:
            self.add("options", raw)
        else:
            for key, value in options:
                self.add("option", key if key in TRANSLATED_OPTIONS else f"{key}: {value}")
        if name == "toctree":
            # Each entry links to a page: its title may change, its page may not.
            for line in body.split("\n"):
                if line.strip():
                    self.add("toctree entry", _role_target(line))
            return
        self.structure.append("[")
        self.text(body)
        self.structure.append("]")


def invariants(text: str, definitions: Definitions | None = None) -> Counter:
    """Return the elements of a block that its translation must keep, with their counts.

    ``definitions`` holds the definitions of the page of the block.
    """
    signature = _Signature(definitions or Definitions())
    signature.text(text)
    signature.add("structure", " ".join(signature.structure))
    return signature.found


def compare(source: str, translation: str, definitions: Definitions | None = None) -> list[str]:
    """Return the differences between the invariants of a block and of its translation.

    Both are read with ``definitions``, those of the page of the source.
    """
    expected, actual = invariants(source, definitions), invariants(translation, definitions)
    problems = []
    for key in sorted(expected.keys() | actual.keys(), key=repr):
        if expected[key] != actual[key]:
            kind, value = key
            problems.append(
                f"{kind} {value!r}: {expected[key]} in the source, {actual[key]} in the translation"
            )
    return problems
