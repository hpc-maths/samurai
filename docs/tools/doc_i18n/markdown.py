"""Split a MyST page into the top-level blocks that the translations pair up.

A page is cut where the MyST parser starts a top-level block: a heading, a
paragraph, a list, a fenced directive, a target, a math block... The English and
the French version of a page have the same blocks in the same order, so block
``i`` of one is the translation of block ``i`` of the other.

``render(parse(text)) == text`` for every page: the blank lines between blocks
are kept with the block before them.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from functools import lru_cache

from markdown_it.renderer import RendererHTML
from myst_parser.config.main import MdParserConfig
from myst_parser.parsers.mdit import create_md_parser

# The extensions of docs/source/conf.py: the parser must cut the pages the way
# Sphinx reads them.
MYST_EXTENSIONS = {
    "amsmath",
    "attrs_inline",
    "colon_fence",
    "deflist",
    "dollarmath",
    "substitution",
}

# The directives that hold prose, and what of them is translated. Any other
# directive (code, includes, Doxygen, math, raw markup...) is copied as is into
# the other language, its argument and options included.
PROSE_DIRECTIVES = {
    # name: whether its argument is prose
    "admonition": True,
    "attention": False,
    "caution": False,
    "danger": False,
    "definition": True,
    "diagram": False,
    "error": False,
    "figure": False,
    "hint": False,
    "image": False,
    "important": False,
    "note": False,
    "plate": True,
    "remark": False,
    "seealso": False,
    "sidebar": True,
    "tip": False,
    "toctree": False,
    "topic": True,
    "warning": False,
}

# Directive options whose value is prose. The option itself must stay.
TRANSLATED_OPTIONS = {"alt", "caption"}

# Top-level tokens that hold no prose.
VERBATIM_TOKENS = {
    "front_matter",
    "myst_target",
    "myst_line_comment",
    "math_block",
    "math_block_label",
    "amsmath",
    "html_block",
    "hr",
    "code_block",
}

DIRECTIVE_NAME = re.compile(r"\{([^}\s]+)\}")


@dataclass
class Block:
    """One top-level block: its text without the trailing blank lines, then them."""

    text: str
    sep: str = "\n"
    verbatim: bool = False

    @property
    def digest(self) -> str:
        return digest(self.text)


@dataclass
class Page:
    """A page: the text before its first block, then its blocks."""

    prefix: str = ""
    blocks: list[Block] = field(default_factory=list)


def digest(text: str) -> str:
    """Return the short fingerprint of a block that the lock file stores."""
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:16]


@lru_cache(maxsize=1)
def _parser():
    config = MdParserConfig(enable_extensions=MYST_EXTENSIONS, heading_anchors=3)
    return create_md_parser(config, RendererHTML)


def fence_directive(info: str) -> str | None:
    """Return the directive of a fence (``{note}`` gives ``note``), None for a code fence."""
    match = DIRECTIVE_NAME.match(info.strip())
    return match.group(1) if match else None


def _is_verbatim(token) -> bool:
    if token.type in VERBATIM_TOKENS:
        return True
    if token.type in ("fence", "colon_fence"):
        return fence_directive(token.info) not in PROSE_DIRECTIVES
    return False


def parse(text: str) -> Page:
    """Cut a page into its top-level blocks."""
    lines = text.splitlines(keepends=True)
    starts: list[tuple[int, int, bool]] = []
    for token in _parser().parse(text):
        if token.level == 0 and token.map is not None and token.nesting >= 0:
            starts.append((token.map[0], token.map[1], _is_verbatim(token)))
    page = Page()
    if not starts:
        page.prefix = text
        return page
    page.prefix = "".join(lines[: starts[0][0]])
    for k, (begin, _, verbatim) in enumerate(starts):
        end = starts[k + 1][0] if k + 1 < len(starts) else len(lines)
        chunk = "".join(lines[begin:end])
        body = chunk.rstrip()
        page.blocks.append(Block(body, chunk[len(body) :], verbatim))
    return page


def render(page: Page) -> str:
    """Return the text of a page: ``render(parse(text)) == text``."""
    return page.prefix + "".join(block.text + block.sep for block in page.blocks)


def heading_titles(text: str) -> list[str]:
    """Return the titles of the headings, as MyST computes their anchors.

    MyST joins the text and the inline code of a heading and slugifies the
    result (``myst_parser.mdit_to_docutils.base.compute_unique_slug``).
    """
    return [anchor for anchor, _ in heading_texts(text, {})]


def heading_texts(text: str, substitutions: dict[str, str]) -> list[tuple[str, str]]:
    """Return, for each heading, the title of its MyST anchor and its displayed text.

    The displayed text also holds the values of the substitutions; docutils
    makes the id of the section from it.
    """
    headings = []
    tokens = _parser().parse(text)
    for k, token in enumerate(tokens):
        if token.type == "heading_open":
            children = tokens[k + 1].children or []
            anchor = "".join(c.content for c in children if c.type in ("text", "code_inline"))
            shown = "".join(
                (
                    str(substitutions.get(c.content.strip(), ""))
                    if c.type == "substitution_inline"
                    else c.content
                )
                for c in children
                if c.type in ("text", "code_inline", "substitution_inline")
            )
            headings.append((anchor, shown))
    return headings
