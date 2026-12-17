"""Build a translated site from docs/source, reading the translated pages instead.

The translated pages live in their own folder (docs/fr), with the same paths as
the English pages, and only the pages that are translated. The build still reads
docs/source, so figures, snippets, includes and links resolve as in English;
when a page has a translation, the ``source-read`` event swaps its text for the
translated one. A page that is not translated yet shows in English.

The heading anchors of a translated page are those of its English page. MyST
derives an anchor from the title of its heading, so a translated title would
change it and break the ``[](#anchor)`` and ``page.md#anchor`` links, which the
translations copy unchanged. The two versions of a page have the same blocks in
the same order (docs/tools/sync_translations.py checks it), so ``slug`` maps a
translated title to the English title of the same heading in the same page and
slugifies that one. ``anchor_sections`` then gives each section the ids of its
English section: the id docutils makes from the English title, which the HTML
and the tables of contents use, and the MyST anchor. Switching language keeps
the reader at the same section.

Docutils cannot make an id from a title that an earlier section of the page
already used: it numbers the section instead (``id1``), with a counter that
other elements of the page share. Such an id cannot be known from the English
headings, and it moves when the page changes, so ``stable_section_ids`` gives
these sections their MyST anchor (``title-1``) instead, in every language.

Configuration: docs/source/conf.py loads the extension, for the stable ids;
docs/fr/conf.py also sets::

    translation_dir = "/path/to/docs/fr"
    myst_heading_slug_func = "translation.slug"
"""

import re
import sys
from functools import lru_cache
from pathlib import Path

from docutils import nodes
from markdown_it.tree import SyntaxTreeNode
from myst_parser.mdit_to_docutils.base import compute_unique_slug, default_slugify

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

from doc_i18n.markdown import _parser, heading_texts, heading_titles  # noqa: E402

# The folders of the English pages and of their translations, kept at
# config-inited for ``slug``, which MyST calls alone.
_source_dir: Path | None = None
_translation_dir: Path | None = None
# The page being read. Sphinx parses a page right after its source-read event,
# in the same process, and MyST calls ``slug`` with the title alone.
_docname: str | None = None
# The id docutils gives a section whose name is taken (auto_id_prefix "id").
NUMBERED = re.compile(r"id[0-9]+")


def _translation(app, docname) -> Path | None:
    """Return the translation of a page, None when the page has none."""
    if not app.config.translation_dir:
        return None
    path = Path(app.config.translation_dir) / f"{docname}.md"
    return path if path.is_file() else None


def read_translation(app, docname, source):
    """Swap the text of a page for its translation, when there is one."""
    global _docname  # pylint: disable=global-statement
    _docname = docname
    if path := _translation(app, docname):
        source[0] = path.read_text(encoding="utf-8")
        # A change of the translation alone rebuilds the page.
        app.env.note_dependency(str(path))


@lru_cache(maxsize=None)
def english_titles(docname):
    """Map each translated title of a page to the English titles it translates."""
    titles = {}
    if _translation_dir is None or _source_dir is None or docname is None:
        return titles
    path = _translation_dir / f"{docname}.md"
    english = _source_dir / f"{docname}.md"
    if not (path.is_file() and english.is_file()):
        return titles
    translated = heading_titles(path.read_text(encoding="utf-8"))
    original = heading_titles(english.read_text(encoding="utf-8"))
    if len(translated) != len(original):
        return titles  # docs/tools/sync_translations.py check reports the page
    for title, source in zip(translated, original):
        titles.setdefault(title, set()).add(source)
    return titles


def slug(title):
    """Return the anchor of a translated heading: the anchor of its English title."""
    sources = english_titles(_docname).get(title)
    if not sources:
        return default_slugify(title)
    if len(sources) > 1:
        raise ValueError(
            f"{_docname}: the heading {title!r} translates several English headings "
            f"({', '.join(sorted(sources))}): give them different titles"
        )
    return default_slugify(next(iter(sources)))


def english_headings(text, substitutions, anchor_depth):
    """Return the MyST anchor and the HTML id of each English heading of a page.

    The anchors are those of MyST: ``compute_unique_slug`` on the headings down
    to ``myst_heading_anchors``, None below. The id is the one docutils makes
    from the displayed title; when an earlier heading took it, it is the MyST
    anchor, as ``stable_section_ids`` makes it.
    """
    tokens = _parser().parse(text)
    shown = iter(shown for _, shown in heading_texts(text, substitutions))
    anchors: list[str] = []
    ids: set[str] = set()
    headings = []
    for k, token in enumerate(tokens):
        if token.type != "heading_open":
            continue
        anchor = None
        if int(token.tag[1:]) <= anchor_depth:
            anchor = compute_unique_slug(SyntaxTreeNode(tokens[k : k + 3]), anchors)
            anchors.append(anchor)
        id_ = nodes.make_id(next(shown))
        if not id_ or id_ in ids:
            id_ = anchor
        if id_:
            ids.add(id_)
        headings.append((anchor, id_))
    return headings


def _move_first(doctree, section, new):
    """Make ``new`` the first id of a section, unless another node has it."""
    if new in section["ids"]:
        section["ids"].remove(new)
    elif new in doctree.ids:
        return
    section["ids"].insert(0, new)
    doctree.ids[new] = section


def stable_section_ids(doctree):
    """Give the sections that docutils numbered (``id1``) their MyST anchor first.

    The numbered id stays as well: MyST resolves the links to the section to it.
    """
    for section in doctree.findall(nodes.section):
        if section.get("slug") and _numbered(section):
            _move_first(doctree, section, section["slug"])


def _numbered(section) -> bool:
    """Tell whether docutils numbered a section, its name being taken."""
    if not section["ids"] or not NUMBERED.fullmatch(section["ids"][0]):
        return False
    names = section["names"] + section.get("dupnames", [])
    return section["ids"][0] not in {nodes.make_id(name) for name in names}


def anchor_sections(app, doctree):
    """Give each section of a translated page the ids of its English section.

    Docutils builds the id of a section from its (translated) title. The id of
    the English section becomes the first id, the one the HTML writer puts on
    the section and the tables of contents link to, followed by the MyST anchor
    of the English title; the translated id stays as well. The sections and the
    English headings are paired in order: the two versions of a page have the
    same headings (docs/tools/sync_translations.py checks it). Should their
    numbers differ, the sections are paired by their MyST anchor instead. A
    page without translation gets the ids of ``stable_section_ids``.
    """
    docname = app.env.docname
    if _translation(app, docname) is None:
        stable_section_ids(doctree)
        return
    headings = english_headings(
        (Path(app.srcdir) / f"{docname}.md").read_text(encoding="utf-8"),
        dict(app.config.myst_substitutions),
        app.config.myst_heading_anchors,
    )
    sections = list(doctree.findall(nodes.section))
    if len(sections) == len(headings):
        pairs = zip(sections, headings)
    else:
        by_anchor = {anchor: (anchor, id_) for anchor, id_ in headings if anchor}
        pairs = ((s, by_anchor.get(s.get("slug"), (None, None))) for s in sections)
    for section, (anchor, english_id) in pairs:
        # Inserted in reverse order: the English id ends up first.
        for new in (anchor, english_id):
            if new:
                _move_first(doctree, section, new)


def remember_folders(app, config):
    """Keep the folders of the pages and of the translations for ``slug``."""
    global _source_dir, _translation_dir  # pylint: disable=global-statement
    _source_dir = Path(app.srcdir)
    _translation_dir = Path(config.translation_dir) if config.translation_dir else None
    english_titles.cache_clear()


def setup(app):
    """Register the configuration value and the event handlers."""
    app.add_config_value("translation_dir", "", "env", types=[str])
    app.connect("config-inited", remember_folders)
    app.connect("source-read", read_translation)
    app.connect("doctree-read", anchor_sections)
    return {"version": "1", "parallel_read_safe": True, "parallel_write_safe": True}
