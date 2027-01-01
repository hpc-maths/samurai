# Copyright 2018-2027 the samurai's authors
# SPDX-License-Identifier:  BSD-3-Clause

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
and the tables of contents use, and the MyST anchor. Those come from a parse of
the English headings by the Markdown parser of the build, so they are the ids
of the rendered English titles. Switching language keeps the reader at the
same section.

Docutils cannot make an id from a title that an earlier section of the page
already used: it numbers the section instead (``id1``), with a counter that
other elements of the page share. Such an id cannot be known from the English
headings, and it moves when the page changes, so ``stable_section_ids`` gives
these sections a unique MyST slug of their title (``title-1``) instead, at
every heading level and in every language.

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
from sphinx.util.docutils import new_document

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

from doc_i18n.markdown import _parser, heading_titles  # noqa: E402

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


def heading_slugs(text):
    """Return a unique MyST slug for every heading of a page, at every level.

    MyST's ``compute_unique_slug`` on all the headings: unlike the public
    anchors, which stop at ``myst_heading_anchors``, every section gets one.
    """
    tokens = _parser().parse(text)
    slugs: list[str] = []
    for k, token in enumerate(tokens):
        if token.type == "heading_open":
            slugs.append(compute_unique_slug(SyntaxTreeNode(tokens[k : k + 3]), slugs))
    return slugs


def _move_first(doctree, section, new):
    """Make ``new`` the first id of a section, unless another node has it."""
    if new in section["ids"]:
        section["ids"].remove(new)
    elif new in doctree.ids:
        return
    section["ids"].insert(0, new)
    doctree.ids[new] = section


def _numbered(section) -> bool:
    """Tell whether docutils numbered a section, its name being taken."""
    if not section["ids"] or not NUMBERED.fullmatch(section["ids"][0]):
        return False
    names = section["names"] + section.get("dupnames", [])
    return section["ids"][0] not in {nodes.make_id(name) for name in names}


def stable_section_ids(doctree, text):
    """Give the sections that docutils numbered (``id1``) a stable first id.

    That id is the slug of ``heading_slugs``, the sections and the headings of
    ``text`` being paired in order. The numbered id stays as well: MyST
    resolves the links to the section to it.
    """
    sections = list(doctree.findall(nodes.section))
    slugs = heading_slugs(text)
    if len(slugs) != len(sections):
        slugs = [section.get("slug") for section in sections]
    for section, slug in zip(sections, slugs):
        if slug and _numbered(section):
            _move_first(doctree, section, slug)


def english_sections(app, docname, settings, text):
    """Return the MyST anchor and the first id of each section of an English page.

    The English headings are parsed with the front matter and the reference
    definitions of their page, by the Markdown parser of the build, so their
    ids are those docutils makes from the rendered titles, then
    stabilised like the English build does. MyST records the anchors of the page
    it parses in the metadata of the current page, the French one: they are put
    back afterwards.
    """
    env: dict = {}
    tokens = _parser().parse(text, env)
    lines = text.splitlines()

    def source(line_range):
        return "\n".join(lines[line_range[0] : line_range[1]])

    # The headings, with what of the page they depend on: the front matter
    # (its MyST configuration, its substitutions) first, the reference
    # definitions after them.
    parts = [source(t.map) for t in tokens if t.type == "front_matter" and t.map]
    parts += [source(t.map) for t in tokens if t.type == "heading_open" and t.map]
    parts += [source(r["map"]) for r in env.get("references", {}).values() if r.get("map")]
    parser = app.registry.create_source_parser(app, "markdown")
    document = new_document(str(Path(app.srcdir) / f"{docname}.md"), settings)
    metadata = app.env.metadata[docname]
    saved = {key: metadata[key] for key in ("myst_slugs",) if key in metadata}
    try:
        parser.parse("\n\n".join(parts), document)
    finally:
        metadata.pop("myst_slugs", None)
        metadata.update(saved)
    stable_section_ids(document, text)
    return [
        (section.get("slug"), section["ids"][0] if section["ids"] else None)
        for section in document.findall(nodes.section)
    ]


def anchor_sections(app, doctree):
    """Give each section of a page the ids of its English section.

    A page without translation gets the stable ids of ``stable_section_ids``.
    On a translated page, docutils builds the id of a section from its
    (translated) title. The id of the English section becomes the first id, the
    one the HTML writer puts on the section and the tables of contents link to,
    followed by the MyST anchor of the English title; the translated id stays as
    well. The sections and the English headings are paired in order: the two
    versions of a page have the same headings (docs/tools/sync_translations.py
    checks it). Should their numbers differ, the sections are paired by their
    MyST anchor instead.
    """
    docname = app.env.docname
    english_text = (Path(app.srcdir) / f"{docname}.md").read_text(encoding="utf-8")
    if _translation(app, docname) is None:
        stable_section_ids(doctree, english_text)
        return
    english = english_sections(app, docname, doctree.settings, english_text)
    sections = list(doctree.findall(nodes.section))
    if len(sections) == len(english):
        pairs = zip(sections, english)
    else:
        by_anchor = {anchor: (anchor, id_) for anchor, id_ in english if anchor}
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
