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
slugifies that one. ``anchor_sections`` then gives the section the ids of its English section:
the id docutils makes from the English title, which the HTML and the tables of
contents use, and the MyST anchor. Switching language keeps the reader at the
same section.

Configuration (docs/fr/conf.py)::

    extensions.append("translation")
    translation_dir = "/path/to/docs/fr"
    myst_heading_slug_func = "translation.slug"
"""

import sys
from functools import lru_cache
from pathlib import Path

from docutils import nodes
from myst_parser.mdit_to_docutils.base import default_slugify

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

from doc_i18n.markdown import heading_texts, heading_titles  # noqa: E402

SOURCE = Path(__file__).resolve().parents[1]
_translation_dir: Path | None = None
# The page being read. Sphinx parses a page right after its source-read event,
# in the same process, and MyST calls ``slug`` with the title alone.
_docname: str | None = None


def read_translation(app, docname, source):
    """Swap the text of a page for its translation, when there is one."""
    global _docname  # pylint: disable=global-statement
    _docname = docname
    path = Path(app.config.translation_dir) / f"{docname}.md"
    if path.is_file():
        source[0] = path.read_text(encoding="utf-8")
        # A change of the translation alone rebuilds the page.
        app.env.note_dependency(str(path))


@lru_cache(maxsize=None)
def english_titles(docname):
    """Map each translated title of a page to the English titles it translates."""
    titles = {}
    if _translation_dir is None or docname is None:
        return titles
    path = _translation_dir / f"{docname}.md"
    english = SOURCE / f"{docname}.md"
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


def english_headings(docname, substitutions):
    """Return the MyST anchor and the docutils id of each English heading of a page."""
    text = (SOURCE / f"{docname}.md").read_text(encoding="utf-8")
    return [
        (default_slugify(anchor), nodes.make_id(shown))
        for anchor, shown in heading_texts(text, substitutions)
    ]


def anchor_sections(app, doctree):
    """Give each section of a translated page the ids of its English section.

    Docutils builds the id of a section from its (translated) title. The id it
    makes from the English title becomes the first id, the one the HTML writer
    puts on the section and the tables of contents link to, followed by the MyST
    anchor of the English title; the translated id stays as well. The sections
    and the English headings are paired in order: the two versions of a page
    have the same headings (docs/tools/sync_translations.py checks it). Should
    their numbers differ, the sections are paired by their MyST anchor instead.
    """
    docname = app.env.docname
    if not (Path(app.config.translation_dir) / f"{docname}.md").is_file():
        return
    headings = english_headings(docname, dict(app.config.myst_substitutions))
    sections = list(doctree.findall(nodes.section))
    if len(sections) == len(headings):
        pairs = zip(sections, headings)
    else:
        by_anchor = {anchor: (anchor, id_) for anchor, id_ in headings}
        pairs = ((s, by_anchor.get(s.get("slug"), (None, None))) for s in sections)
    for section, (anchor, english_id) in pairs:
        # Inserted in reverse order: the docutils id ends up first.
        for new in (anchor, english_id):
            if not new:
                continue
            if new in section["ids"]:
                section["ids"].remove(new)
            elif new in doctree.ids:
                continue  # the id of another node
            section["ids"].insert(0, new)
            doctree.ids[new] = section


def remember_translation_dir(app, config):
    """Keep the folder of the translations for ``slug``, which MyST calls alone."""
    global _translation_dir  # pylint: disable=global-statement
    _translation_dir = Path(config.translation_dir)
    english_titles.cache_clear()


def setup(app):
    """Register the configuration value and the event handlers."""
    app.add_config_value("translation_dir", "", "env", types=[str])
    app.connect("config-inited", remember_translation_dir)
    app.connect("source-read", read_translation)
    app.connect("doctree-read", anchor_sections)
    return {"version": "1", "parallel_read_safe": True, "parallel_write_safe": True}
