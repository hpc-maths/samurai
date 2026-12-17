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
translated title to the English title of the same heading and slugifies that
one, and ``anchor_sections`` makes that anchor the HTML id of the section, so
switching language keeps the reader at the same section.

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

from doc_i18n.markdown import heading_titles  # noqa: E402

SOURCE = Path(__file__).resolve().parents[1]
_translation_dir: Path | None = None


def read_translation(app, docname, source):
    """Swap the text of a page for its translation, when there is one."""
    path = Path(app.config.translation_dir) / f"{docname}.md"
    if path.is_file():
        source[0] = path.read_text(encoding="utf-8")
        # A change of the translation alone rebuilds the page.
        app.env.note_dependency(str(path))


@lru_cache(maxsize=1)
def english_titles():
    """Map each translated title to the English titles it translates."""
    titles = {}
    if _translation_dir is None:
        return titles
    for path in sorted(_translation_dir.rglob("*.md")):
        english = SOURCE / path.relative_to(_translation_dir)
        if not english.is_file():
            continue
        translated = heading_titles(path.read_text(encoding="utf-8"))
        original = heading_titles(english.read_text(encoding="utf-8"))
        if len(translated) != len(original):
            continue  # docs/tools/sync_translations.py check reports the page
        for title, source in zip(translated, original):
            titles.setdefault(title, set()).add(source)
    return titles


def slug(title):
    """Return the anchor of a translated heading: the anchor of its English title."""
    sources = english_titles().get(title)
    if not sources:
        return default_slugify(title)
    if len(sources) > 1:
        raise ValueError(
            f"the heading {title!r} translates several English headings "
            f"({', '.join(sorted(sources))}): give them different titles"
        )
    return default_slugify(next(iter(sources)))


def anchor_sections(app, doctree):
    """Give each section of a translated page the id of its English section.

    Docutils builds the id of a section from its (translated) title; MyST keeps
    the anchor computed by ``slug`` aside. That anchor becomes the first id, the
    one the HTML writer puts on the section; the translated id stays as well.
    """
    if not (Path(app.config.translation_dir) / f"{app.env.docname}.md").is_file():
        return
    for section in doctree.findall(nodes.section):
        anchor = section.get("slug")
        if anchor and anchor not in section["ids"] and anchor not in doctree.ids:
            section["ids"].insert(0, anchor)
            doctree.ids[anchor] = section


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
