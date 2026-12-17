"""Sphinx configuration of the French documentation.

The French site is built from docs/source with the configuration of the English
one; only the language changes, and every page that has a translation in this
folder is read from here (_ext/translation.py). A page that is not translated
yet shows in English. docs/tools/sync_translations.py keeps the two languages in
step; see "Translate the documentation" in docs/CONTRIBUTING.md.

Build it from docs/ with:

    sphinx-build -b html -W --keep-going -c fr source build/html-fr
"""

import os
import runpy

_here = os.path.dirname(os.path.abspath(__file__))
_source = os.path.join(_here, "..", "source")

# The English configuration. Its own paths (extensions, Doxygen XML) are built
# from its file, so they hold; the paths Sphinx takes relative to the
# configuration folder are set again below.
_english = runpy.run_path(os.path.join(_source, "conf.py"))
globals().update({name: value for name, value in _english.items() if not name.startswith("__")})

language = "fr"

templates_path = [os.path.join(_source, path) for path in _english["templates_path"]]
html_static_path = [os.path.join(_source, path) for path in _english["html_static_path"]]
breathe_projects = {
    name: os.path.normpath(os.path.join(_source, path))
    for name, path in _english["breathe_projects"].items()
}

extensions = [*extensions, "translation"]  # noqa: F821 (from the English configuration)
translation_dir = _here
myst_heading_slug_func = "translation.slug"
