# Copyright 2018-2027 the samurai's authors
# SPDX-License-Identifier:  BSD-3-Clause

"""Tests of docs/source/_ext/translation.py: a small site built in both languages.

They run Sphinx, so they need the samurai-doc environment.
"""

import re
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

EXTENSIONS = Path(__file__).resolve().parents[2] / "source" / "_ext"

CONF = f"""
import sys
sys.path.insert(0, {str(EXTENSIONS)!r})
extensions = ["myst_parser", "translation"]
myst_enable_extensions = ["amsmath", "attrs_inline", "colon_fence", "deflist", "dollarmath",
                          "substitution"]
myst_heading_anchors = 3
myst_substitutions = {{"project": "samurai"}}
"""

FRENCH_CONF = """
import os
exec(open(os.path.join(os.path.dirname(__file__), "..", "source", "conf.py")).read())
language = "fr"
translation_dir = os.path.dirname(os.path.abspath(__file__))
myst_heading_slug_func = "translation.slug"
"""

ENGLISH = """\
# The {{ project }} guide

```{toctree}
:hidden:

other
matter
```

See [the second one](#same-1), [the code](#samuraithing) and [2D](#2d-example).

## Same

## Same

### `samurai::thing`

## 1D example

## 2D example

## The $x$ coordinate

### Repeated

#### Repeated

## [The guide][guide]

[guide]: https://example.com
"""

FRENCH = """\
# Le guide de {{ project }}

```{toctree}
:hidden:

other
matter
```

Voir [le second](#same-1), [le code](#samuraithing) et [2D](#2d-example).

## Pareil

## Pareil

### `samurai::thing`

## Exemple 1D

## Exemple 2D

## La coordonnée $x$

### Répété

#### Différent

## [Le guide][guide]

[guide]: https://example.com
"""

MATTER = """\
---
myst:
  substitutions:
    thing: Widget
---
# Matter

## The {{ thing }} part
"""

FRENCH_MATTER = """\
---
myst:
  substitutions:
    thing: Widget
---
# Matière

## La partie {{ thing }}
"""

UNTRANSLATED = """\
# Other

## Twice

## Twice
"""

SECTION = re.compile(r'<section id="([^"]+)"')
LOCAL_LINK = re.compile(r'href="#([^"]+)"')


class TranslationExtensionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        docs = Path(cls.tmp.name)
        for folder, files in {
            "source": {
                "conf.py": CONF,
                "index.md": ENGLISH,
                "other.md": UNTRANSLATED,
                "matter.md": MATTER,
            },
            "fr": {"conf.py": FRENCH_CONF, "index.md": FRENCH, "matter.md": FRENCH_MATTER},
        }.items():
            (docs / folder).mkdir()
            for name, text in files.items():
                (docs / folder / name).write_text(textwrap.dedent(text), encoding="utf-8")
        cls.html = {}
        for lang, conf in (("en", "source"), ("fr", "fr")):
            out = docs / f"html-{lang}"
            build = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "sphinx",
                    "-q",
                    "-W",
                    "-b",
                    "html",
                    "-c",
                    conf,
                    "source",
                    out,
                ],
                cwd=docs,
                capture_output=True,
                text=True,
                check=False,
            )
            if build.returncode:
                raise AssertionError(f"the {lang} build failed:\n{build.stderr}")
            cls.html[lang] = out

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def page(self, lang, name):
        return (self.html[lang] / name).read_text(encoding="utf-8")

    def test_french_sections_have_the_english_ids(self):
        english = SECTION.findall(self.page("en", "index.html"))
        self.assertEqual(SECTION.findall(self.page("fr", "index.html")), english)

    def test_ids_of_repeated_titles_are_their_anchors(self):
        english = SECTION.findall(self.page("en", "index.html"))
        self.assertEqual(
            english[-9:],
            [
                "same",
                "same-1",
                "samurai-thing",
                "d-example",
                "2d-example",
                "the-x-coordinate",
                "repeated",
                "repeated-1",
                "the-guide",
            ],
        )

    def test_titles_that_need_their_page(self):
        english = SECTION.findall(self.page("en", "matter.html"))
        self.assertEqual(english[-1:], ["the-widget-part"])
        self.assertEqual(SECTION.findall(self.page("fr", "matter.html")), english)

    def test_links_land_on_a_section(self):
        for lang in ("en", "fr"):
            html = self.page(lang, "index.html")
            ids = set(re.findall(r'id="([^"]+)"', html))
            for target in LOCAL_LINK.findall(html):
                self.assertIn(target, ids, (lang, target))

    def test_untranslated_page_keeps_the_english_ids(self):
        english = SECTION.findall(self.page("en", "other.html"))
        self.assertEqual(english[-2:], ["twice", "twice-1"])
        self.assertEqual(SECTION.findall(self.page("fr", "other.html")), english)

    def test_french_site_has_the_french_text(self):
        self.assertIn("Le guide de samurai", self.page("fr", "index.html"))
        self.assertIn('lang="fr"', self.page("fr", "index.html"))


if __name__ == "__main__":
    unittest.main()
