"""Tests of the translation sync, without a language model.

Run from docs/tools: ``python -m unittest discover -s doc_i18n``.
"""

import tempfile
import unittest
from pathlib import Path

from doc_i18n.invariants import compare
from doc_i18n.markdown import parse, render
from doc_i18n.sync import (
    Tree,
    apply_plan,
    check_pair,
    pairs_of,
    plan_page,
    translated_pages,
    write_lock,
)


class FakeTranslator:
    """Marks a translated block with the target language, so a test can see it."""

    def __init__(self):
        self.calls = []

    def translate(self, page, jobs, source, target):
        self.calls.append((source, target, jobs))
        return [[f"{text} [{target}]" for text in job.sources] for job in jobs]


EN = """\
# Title

First paragraph with `code` and $x^2$.

```cpp
int a = 0;
```

Second paragraph, see {ref}`label`.

Third paragraph.
"""

FR = """\
# Titre

Premier paragraphe avec `code` et $x^2$.

```cpp
int a = 0;
```

Second paragraphe, voir {ref}`label`.

Troisième paragraphe.
"""


class PageCase(unittest.TestCase):
    """One English page, its French translation and their lock, in a temporary tree."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        docs = Path(self.tmp.name)
        (docs / "source").mkdir()
        (docs / "fr").mkdir()
        self.tree = Tree(source=docs / "source", docs=docs)
        self.en = docs / "source" / "page.md"
        self.fr = docs / "fr" / "page.md"
        self.en.write_text(EN)
        self.fr.write_text(FR)
        self.lock = pairs_of(parse(EN), parse(FR))

    def tearDown(self):
        self.tmp.cleanup()

    def sync(self, prefer=None):
        translator = FakeTranslator()
        plan = plan_page(self.tree, "page.md", self.lock)
        self.lock = apply_plan(self.tree, plan, translator, prefer)
        return translator


class SyncTest(PageCase):
    def test_round_trip(self):
        self.assertEqual(render(parse(EN)), EN)
        self.assertEqual(len(parse(EN).blocks), 5)

    def test_in_step(self):
        plan = plan_page(self.tree, "page.md", self.lock)
        self.assertEqual(plan.changes, [])

    def test_english_edit_goes_to_french(self):
        self.en.write_text(EN.replace("Third paragraph.", "Third paragraph, changed."))
        translator = self.sync()
        self.assertEqual(translator.calls[0][:2], ("en", "fr"))
        self.assertEqual(translator.calls[0][2][0].previous, ["Troisième paragraphe."])
        self.assertIn("Third paragraph, changed. [fr]", self.fr.read_text())
        self.assertIn("Premier paragraphe", self.fr.read_text())
        self.assertEqual(plan_page(self.tree, "page.md", self.lock).changes, [])

    def test_french_edit_goes_to_english(self):
        self.fr.write_text(FR.replace("Premier paragraphe", "Tout premier paragraphe"))
        self.sync()
        self.assertIn("Tout premier paragraphe avec `code` et $x^2$. [en]", self.en.read_text())
        self.assertIn("Third paragraph.", self.en.read_text())

    def test_changes_on_both_sides_in_different_places(self):
        self.en.write_text(EN.replace("Third paragraph.", "Third paragraph.\n\nA new one."))
        self.fr.write_text(FR.replace("Premier", "Tout premier"))
        self.sync()
        en, fr = self.en.read_text(), self.fr.read_text()
        self.assertTrue(fr.endswith("Troisième paragraphe.\n\nA new one. [fr]\n"))
        self.assertIn("Tout premier paragraphe avec `code` et $x^2$. [en]", en)
        self.assertEqual(len(parse(en).blocks), len(parse(fr).blocks))

    def test_conflict(self):
        self.en.write_text(EN.replace("Third paragraph.", "Third, English."))
        self.fr.write_text(FR.replace("Troisième paragraphe.", "Troisième, français."))
        plan = plan_page(self.tree, "page.md", self.lock)
        self.assertEqual(len(plan.conflicts()), 1)
        with self.assertRaises(ValueError):
            apply_plan(self.tree, plan, FakeTranslator())
        self.sync(prefer="en")
        self.assertIn("Third, English. [fr]", self.fr.read_text())

    def test_insertions_at_the_same_place_conflict(self):
        self.en.write_text(EN.replace("Third paragraph.", "New EN.\n\nThird paragraph."))
        self.fr.write_text(
            FR.replace("Troisième paragraphe.", "Nouveau FR.\n\nTroisième paragraphe.")
        )
        self.assertEqual(len(plan_page(self.tree, "page.md", self.lock).conflicts()), 1)

    def test_deletion(self):
        self.en.write_text(EN.replace("Second paragraph, see {ref}`label`.\n\n", ""))
        translator = self.sync()
        self.assertNotIn("Second paragraphe", self.fr.read_text())
        self.assertEqual(translator.calls, [])  # nothing to translate

    def test_code_is_copied_not_translated(self):
        self.en.write_text(EN.replace("int a = 0;", "int a = 1;"))
        translator = self.sync()
        self.assertIn("int a = 1;", self.fr.read_text())
        self.assertEqual(translator.calls, [])

    def test_check_finds_a_changed_formula(self):
        self.fr.write_text(FR.replace("$x^2$", "$x^3$"))
        self.assertTrue(any("math" in p for p in check_pair(self.tree, "page.md")))

    def test_translated_pages(self):
        (self.tree.source / "other.md").write_text("# Other\n")
        self.assertEqual(translated_pages(self.tree), ["page.md"])


class CheckCommandTest(PageCase):
    """The command the CI runs: it fails while one language is behind the other."""

    def check(self):
        import contextlib
        import io

        from sync_translations import cmd_check

        write_lock(self.tree, {"page.md": self.lock})
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = cmd_check(self.tree, None)
        return status, output.getvalue()

    def test_passes_in_step(self):
        status, output = self.check()
        self.assertEqual(status, 0, output)

    def test_fails_on_an_english_edit_alone(self):
        self.en.write_text(EN.replace("Third paragraph.", "Third paragraph, changed."))
        status, output = self.check()
        self.assertEqual(status, 1)
        self.assertIn("page.md", output)
        self.assertIn("out of step", output)

    def test_fails_on_a_french_edit_alone(self):
        self.fr.write_text(FR.replace("Premier paragraphe", "Tout premier paragraphe"))
        status, output = self.check()
        self.assertEqual(status, 1)
        self.assertIn("page.md", output)
        self.assertIn("out of step", output)

    def test_passes_after_the_sync(self):
        self.fr.write_text(FR.replace("Premier paragraphe", "Tout premier paragraphe"))
        self.sync()
        status, output = self.check()
        self.assertEqual(status, 0, output)


class InvariantTest(unittest.TestCase):
    def test_link_text_may_change_but_not_its_target(self):
        self.assertEqual(
            compare("See {doc}`the guide <howto/mesh>`.", "Voir {doc}`le guide <howto/mesh>`."), []
        )
        self.assertTrue(
            compare("See {doc}`the guide <howto/mesh>`.", "Voir {doc}`le guide <howto/maillage>`.")
        )

    def test_directive_options_are_kept(self):
        source = "```{plate} The mesh\n:figure: mesh\n:label: plate-mesh\n\nText.\n```"
        good = "```{plate} Le maillage\n:figure: mesh\n:label: plate-mesh\n\nTexte.\n```"
        bad = "```{plate} Le maillage\n:figure: maillage\n:label: plate-mesh\n\nTexte.\n```"
        self.assertEqual(compare(source, good), [])
        self.assertTrue(compare(source, bad))

    def test_toctree_titles_change_but_not_pages(self):
        source = "```{toctree}\n:hidden:\n\nPhilosophy <philosophy>\ntutorial/index\n```"
        good = "```{toctree}\n:hidden:\n\nPhilosophie <philosophy>\ntutorial/index\n```"
        self.assertEqual(compare(source, good), [])

    def test_code_inside_a_note(self):
        source = "```{note}\nRun:\n\n~~~bash\nmake\n~~~\n```"
        bad = "```{note}\nLancez :\n\n~~~bash\nmake all\n~~~\n```"
        self.assertTrue(compare(source, bad))


if __name__ == "__main__":
    unittest.main()
