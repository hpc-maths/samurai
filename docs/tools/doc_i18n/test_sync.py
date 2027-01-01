# Copyright 2018-2027 the samurai's authors
# SPDX-License-Identifier:  BSD-3-Clause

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


class CommandTest(PageCase):
    """The commands that write pages or the lock, with a translator that needs no model."""

    def run_command(self, name, **options):
        import argparse
        import contextlib
        import io

        import sync_translations

        args = argparse.Namespace(
            backend="identity",
            model="",
            pages=[],
            origin="en",
            all=False,
            jobs=1,
            dry_run=False,
            prefer=None,
        )
        for key, value in options.items():
            setattr(args, key, value)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = getattr(sync_translations, f"cmd_{name}")(self.tree, args)
        return status, output.getvalue()

    def setUp(self):
        super().setUp()
        write_lock(self.tree, {"page.md": self.lock})

    def test_add_refuses_to_overwrite_a_translation(self):
        write_lock(self.tree, {})
        status, output = self.run_command("add", pages=["page.md"])
        self.assertEqual(status, 1)
        self.assertIn("record page.md", output)
        self.assertEqual(self.fr.read_text(), FR)

    def test_add_refuses_to_overwrite_an_english_page(self):
        write_lock(self.tree, {})
        status, output = self.run_command("add", pages=["page.md"], origin="fr")
        self.assertEqual(status, 1)
        self.assertIn("record page.md", output)
        self.assertEqual(self.en.read_text(), EN)

    def test_add_page_without_prose_needs_no_request(self):
        from unittest import mock

        from doc_i18n.translator import Translator

        code = "```cpp\nint a = 0;\n```\n"
        (self.tree.source / "code.md").write_text(code)
        with mock.patch.object(Translator, "complete", side_effect=AssertionError("a request")):
            status, output = self.run_command("add", pages=["code.md"], backend="anthropic")
        self.assertEqual(status, 0, output)
        self.assertEqual((self.tree.translated / "code.md").read_text(), code)

    def test_check_reports_a_missing_english_page(self):
        self.en.unlink()
        status, output = self.run_command("check")
        self.assertEqual(status, 1)
        self.assertIn("the English page is missing", output)
        status, output = self.run_command("sync")
        self.assertEqual(status, 1)
        self.assertIn("the English page is missing", output)

    def test_deleted_page_leaves_the_lock(self):
        self.en.unlink()
        self.fr.unlink()
        status, output = self.run_command("check")
        self.assertEqual(status, 1)
        self.assertIn("record page.md", output)
        self.assertEqual(self.run_command("record", pages=["page.md"])[0], 0)
        self.assertEqual(self.run_command("check"), (0, "0 translated pages in step.\n"))

    def test_renamed_page(self):
        self.en.rename(self.tree.source / "renamed.md")
        self.fr.rename(self.tree.translated / "renamed.md")
        self.assertEqual(self.run_command("check")[0], 1)
        status, output = self.run_command("record", pages=["page.md", "renamed.md"])
        self.assertEqual(status, 0, output)
        self.assertEqual(self.run_command("check"), (0, "1 translated pages in step.\n"))

    def test_record_refuses_half_a_page(self):
        self.fr.unlink()
        status, output = self.run_command("record", pages=["page.md"])
        self.assertEqual(status, 1)
        self.assertIn("the French page is missing", output)


class AnswerTest(unittest.TestCase):
    """The answer of the model must give every block once, and nothing else."""

    def problems(self, answer):
        from doc_i18n.translator import _check, parse_answer

        return _check(["One.", "Two."], parse_answer(answer))

    def test_exact_answer(self):
        self.assertEqual(self.problems('<block id="0">Un.</block><block id="1">Deux.</block>'), {})

    def test_duplicated_id(self):
        answer = '<block id="0">Un.</block><block id="0">Autre.</block><block id="1">Deux.</block>'
        self.assertEqual(self.problems(answer), {0: ["answered 2 times"]})

    def test_extra_id(self):
        answer = '<block id="0">Un.</block><block id="1">Deux.</block><block id="2">Trois.</block>'
        self.assertEqual(self.problems(answer), {2: ["not a block of the request"]})

    def test_missing_id(self):
        self.assertEqual(
            self.problems('<block id="0">Un.</block>'), {1: ["missing from the answer"]}
        )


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

    def assertKept(self, source, good, bad):
        """good translates source; bad loses something that must stay."""
        self.assertEqual(compare(source, good), [])
        self.assertTrue(compare(source, bad), bad)

    def test_link_target_with_parentheses(self):
        self.assertKept(
            "[doi](https://doi.org/10.1016/0021-9991(77)90095-X)",
            "[doi](https://doi.org/10.1016/0021-9991(77)90095-X)",
            "[doi](https://doi.org/10.1016/0021-9991(77)90096-X)",
        )

    def test_figure_path(self):
        self.assertKept(
            "```{figure} ./figures/mesh.png\n:alt: A mesh\n\nThe mesh.\n```",
            "```{figure} ./figures/mesh.png\n:alt: Un maillage\n\nLe maillage.\n```",
            "```{figure} ./figures/other.png\n:alt: Un maillage\n\nLe maillage.\n```",
        )

    def test_alt_option_stays(self):
        self.assertKept(
            "```{image} ./a.png\n:alt: A mesh\n:width: 50%\n```",
            "```{image} ./a.png\n:alt: Un maillage\n:width: 50%\n```",
            "```{image} ./a.png\n:width: 50%\n```",
        )

    def test_list_items_stay(self):
        self.assertKept(
            "- one\n- two\n  1. three\n",
            "- un\n- deux\n  1. trois\n",
            "- un\n  1. trois\n",
        )

    def test_reference_definition_target(self):
        self.assertKept(
            "See [the guide][guide].\n\n[guide]: howto/mesh.md\n",
            "Voir [le guide][guide].\n\n[guide]: howto/mesh.md\n",
            "Voir [le guide][guide].\n\n[guide]: howto/maillage.md\n",
        )

    def test_image_target_and_alternative_text(self):
        self.assertKept(
            "![A mesh](./mesh.png)", "![Un maillage](./mesh.png)", "![Un maillage](./other.png)"
        )

    def test_heading_level(self):
        self.assertKept("## Mesh", "## Maillage", "### Maillage")

    def test_unknown_directive_is_copied(self):
        for name in ("doxygenconcept", "doxygenenum", "a-directive-added-later"):
            source = f"```{{{name}}} samurai::thing\n:project: samurai\n\nSome text.\n```"
            self.assertKept(source, source, source.replace("Some text", "Du texte"))
            self.assertTrue(compare(source, source.replace("samurai::thing", "samurai::chose")))

    def test_prose_argument_of_a_directive(self):
        self.assertKept(
            "```{admonition} A title\nText.\n```",
            "```{admonition} Un titre\nTexte.\n```",
            "```{admonition}\nTexte.\n```",
        )

    def test_reference_used_in_another_block(self):
        from doc_i18n.invariants import page_definitions

        page = "See [the guide][guide].\n\nMore text.\n\n[guide]: howto/mesh.md\n"
        definitions = page_definitions(page)
        self.assertEqual(
            compare("See [the guide][guide].", "Voir [le guide][guide].", definitions), []
        )
        self.assertTrue(compare("See [the guide][guide].", "Voir [le guide][gids].", definitions))

    def test_answer_checked_with_the_references_of_the_page(self):
        from doc_i18n.invariants import page_definitions
        from doc_i18n.translator import _check, parse_answer

        definitions = page_definitions("[guide]: howto/mesh.md\n")
        answer = parse_answer('<block id="0">Voir [le guide][gids].</block>')
        self.assertTrue(_check(["See [the guide][guide]."], answer, definitions))

    def test_math_code_and_roles_of_a_directive_title(self):
        source = "```{plate} The mesh at $t = 1.5$ with `mesh` and {ref}`fig <fig-mesh>`\n:figure: mesh\n\nCaption.\n```"
        good = "```{plate} Le maillage en $t = 1.5$ avec `mesh` et {ref}`fig <fig-mesh>`\n:figure: mesh\n\nLégende.\n```"
        self.assertEqual(compare(source, good), [])
        for bad in (
            good.replace("$t = 1.5$", "$t = 2$"),
            good.replace("`mesh`", "`maillage`"),
            good.replace("<fig-mesh>", "<fig-maillage>"),
        ):
            self.assertTrue(compare(source, bad), bad)

    def test_term_of_a_remark(self):
        self.assertKept(
            "```{remark} A term\nText.\n```",
            "```{remark} Un terme\nTexte.\n```",
            "```{remark}\nTexte.\n```",
        )

    def test_footnote_labels(self):
        source = "A note[^note].\n\n[^note]: Text"
        self.assertEqual(compare(source, "Une note[^note].\n\n[^note]: Texte"), [])
        self.assertTrue(compare(source, "Une note[^other].\n\n[^note]: Texte"))
        self.assertTrue(compare(source, "Une note[^other].\n\n[^other]: Texte"))

    def test_footnote_defined_in_another_block(self):
        from doc_i18n.invariants import page_definitions

        definitions = page_definitions("A note[^note].\n\nMore.\n\n[^note]: Text\n")
        self.assertEqual(compare("A note[^note].", "Une note[^note].", definitions), [])
        self.assertTrue(compare("A note[^note].", "Une note[^other].", definitions))
        self.assertEqual(compare("[^note]: Text", "[^note]: Texte", definitions), [])
        self.assertTrue(compare("[^note]: Text", "[^other]: Texte", definitions))


class PrefixTest(PageCase):
    """What comes before the first block of a page is a block of its own."""

    def test_definition_before_the_first_heading(self):
        en = "[guide]: first.md\n\n# Title\n\nSee [the guide][guide].\n"
        fr = "[guide]: first.md\n\n# Titre\n\nVoir [le guide][guide].\n"
        self.assertEqual(render(parse(en)), en)
        self.assertEqual(parse(en).prefix, "")
        self.assertTrue(parse(en).blocks[0].verbatim)
        self.en.write_text(en)
        self.fr.write_text(fr)
        lock = pairs_of(parse(en), parse(fr))
        self.assertEqual(check_pair(self.tree, "page.md"), [])
        self.fr.write_text(fr.replace("first.md", "second.md"))
        self.assertTrue(check_pair(self.tree, "page.md"))
        self.assertTrue(plan_page(self.tree, "page.md", lock).changes)


if __name__ == "__main__":
    unittest.main()
