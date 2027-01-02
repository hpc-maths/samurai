# Copyright 2018-2027 the samurai's authors
# SPDX-License-Identifier:  BSD-3-Clause

"""Translate blocks with a language model, and check what comes back.

A request carries one page: the blocks to translate, the translation they
replace when there is one, and the whole source page as context. The model
answers with one ``<block id="...">`` element per block. Every answer is checked
against the invariants of its source block; the blocks that fail are asked again
once, with the list of what went wrong, before the page is given up.

Backends:

- ``claude-cli``: the ``claude`` command line, signed in to Claude Code.
- ``anthropic``: the Claude API through the ``anthropic`` package. It reads
  ``ANTHROPIC_API_KEY`` (or an ``ant auth login`` profile).
- ``identity``: returns the source unchanged, for the tests.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess  # nosec B404: runs the claude executable found by shutil.which
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path

from .invariants import Definitions, compare, page_definitions

LANGUAGES = {"en": "English", "fr": "French"}
DEFAULT_MODEL = "claude-opus-5-5"

ANSWER = re.compile(r'<block id="(?P<id>\d+)">\n?(?P<text>.*?)\n?</block>', re.S)


@dataclass
class Job:
    """Blocks to write in the target language.

    ``sources`` are the new source blocks. ``previous`` is the translation they
    replace, empty for new blocks: the model keeps its wording where the source
    did not change.
    """

    sources: list[str]
    previous: list[str]


class TranslationError(RuntimeError):
    """A page that could not be translated: nothing of it is written."""


def glossary_text(path: Path, source: str, target: str) -> str:
    """Return the glossary as lines ``source term -> target term (note)``."""
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    lines = []
    for entry in data.get("term", []):
        line = f"- {entry[source]} -> {entry[target]}"
        if note := entry.get("note"):
            line += f" ({note})"
        lines.append(line)
    for rule in data.get("rule", []):
        if rule.get("lang", target) == target:
            lines.append(f"- {rule['text']}")
    return "\n".join(lines)


def system_prompt(source: str, target: str, glossary: str) -> str:
    """Return the instructions of the translator, the same for every page."""
    src, dst = LANGUAGES[source], LANGUAGES[target]
    return f"""\
You translate the documentation of samurai, a C++ library for adaptive Cartesian \
meshes, multiresolution and finite volume schemes, from {src} into {dst}. Its readers \
are numerical analysts and C++ developers. The pages are MyST Markdown, built by Sphinx.

Write the {dst} that a careful expert would write from scratch: precise, plain and \
idiomatic, never a word-for-word calque. Keep the register and the tone of the source.

Keep unchanged, character for character:
- inline code between backticks and the body of every code fence;
- math between $ or $$, and math directives;
- the name of each role and its target: in {{doc}}`text <target>` translate only the \
text; in {{ref}}`label` change nothing;
- link targets in [text](target), and attributes such as [text]{{.sm-red}};
- the name of a directive and its options (:label:, :figure:, ...), except the values \
of :caption: and :alt:, which are prose; the title after a directive name is prose;
- in a toctree, the page of each entry; a title before <page> is prose;
- substitutions such as {{{{ project }}}}, targets such as (label)=, HTML.

Keep the structure: the same heading level, the same list items, the same paragraphs, \
one sentence per line as in the source. Translate the prose inside directives \
(notes, plates, definitions, remarks). Plate legends start their paragraphs with \
**Fig. 1.**: keep that marker as is.

When a previous translation is given, the source has changed since it was written: \
update it so that it says what the new source says, and keep every sentence the change \
does not touch exactly as it is.

Terminology (use these terms, and never the forms the notes forbid):
{glossary}

Answer with one element per requested block, in order, and nothing else:
<block id="N">
translated block
</block>"""


def request_text(page: str, jobs: list[Job], source: str, target: str) -> tuple[str, list[str]]:
    """Return the user message of a page, and the source block of each requested id."""
    parts = [
        f"The whole {LANGUAGES[source]} page, for context only:",
        "<page>",
        page,
        "</page>",
        "",
    ]
    sources = []
    for number, job in enumerate(jobs, start=1):
        parts.append(f'<task number="{number}">')
        if job.previous:
            parts.append(f'<previous-translation lang="{target}">')
            parts.append("\n\n".join(job.previous))
            parts.append("</previous-translation>")
        for text in job.sources:
            parts.append(f'<block id="{len(sources)}" lang="{source}">')
            parts.append(text)
            parts.append("</block>")
            sources.append(text)
        parts.append("</task>")
    parts.append(
        f"Translate the {len(sources)} blocks into {LANGUAGES[target]}: "
        f"ids 0 to {len(sources) - 1}."
    )
    return "\n".join(parts), sources


def parse_answer(answer: str) -> list[tuple[int, str]]:
    """Return the id and the text of each ``<block id=\"N\">`` element of an answer, in order."""
    return [(int(m.group("id")), m.group("text").strip()) for m in ANSWER.finditer(answer)]


class Translator:
    """Translate the blocks of a page with one backend, and check the answers."""

    def __init__(self, backend: str, glossary: Path, model: str = DEFAULT_MODEL):
        self.backend = backend
        self.glossary = glossary
        self.model = model

    def complete(self, system: str, prompt: str) -> str:
        """Return the answer of the model to one request."""
        if self.backend == "anthropic":
            return _anthropic(self.model, system, prompt)
        if self.backend == "claude-cli":
            return _claude_cli(self.model, system, prompt)
        raise ValueError(f"unknown backend {self.backend!r}")

    def translate(self, page: str, jobs: list[Job], source: str, target: str) -> list[list[str]]:
        """Return the translated blocks of each job, checked against their sources."""
        if not any(job.sources for job in jobs):
            # Nothing to translate: no request.
            return [[] for _ in jobs]
        if self.backend == "identity":
            return [list(job.sources) for job in jobs]
        system = system_prompt(source, target, glossary_text(self.glossary, source, target))
        prompt, sources = request_text(page, jobs, source, target)
        definitions = page_definitions(page)
        answers = parse_answer(self.complete(system, prompt))
        failures = _check(sources, answers, definitions)
        if failures:
            retry = prompt + "\n\nA first answer broke these rules:\n"
            retry += "\n".join(
                f"- block {i}: {problem}"
                for i, problems in failures.items()
                for problem in problems
            )
            retry += "\nAnswer again for every block, fixing them."
            answers = parse_answer(self.complete(system, retry))
            failures = _check(sources, answers, definitions)
        if failures:
            details = "\n".join(
                f"  block {i}:\n" + "\n".join(f"    {p}" for p in problems)
                for i, problems in failures.items()
            )
            raise TranslationError(f"the translation keeps breaking the rules:\n{details}")
        texts = dict(answers)  # _check made each id appear exactly once
        result, k = [], 0
        for job in jobs:
            result.append([texts[k + i] for i in range(len(job.sources))])
            k += len(job.sources)
        return result


def _check(
    sources: list[str], answers: list[tuple[int, str]], definitions: Definitions | None = None
) -> dict[int, list[str]]:
    """Return the problems of each block: every id once, and the invariants kept.

    ``definitions`` holds the definitions of the source page.
    """
    failures: dict[int, list[str]] = {}
    texts: dict[int, list[str]] = {}
    for i, text in answers:
        texts.setdefault(i, []).append(text)
    for i in sorted(texts.keys() - range(len(sources))):
        failures[i] = ["not a block of the request"]
    for i, source in enumerate(sources):
        found = texts.get(i, [])
        if not found:
            failures[i] = ["missing from the answer"]
        elif len(found) > 1:
            failures[i] = [f"answered {len(found)} times"]
        elif problems := compare(source, found[0], definitions):
            failures[i] = problems
    return failures


def _anthropic(model: str, system: str, prompt: str) -> str:
    import anthropic  # docs/tools/requirements-translation.txt, not in samurai-doc

    client = anthropic.Anthropic()
    with client.beta.messages.stream(
        model=model,
        max_tokens=64000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        output_config={"effort": "high"},
        # The instructions and the glossary are the same for every page.
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        message = stream.get_final_message()
    if message.stop_reason == "refusal":
        raise TranslationError(f"the model declined the request (request {message._request_id})")
    if message.stop_reason == "max_tokens":
        raise TranslationError("the answer was cut at max_tokens: split the page")
    return "".join(block.text for block in message.content if block.type == "text")


def _claude_cli(model: str, system: str, prompt: str) -> str:
    claude = shutil.which("claude")
    if claude is None:
        raise TranslationError("the claude command is not on the PATH")
    with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8", delete=False) as f:
        f.write(system)
        system_file = f.name
    try:
        result = subprocess.run(  # nosec B603: fixed argument list, no shell
            [claude, "-p", "--model", model, "--system-prompt-file", system_file, "--tools", ""],
            input=prompt,
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        os.unlink(system_file)
    if result.returncode != 0:
        raise TranslationError(
            f"claude exited with code {result.returncode}: {result.stderr.strip()}"
        )
    return result.stdout
