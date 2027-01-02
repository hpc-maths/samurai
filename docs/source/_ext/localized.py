# Copyright 2018-2027 the samurai's authors
# SPDX-License-Identifier:  BSD-3-Clause

"""The words that the extensions and the page template add, in each language.

The pages themselves are translated in docs/fr; these few words are written by
code, so they are looked up here from the ``language`` of the build. A language
without its own table, or a missing word, falls back to English.
"""

TEXTS = {
    "en": {
        "plate": "Plate {n}",
        "plate_explanation": "Explanation of Plate {n}",
        "plate_scroll": "Scroll sideways to see the whole plate",
        "figure": "Figure",
        "figure_scroll": "Scroll sideways to see the whole figure",
        "definition": "Definition",
        "remark": "Remark",
        "search": "Search the documentation",
        "gallery": "Gallery",
        "course": "Hands-on course",
        "github": "samurai on GitHub",
        "theme": "Toggle Light / Dark / Auto color theme",
        "version": "Documentation version",
        "language": "Language",
    },
    "fr": {
        "plate": "Planche {n}",
        "plate_explanation": "Explication de la planche {n}",
        "plate_scroll": "Faites défiler horizontalement pour voir toute la planche",
        "figure": "Figure",
        "figure_scroll": "Faites défiler horizontalement pour voir toute la figure",
        "definition": "Définition",
        "remark": "Remarque",
        "search": "Rechercher dans la documentation",
        "gallery": "Galerie",
        "course": "Cours pratique",
        "github": "samurai sur GitHub",
        "theme": "Basculer entre les thèmes clair, sombre et automatique",
        "version": "Version de la documentation",
        "language": "Langue",
    },
}


def texts(language):
    """Return all the words of ``language``, English where it has none."""
    return {**TEXTS["en"], **TEXTS.get(language or "en", {})}


def text(language, key, **values):
    """Return one word of ``language``, filled with ``values``."""
    return texts(language)[key].format(**values)
