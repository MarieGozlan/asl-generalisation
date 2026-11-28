"""Classes communes à toutes les bases : les 24 lettres statiques de l'alphabet ASL.

J et Z demandent un mouvement : elles sont exclues partout, comme les classes
spécifiques à ASL Alphabet (space, del, nothing). Chaque base nomme ses dossiers
à sa façon ("A", "a", "letter_a"...) : `normalize` ramène tout à une lettre majuscule.
"""

import re

STATIC_LETTERS = [c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in "JZ"]
LETTER_TO_IDX = {c: i for i, c in enumerate(STATIC_LETTERS)}
NUM_CLASSES = len(STATIC_LETTERS)  # 24


def normalize(folder_name: str):
    """Renvoie la lettre (A..Y sans J) correspondant à un nom de dossier, ou None."""
    name = folder_name.strip()
    if len(name) == 1 and name.upper() in LETTER_TO_IDX:
        return name.upper()
    m = re.fullmatch(r"(?:letter|class|sign)?[_\- ]?([a-zA-Z])", name, flags=re.I)
    if m and m.group(1).upper() in LETTER_TO_IDX:
        return m.group(1).upper()
    return None
