"""Split the receipts between shops already seen during the training and new ones."""

from docsense.extract.matching import compact


def is_seen(rows, known_rows):
    """For each row: is its annotated company also the company of a known row?

    Names are compared on their letters and digits only, as in the evaluation.
    """
    known = {compact(r["company"])[0] for r in known_rows} - {""}
    return [compact(r["company"])[0] in known for r in rows]
