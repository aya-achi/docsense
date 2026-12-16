"""Route a document with the class predicted by the classifier: extract the fields, or send it to a person.

The classifier was trained on RVL-CDIP, which has no "receipt" class. The classes accepted for extraction are chosen
on validation (scripts/route_documents.py) from two kinds of documents:
- SROIE receipts, which must be extracted: a receipt sent to a person is an error ("receipt flagged");
- RVL-CDIP documents, which are not receipts and must be sent to a person ("other document extracted"). The RVL-CDIP
  "invoice" class holds real invoices, which may be extracted: they are never counted as errors.
"""

INVOICE = "invoice"


def route(label, accepted):
    """'extract' if the predicted class is accepted, else 'review' (not extracted, a person looks at it)."""
    return "extract" if label in accepted else "review"


def errors(sroie_labels, rvl_pairs, accepted):
    """Error rates of a set of accepted classes.

    sroie_labels: predicted classes of receipts. rvl_pairs: (true class, predicted class) of RVL-CDIP documents.
    """
    flagged = sum(route(p, accepted) == "review" for p in sroie_labels)
    others = [p for true, p in rvl_pairs if true != INVOICE]
    invoices = [p for true, p in rvl_pairs if true == INVOICE]
    extracted = sum(route(p, accepted) == "extract" for p in others)
    return {
        "receipts": len(sroie_labels),
        "receipts_flagged": flagged,
        "receipts_flagged_rate": flagged / len(sroie_labels),
        "other_documents": len(others),
        "other_documents_extracted": extracted,
        "other_documents_extracted_rate": extracted / len(others),
        "invoices": len(invoices),
        "invoices_extracted": sum(route(p, accepted) == "extract" for p in invoices),
    }


def choose_accepted(sroie_labels, rvl_pairs):
    """Accepted classes with the smallest sum of the two error rates (both errors weigh the same).

    Candidates: the classes predicted for receipts, added one by one from the most frequent. A class predicted for no
    receipt can only let other documents through, so it is never a candidate. On a tie, the smaller set is kept.
    """
    by_count = sorted(set(sroie_labels), key=lambda c: (-sroie_labels.count(c), c))
    best, best_cost = set(), None
    for n in range(len(by_count) + 1):
        accepted = set(by_count[:n])
        e = errors(sroie_labels, rvl_pairs, accepted)
        cost = e["receipts_flagged_rate"] + e["other_documents_extracted_rate"]
        if best_cost is None or cost < best_cost:
            best, best_cost = accepted, cost
    return sorted(best)
