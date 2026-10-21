"""M2 scoring only. Historical M0/M1 metrics and reports stay unchanged."""
from vieneu_utils.normalize_vi import normalize_vietnamese
from bench.metrics import edit_counts, normalized_text


def spoken_text(text):
    return normalized_text(normalize_vietnamese(text))


def score(reference, hypothesis):
    ref, hyp = spoken_text(reference), spoken_text(hypothesis)
    return {"reference_normalized": ref, "hypothesis_normalized": hyp,
            "short": len(ref.split()) <= 4,
            "characters": edit_counts(ref, hyp), "words": edit_counts(ref.split(), hyp.split())}


def summarize_scores(scores):
    """Micro-average >4 tiếng only; retain short cases in a separate result."""
    def group(items):
        result = {"cases": len(items)}
        for key, unit in (("cer", "characters"), ("wer", "words")):
            denominator = sum(s[unit]["reference_length"] for s in items)
            errors = sum(s[unit]["errors"] for s in items)
            result[key] = errors / denominator if denominator else None
            result[unit] = {"errors": errors, "reference_length": denominator}
        return result
    return {"overall": group([s for s in scores if not s["short"]]),
            "short_le4": group([s for s in scores if s["short"]])}
