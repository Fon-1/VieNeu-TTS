import pytest

from vieneu_utils.normalize_vi import normalize_vietnamese as normalize
from vieneu_utils import phonemize_text as pt
from bench.m2_metrics import score, summarize_scores


@pytest.mark.parametrize("text,expected", [
    ("0 15 21 105", "không mười lăm hai mươi mốt một trăm linh năm"),
    ("2026", "hai nghìn không trăm hai mươi sáu"),
    ("1.234", "một nghìn hai trăm ba mươi bốn"),
    ("3,5", "ba phẩy năm"), ("2,75", "hai phẩy bảy mươi lăm"),
    ("3.14", "ba phẩy mười bốn"), ("0,05", "không phẩy không năm"),
    ("1.234,5", "một nghìn hai trăm ba mươi bốn phẩy năm"),
    ("1,234.5", "một nghìn hai trăm ba mươi bốn phẩy năm"),
    ("-5", "âm năm"), ("15%", "mười lăm phần trăm"),
    ("120.000đ", "một trăm hai mươi nghìn đồng"),
    ("$25", "hai mươi lăm đô la mỹ"), ("5 EUR", "năm ơ rô"),
    ("Ngày 21/10/2026.", "Ngày hai mươi mốt tháng mười năm hai nghìn không trăm hai mươi sáu."),
    ("2026-10-21", "ngày hai mươi mốt tháng mười năm hai nghìn không trăm hai mươi sáu"),
    ("Ngày 30/04", "Ngày ba mươi tháng tư"),
    ("08:30", "tám giờ ba mươi phút"), ("14h05", "mười bốn giờ năm phút"),
    ("08:30:15", "tám giờ ba mươi phút mười lăm giây"),
    ("Chương IV", "Chương bốn"), ("Phần XII", "Phần mười hai"),
    ("Vitamin C", "Vitamin C"), ("Chương IIII", "Chương IIII"),
    ("TP.HCM", "thành phố Hồ Chí Minh"), ("PGS.TS. An", "phó giáo sư tiến sĩ An"),
    ("THCS", "trung học cơ sở"), ("5kg", "năm ki lô gam"),
    ("60km/h", "sáu mươi ki lô mét một giờ"), ("25m²", "hai mươi lăm mét vuông"),
    ("32°C", "ba mươi hai độ xê"), ("5-7 cm", "năm đến bảy xen ti mét"),
    ("A & B = C", "A và B bằng C"),
    ("[cười] 15% <|emotion_2|>?", "[cười] mười lăm phần trăm <|emotion_2|>?"),
    ("Chào!\n2kg?", "Chào!\nhai ki lô gam?"),
])
def test_expansion_and_idempotency(text, expected):
    assert normalize(text) == expected
    assert normalize(expected) == expected


def test_numeric_expansion_before_sentence_scan():
    chunks, gaps = pt.normalize_to_chunks_v3_with_gaps("Giá 3.14 đô la. TP.HCM rất đẹp!", min_chunk_chars=0)
    assert "ba phẩy mười bốn" in " ".join(chunks)
    assert "thành phố hồ chí minh" in " ".join(chunks).lower()
    assert "3" not in " ".join(chunks)


def test_skip_normalize_still_skips_expansion(monkeypatch):
    class G2P:
        def phonemize_batch(self, texts, **kw):
            return texts
    monkeypatch.setattr(pt, "_get_g2p", G2P)
    assert pt.phonemize_batch(["15%"], skip_normalize=True) == ["15%"]


def test_asr_reference_and_hypothesis_share_number_normalization():
    result = score("Hôm nay là ngày hai mươi mốt tháng mười năm hai nghìn không trăm hai mươi sáu.",
                   "Hôm nay là ngày 21 tháng 10 năm 2026.")
    assert result["characters"]["errors"] == 0
    assert score("Giá vé 120.000 đồng", "Giá vé một trăm hai mươi nghìn đồng")["characters"]["errors"] == 0


def test_short_cases_are_not_in_overall_micro_average():
    good = score("Đây là một câu dài hơn bốn tiếng", "Đây là một câu dài hơn bốn tiếng")
    short = score("Ừ.", "Hãy đăng ký kênh của tôi nhé")
    failed = score("Một câu dài không sinh được âm thanh", "")
    result = summarize_scores([good, short, failed])
    assert result["overall"]["cases"] == 2 and result["short_le4"]["cases"] == 1
    assert result["overall"]["characters"]["errors"] == failed["characters"]["errors"]
    assert result["short_le4"]["cer"] > 1
    assert score("Một hai ba bốn", "")["short"]
    assert not score("Một hai ba bốn năm", "")["short"]


def test_lowercase_words_after_label_are_not_roman_numerals():
    assert normalize("phần vi phạm") == "phần vi phạm"
    assert normalize("tập di cư") == "tập di cư"
    assert normalize("Chương IV") == "Chương bốn"


def test_leading_zero_numbers_are_read_digit_by_digit():
    assert normalize("Gọi 0912") == "Gọi không chín một hai"
