"""Supplement the original, immutable corpus with a genuinely ~3-minute passage."""
from pathlib import Path
import json

from bench.metrics import atomic_json, digest


EXTRA = """Trước khi đi ngủ, tôi mở chiếc hộp nhỏ cất trên giá sách. Bên trong vẫn còn vài tấm ảnh cũ, một quyển vở học trò và những lá thư viết bằng nét chữ đã phai. Tôi không nhớ hết từng câu chuyện trong đó, nhưng nhớ rõ cảm giác được ngồi bên cửa sổ, nghe mưa rơi và chờ một người thân trở về. Tôi lấy giấy ra, ghi lại những điều muốn làm trong tháng tới. Danh sách lần này không chỉ có công việc. Tôi dành một dòng cho bữa cơm gia đình, một dòng cho người bạn lâu ngày chưa gặp, và một dòng cho buổi chiều không cần vội vã.

Sáng hôm sau, mẹ chuẩn bị cho tôi một túi quả hái trong vườn. Cha dặn tôi đi đường cẩn thận, rồi đứng bên cổng nhìn theo cho đến khi xe rẽ khỏi con ngõ. Qua cửa kính, tôi thấy làng quê lùi dần sau hàng cây xanh. Thành phố vẫn đang chờ với những việc chưa xong, nhưng tôi không còn nghĩ rằng mình phải giải quyết tất cả trong một ngày. Tôi có thể bắt đầu bằng một việc nhỏ, làm cho tử tế, rồi dành thời gian lắng nghe những người ở bên cạnh. Trước khi xe ra đường lớn, tôi gửi về nhà một tin nhắn ngắn. Cuối tuần tới, con sẽ gọi để nghe cha mẹ kể chuyện khu vườn."""


def corpus():
    base = Path(__file__).with_name("corpus.json")
    original = json.loads(base.read_text(encoding="utf-8"))
    text = original["cases"][-1]["text"] + "\n\n" + EXTRA
    return {
        "schema": 1, "language": "vi", "author": "Astra",
        "reference_policy": original["reference_policy"],
        "supplement_to_sha256": digest(base),
        "reason": "Original long-form WAVs were 128.72/130.36/141.54 seconds, below the ~180-second target.",
        "long_form_target_seconds": 180, "long_form_words": len(text.split()),
        "cases": [{"id": "long_form_180", "category": "long_form",
                   "text": text, "reference": text}],
    }


if __name__ == "__main__":
    result = corpus()
    atomic_json(Path(__file__).with_name("corpus_long.json"), result)
    print(f"Supplemental passage: {result['long_form_words']} words")
