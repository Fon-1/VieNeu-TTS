"""Author-owned Vietnamese evaluation text, not model-generated transcripts."""
from __future__ import annotations

import json
from pathlib import Path


GROUPS = {
    "short": [
        "Chào.", "Vâng.", "Được.", "Không.", "Ừ.", "Xin chào.", "Cảm ơn.", "Tạm biệt.",
        "Xin lỗi.", "Đúng rồi.", "Chờ một chút.", "Mời bạn ngồi.", "Tôi hiểu rồi.",
        "Chúc ngủ ngon.", "Rất vui gặp bạn.", "Hẹn gặp ngày mai.", "Hãy giữ bình tĩnh.",
        "Đừng lo lắng nhé.", "Cẩn thận.", "Thật tuyệt vời.",
    ],
    "numbers": [
        ("Hôm nay là ngày 21/10/2026.", "Hôm nay là ngày hai mươi mốt tháng mười năm hai nghìn không trăm hai mươi sáu."),
        ("Hẹn gặp lúc 08:30 sáng.", "Hẹn gặp lúc tám giờ ba mươi sáng."),
        ("Cuộc họp bắt đầu lúc 14 giờ 05 phút.", "Cuộc họp bắt đầu lúc mười bốn giờ năm phút."),
        ("Giá vé là 120.000 đồng.", "Giá vé là một trăm hai mươi nghìn đồng."),
        ("Tổng cộng 3.500.000 đồng.", "Tổng cộng ba triệu năm trăm nghìn đồng."),
        ("Mức giảm giá là 15%.", "Mức giảm giá là mười lăm phần trăm."),
        ("Nhiệt độ hôm nay là 32 độ C.", "Nhiệt độ hôm nay là ba mươi hai độ xê."),
        ("Bé nặng 3,5 kilôgam.", "Bé nặng ba phẩy năm kilôgam."),
        ("Khoảng cách là 2,75 kilômét.", "Khoảng cách là hai phẩy bảy mươi lăm kilômét."),
        ("Tôi mua 12 quyển vở.", "Tôi mua mười hai quyển vở."),
        ("Lớp học có 45 học sinh.", "Lớp học có bốn mươi lăm học sinh."),
        ("Năm 2031 sẽ có lễ hội lớn.", "Năm hai nghìn không trăm ba mươi mốt sẽ có lễ hội lớn."),
        ("Hạn đăng ký là 01/02/2027.", "Hạn đăng ký là ngày một tháng hai năm hai nghìn không trăm hai mươi bảy."),
        ("Ngày 30/04 là ngày nghỉ.", "Ngày ba mươi tháng tư là ngày nghỉ."),
        ("Tài khoản còn 0 đồng.", "Tài khoản còn không đồng."),
        ("Tốc độ giới hạn là 60 kilômét một giờ.", "Tốc độ giới hạn là sáu mươi kilômét một giờ."),
        ("Gói hàng gồm 101 sản phẩm.", "Gói hàng gồm một trăm linh một sản phẩm."),
        ("Căn phòng rộng 25 mét vuông.", "Căn phòng rộng hai mươi lăm mét vuông."),
        ("Nhiệt độ giảm xuống âm 5 độ.", "Nhiệt độ giảm xuống âm năm độ."),
        ("Chuyến tàu số 28 đã tới.", "Chuyến tàu số hai mươi tám đã tới."),
    ],
    "abbreviations": [
        ("TS. Nguyễn Văn An trình bày báo cáo.", "Tiến sĩ Nguyễn Văn An trình bày báo cáo."),
        ("TP. Hồ Chí Minh có nhiều tuyến xe buýt.", "Thành phố Hồ Chí Minh có nhiều tuyến xe buýt."),
        ("UBND thông báo lịch nghỉ.", "Ủy ban nhân dân thông báo lịch nghỉ."),
        ("PGS. Trần Minh hướng dẫn nghiên cứu.", "Phó giáo sư Trần Minh hướng dẫn nghiên cứu."),
        ("Bệnh viện tiếp nhận BHYT.", "Bệnh viện tiếp nhận bảo hiểm y tế."),
        "Chúng tôi cần kiểm tra mã sản phẩm trước khi giao hàng.",
        "Mã bưu chính phải được ghi rõ trên phong bì.",
        "Ngân hàng yêu cầu xác minh danh tính khách hàng.",
        "Trường trung học phổ thông tổ chức ngày hội hướng nghiệp.",
        "Công ty trách nhiệm hữu hạn vừa mở thêm chi nhánh.",
        "Tổng sản phẩm trong nước tăng so với cùng kỳ.",
        "Thông tin căn cước công dân cần được bảo mật.",
        "Hợp tác xã hỗ trợ người dân bán nông sản.",
        "Ủy ban nhân dân phường tiếp nhận hồ sơ trực tuyến.",
        "Bộ giáo dục và đào tạo công bố lịch thi.",
        "Bác sĩ yêu cầu kiểm tra huyết áp định kỳ.",
        "Kỹ sư phụ trách hệ thống điện của tòa nhà.",
        "Thạc sĩ phụ trách chương trình đào tạo mới.",
        "Giáo sư giải thích kết quả thí nghiệm.",
        "Đại học quốc gia mở rộng chương trình học bổng.",
    ],
    "mixed": [
        "Tôi vừa cập nhật Windows trên laptop.",
        "Bạn hãy mở Microsoft Excel để xem bảng tính.",
        "Chúng tôi dùng Python để xử lý dữ liệu.",
        "Tôi đã gửi email cho khách hàng.",
        "Hãy kiểm tra kết nối Bluetooth.",
        "Bạn cần đăng nhập tài khoản Google.",
        "Ứng dụng này hỗ trợ tiếng Việt và English.",
        "Mời bạn tham gia workshop cuối tuần.",
        "Tôi sẽ đặt một ly coffee không đường.",
        "Nhóm thiết kế đang thảo luận về feedback.",
        "Video này có phụ đề tiếng Việt.",
        "Hãy nhấn nút download để tải báo cáo.",
        "Phiên bản beta vẫn đang được kiểm thử.",
        "Tôi cần reset mật khẩu trước cuộc họp.",
        "Dự án sử dụng GitHub để quản lý mã nguồn.",
        "Welcome to Việt Nam, chúc bạn có chuyến đi vui vẻ.",
        "Thank you, hẹn gặp bạn vào ngày mai.",
        "Chúng tôi sẽ review bản demo vào chiều nay.",
        "Thông báo notification xuất hiện trên màn hình.",
        "Bạn có thể nghe podcast khi đi bộ.",
    ],
    "questions": [
        "Vì sao?", "Thế à?", "Ai đó?", "Đúng không?", "Bạn khỏe không?",
        "Bạn tên gì?", "Mấy giờ rồi?", "Có được không?", "Đi đâu vậy?",
        "Bạn đã ăn sáng chưa?", "Tại sao trời lại mưa?", "Bao giờ chuyến tàu tới?",
        "Chúng ta nên bắt đầu từ đâu?", "Bạn có thể giải thích rõ hơn không?",
        "Nếu ngày mai trời mưa thì chúng ta sẽ làm gì?",
        "Bạn muốn uống trà, cà phê, hay một cốc nước lọc?",
        'Cô ấy hỏi: "Bạn đã sẵn sàng chưa?", rồi nhìn cả lớp.',
        "Thật sao! Tôi không ngờ điều đó lại xảy ra.",
        "Đừng chạy! Phía trước đang có xe đi tới.",
        "Anh nói vậy, nhưng liệu mọi người có đồng ý không?",
    ],
    "long_sentence": [
        "Buổi sáng, khi những tia nắng đầu tiên chiếu qua cửa sổ, bà mở ấm trà và gọi các cháu ra sân để cùng chăm sóc những chậu hoa vừa nở.",
        "Chúng tôi đi qua con đường nhỏ ven sông, nhìn thấy những chiếc thuyền đang trở về bến và nghe tiếng người mua bán vang lên giữa làn gió mát.",
        "Nếu muốn xây dựng một hệ thống đáng tin cậy, nhóm kỹ sư cần kiểm tra từng thay đổi, ghi lại kết quả và thảo luận những giới hạn trước khi phát hành.",
        "Sau khi đọc xong bản báo cáo, người phụ trách đề nghị bổ sung ví dụ thực tế để mọi thành viên trong nhóm có thể hiểu rõ nguyên nhân của vấn đề.",
        "Mặc dù trời mưa khá lớn, các bạn học sinh vẫn đến thư viện đúng giờ, cùng nhau sắp xếp sách và chuẩn bị chương trình kể chuyện cho trẻ nhỏ.",
        "Trước khi lên đường, bạn nên kiểm tra hành lý, giấy tờ tùy thân, lịch trình của chuyến xe và số điện thoại liên hệ trong trường hợp cần giúp đỡ.",
        "Khi những người thợ hoàn thành cây cầu mới, người dân hai bên bờ sông đã tổ chức một buổi gặp mặt giản dị để cảm ơn những đóng góp của cộng đồng.",
        "Tôi muốn dành thêm thời gian cho gia đình nhưng cũng cần hoàn thành công việc đúng hạn nên đã sắp xếp lại lịch sinh hoạt để có những buổi tối thật yên tĩnh.",
        "Một cuốn sách hay không chỉ cung cấp kiến thức mà còn khơi gợi những câu hỏi mới, giúp người đọc nhìn sự việc từ nhiều góc độ khác nhau.",
        "Để tiết kiệm nước, mỗi gia đình có thể kiểm tra đường ống, sửa các vòi bị rò rỉ và tận dụng nước đã dùng phù hợp cho việc tưới cây.",
        "Trong buổi họp, chúng tôi thống nhất rằng chất lượng của sản phẩm phải được đánh giá bằng trải nghiệm thực tế, chứ không chỉ dựa vào một con số đẹp.",
        "Người hướng dẫn nhắc cả nhóm đi chậm, giữ khoảng cách an toàn và không để lại rác trên đường mòn dẫn tới khu rừng phía sau ngọn đồi.",
        "Sau nhiều lần thử nghiệm, đội nghiên cứu nhận ra rằng một thay đổi nhỏ trong cách chuẩn bị dữ liệu có thể ảnh hưởng lớn đến kết quả cuối cùng.",
        "Nếu một người dùng gặp khó khăn khi thao tác, ứng dụng nên đưa ra hướng dẫn rõ ràng và cho phép họ tiếp tục công việc mà không mất dữ liệu.",
        "Cô giáo đọc chậm từng câu, dừng lại ở những dấu hỏi và mời học sinh giải thích vì sao nhân vật trong câu chuyện lại đưa ra quyết định như vậy.",
        "Khu chợ buổi chiều có đủ màu sắc và âm thanh, từ những bó rau xanh, rổ trái cây chín đến tiếng gọi nhau thân thuộc của người bán và người mua.",
        "Chúng ta cần lắng nghe ý kiến khác biệt, kiểm tra bằng chứng một cách cẩn thận và sẵn sàng thay đổi quan điểm khi có thông tin đáng tin cậy hơn.",
        "Bản hướng dẫn mới được viết bằng ngôn ngữ đơn giản để cả người chưa từng sử dụng máy tính cũng có thể thực hiện từng bước mà không phải đoán.",
        "Anh dừng lại trước cổng trường cũ, nhìn hàng cây đã lớn hơn nhiều và nhớ tới những buổi chiều cùng bạn bè chơi đùa trên khoảng sân đầy nắng.",
        "Khi công việc kết thúc, cả nhóm cùng xem lại những gì đã làm, ghi nhận các lỗi còn tồn tại và chuẩn bị một kế hoạch cụ thể cho ngày tiếp theo.",
    ],
}

LONG_FORM = """
Sáng thứ bảy, tôi rời thành phố để trở về thăm ngôi làng bên sông. Chuyến xe đi qua những cánh đồng vừa gặt, qua hàng cây đang thay lá và những mái nhà nhỏ thấp thoáng phía xa. Tôi mở cửa kính, hít một hơi thật sâu và nhận ra mình đã lâu không được nghe tiếng chim rõ đến như vậy. Ở bến xe, mẹ đứng chờ với chiếc nón quen thuộc. Mẹ không hỏi tôi đã làm được bao nhiêu việc, chỉ cười rồi bảo: về nhà ăn cơm đã con.

Con đường dẫn vào làng vẫn nhỏ, nhưng hai bên đã có thêm nhiều luống hoa. Trước sân nhà, cha đang sửa lại chiếc bàn gỗ. Thấy tôi bước vào, cha đặt dụng cụ xuống và chỉ về phía vườn. Cây khế con trồng năm trước đã ra quả rồi, cha nói. Tôi đi vòng qua hiên, chạm nhẹ vào những chiếc lá còn đọng nước. Có những thay đổi rất chậm, đến mức chỉ khi trở về sau một thời gian dài, ta mới nhận ra chúng đã lớn lên cùng năm tháng.

Bữa cơm trưa có rau trong vườn, cá kho và một bát canh nóng. Cả nhà kể những chuyện rất bình thường: hàng xóm vừa có cháu, trường học được sửa mái, cây cầu cuối làng sắp hoàn thành. Tôi kể về công việc, về những buổi họp và những lần phải làm lại một bản thiết kế. Mẹ lắng nghe rồi hỏi: con có còn thời gian nghỉ ngơi không? Câu hỏi ấy đơn giản, nhưng tôi đã im lặng một lúc trước khi trả lời.

Buổi chiều, tôi cùng cha đi dọc bờ sông. Nước chảy chậm dưới ánh nắng, phản chiếu những đám mây trắng. Một nhóm trẻ đang thả diều trên bãi đất rộng. Các em chạy, cười và gọi nhau mỗi khi cánh diều nghiêng xuống. Cha bảo rằng ngày nhỏ tôi cũng từng đứng ở đó, kiên nhẫn buộc lại sợi dây sau mỗi lần thất bại. Tôi bật cười. Có lẽ sự kiên nhẫn không phải điều gì mới, chỉ là đôi khi tôi đã quên mang theo nó vào cuộc sống của mình.

Trên đường về, chúng tôi gặp bác thợ mộc đang đóng cửa xưởng. Bác hỏi tôi có định ở lại đến tối không. Tôi nói rằng chuyến xe cuối vẫn còn sớm, nhưng lần này tôi muốn chậm lại một chút. Bác gật đầu, kể chuyện chiếc ghế vừa sửa xong cho thư viện của làng. Một món đồ cũ, nếu được chăm sóc đúng cách, vẫn có thể phục vụ thêm rất lâu. Tôi nghĩ điều đó cũng đúng với những mối quan hệ mà chúng ta thường xem là luôn sẵn có.

Khi trời tối, cả nhà ngồi ngoài hiên uống trà. Không ai vội mở điện thoại. Chúng tôi nghe tiếng côn trùng trong vườn, tiếng nước chảy dưới mương và tiếng xe xa dần trên đường lớn. Tôi hỏi cha mẹ có muốn lên thành phố chơi một chuyến không. Mẹ nói có chứ, nhưng trước hết con hãy trở về thường xuyên hơn. Tôi nhìn ánh đèn hắt lên những gương mặt quen thuộc và hiểu rằng đôi khi, một lời hẹn giản dị cũng có thể trở thành điều quan trọng nhất trong ngày.
""".strip()


def corpus():
    rows = []
    for category, texts in GROUPS.items():
        assert len(texts) == 20, category
        for index, item in enumerate(texts, 1):
            text, reference = item if isinstance(item, tuple) else (item, item)
            rows.append({"id": f"{category}_{index:02}", "category": category,
                         "text": text, "reference": reference})
    rows.append({"id": "long_form_01", "category": "long_form", "text": LONG_FORM, "reference": LONG_FORM})
    return {
        "schema": 1, "language": "vi", "author": "Astra",
        "reference_policy": "Manual spoken references; NFC/case/punctuation only. Numeric ASR formatting remains visible.",
        "long_form_target_seconds": 180, "long_form_words": len(LONG_FORM.split()),
        "cases": rows,
    }


if __name__ == "__main__":
    path = Path(__file__).with_name("corpus.json")
    if path.exists():
        raise SystemExit("Refusing to replace an existing corpus; review/version it explicitly.")
    path.write_text(json.dumps(corpus(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(path)
