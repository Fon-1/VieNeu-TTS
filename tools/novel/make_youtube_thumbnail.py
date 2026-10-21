import os
from PIL import Image, ImageDraw, ImageFont, ImageFilter

def create_yt_cover():
    width, height = 1920, 1080
    img = Image.new("RGB", (width, height), "#0f172a")
    draw = ImageDraw.Draw(img)

    # Draw dark glowing background gradient
    for y in range(height):
        r = int(15 + (y / height) * 10)
        g = int(23 + (y / height) * 20)
        b = int(42 + (y / height) * 45)
        draw.line([(0, y), (width, y)], fill=(r, g, b))

    # Glowing radial accent circles in center/corners
    for r in range(400, 0, -5):
        alpha = int((1 - r / 400) * 60)
        # Gold/emerald glow
        draw.ellipse([width//2 - r*2, height//2 - r, width//2 + r*2, height//2 + r], fill=(16, 185, 129, alpha))

    # Re-draw clean image with PIL Draw
    img_draw = ImageDraw.Draw(img)

    # Glassmorphism panel in center
    panel_left, panel_top, panel_right, panel_bottom = 260, 160, 1660, 920
    img_draw.rounded_rectangle(
        [panel_left, panel_top, panel_right, panel_bottom],
        radius=30,
        fill=(30, 41, 59),
        outline=(16, 185, 129),
        width=4
    )

    # Try loading Arial or system fonts
    font_large = ImageFont.load_default()
    font_sub = ImageFont.load_default()

    try:
        font_large = ImageFont.truetype("arial.ttf", 72)
        font_mid = ImageFont.truetype("arial.ttf", 48)
        font_sub = ImageFont.truetype("arial.ttf", 36)
        font_badge = ImageFont.truetype("arial.ttf", 28)
    except:
        font_large = font_mid = font_sub = font_badge = ImageFont.load_default()

    # Badges
    img_draw.rounded_rectangle([320, 220, 680, 280], radius=15, fill=(16, 185, 129))
    img_draw.text((340, 232), "🎙 GIỌNG ĐỌC AI NGỌC LINH", fill=(0, 0, 0), font=font_badge)

    img_draw.rounded_rectangle([710, 220, 1140, 280], radius=15, fill=(14, 165, 233))
    img_draw.text((730, 232), "⚡ TRUYỆN AUDIO KHÔNG QUẢNG CÁO", fill=(255, 255, 255), font=font_badge)

    # Title
    img_draw.text((320, 330), "TRUYỆN TIÊN HIỆP ĐẶC SẮC (393 CHƯƠNG)", fill=(248, 250, 252), font=font_large)
    img_draw.text((320, 430), "TRỌN BỘ 200 CHƯƠNG ĐẦU — GIỌNG ĐỌC TRUYỀN CẢM", fill=(148, 163, 184), font=font_mid)

    # Decorative line
    img_draw.line([(320, 520), (1600, 520)], fill=(51, 65, 85), width=3)

    # Details
    img_draw.text((320, 560), "• Định dạng Audio: MP3 128kbps chuẩn HD", fill=(248, 250, 252), font=font_sub)
    img_draw.text((320, 630), "• Phong cách: Đọc Truyện Diễn Cảm (Style doc_truyen)", fill=(248, 250, 252), font=font_sub)
    img_draw.text((320, 700), "• Cập nhật chương mới tự động ngầm 24/7", fill=(248, 250, 252), font=font_sub)

    # Bottom Right Watermark/Logo Box
    img_draw.rounded_rectangle([1240, 750, 1600, 850], radius=16, fill=(16, 185, 129))
    img_draw.text((1270, 782), "▶ PHÁT TẤT CẢ", fill=(0, 0, 0), font=font_mid)

    output_path = r"C:\Users\darky\Downloads\translated_novel\youtube_cover_1080p.png"
    img.save(output_path, quality=95)
    print(f"✅ Created YouTube 1080p Cover Image: {output_path}")

if __name__ == "__main__":
    create_yt_cover()
