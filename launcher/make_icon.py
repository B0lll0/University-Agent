"""Draws the Jarvis app icon (jarvis.png + multi-size jarvis.ico) with Pillow."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
S = 1024  # draw big, scale down for smooth edges


def draw() -> Image.Image:
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    # tile: rounded square, navy -> teal gradient
    grad = Image.new("RGBA", (S, S))
    gd = ImageDraw.Draw(grad)
    for y in range(S):
        t = y / S
        gd.line([(0, y), (S, y)], fill=(int(14 + 10 * t), int(70 + 90 * t), int(120 + 60 * t), 255))
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([24, 24, S - 24, S - 24], radius=230, fill=255)
    img.paste(grad, (0, 0), mask)

    # soft glow behind the head
    glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(glow).ellipse([210, 250, 814, 854], fill=(80, 210, 255, 110))
    img.alpha_composite(glow.filter(ImageFilter.GaussianBlur(60)))

    # ears
    d.rounded_rectangle([180, 470, 260, 660], radius=36, fill=(52, 199, 120))
    d.rounded_rectangle([764, 470, 844, 660], radius=36, fill=(52, 199, 120))
    # head
    d.rounded_rectangle([230, 340, 794, 820], radius=200, fill=(245, 248, 252))
    # face screen
    d.rounded_rectangle([300, 430, 724, 700], radius=130, fill=(16, 32, 52))
    # eyes
    for cx in (420, 604):
        d.ellipse([cx - 62, 500, cx + 62, 624], fill=(70, 230, 140))
        d.ellipse([cx - 22, 520, cx + 18, 560], fill=(235, 255, 245))
    # smile
    d.arc([440, 570, 584, 680], start=20, end=160, fill=(70, 230, 140), width=16)

    # graduation cap
    d.polygon([(512, 150), (850, 280), (512, 410), (174, 280)], fill=(22, 30, 44))
    d.rounded_rectangle([352, 300, 672, 400], radius=30, fill=(22, 30, 44))
    d.line([(800, 262), (800, 430)], fill=(255, 196, 40), width=16)
    d.ellipse([776, 420, 824, 468], fill=(255, 196, 40))
    return img


def main() -> None:
    big = draw()
    big.resize((256, 256), Image.LANCZOS).save(HERE / "jarvis.png")
    big.save(HERE / "jarvis.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print("wrote jarvis.png and jarvis.ico")


if __name__ == "__main__":
    main()
