"""Regenerate the README chart from the published counts in Fig. 6e and Table V."""

from pathlib import Path

CHOICES = (
    ("ACPD", 220, "#21643E"),
    ("LU-Net", 50, "#1565B5"),
    ("SS-hybrid", 23, "#C75216"),
    ("Raw noisy", 7, "#606B79"),
)


def render_svg() -> str:
    total = sum(count for _, count, _ in CHOICES)
    left, width = 162, 480
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="880" height="424" '
        'viewBox="0 0 880 424" role="img" aria-labelledby="title desc">',
        '<title id="title">Physicians’ preferences for auscultation review</title>',
        '<desc id="desc">Single-blind forced choice, 3 physicians × 100 clips. '
        + ", ".join(f"{name} {count}/{total}" for name, count, _ in CHOICES)
        + ".</desc>",
        '<rect width="880" height="424" fill="white"/>',
        '<g font-family="Arial, Helvetica, sans-serif" font-size="25" fill="#152D47">',
        '<text x="24" y="45" font-size="34" font-weight="bold">'
        'Physicians’ preferences for auscultation review</text>',
        '<text x="24" y="84" fill="#46596B">'
        'Single-blind forced choice · 3 physicians × 100 clips</text>',
    ]
    for percent in range(0, 101, 20):
        x = left + width * percent // 100
        parts += [
            f'<path d="M{x} 112V376" stroke="#D9E2EA" stroke-width="2"/>',
            f'<text x="{x}" y="407" text-anchor="middle" fill="#46596B">{percent}%</text>',
        ]
    for index, (name, count, color) in enumerate(CHOICES):
        y = 145 + index * 66
        share = count / total
        parts += [
            f'<text x="{left - 18}" y="{y + 9}" text-anchor="end">{name}</text>',
            f'<rect x="{left}" y="{y - 18}" width="{width * share:.2f}" '
            f'height="36" fill="{color}"/>',
            f'<text x="741" y="{y + 9}" text-anchor="end" font-weight="bold">{share:.1%}</text>',
            f'<text x="858" y="{y + 9}" text-anchor="end" fill="#46596B">({count}/{total})</text>',
        ]
    return "\n".join([*parts, "</g>", "</svg>", ""])


if __name__ == "__main__":
    output = Path(__file__).resolve().parents[1] / "assets" / "listening_preferences.svg"
    output.write_text(render_svg(), encoding="utf-8", newline="\n")
