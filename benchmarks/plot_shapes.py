"""Render the two-epoch timing plot, showing inferred bucket labels only where known."""

from analyze_shapes import ROOT, read


def draw():
    rows = read("shape_trace.csv")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="372" viewBox="0 0 1000 372" role="img">',
        "<title>159 measured training steps with second epoch shape estimates</title>",
        '<rect width="1000" height="372" rx="14" fill="#101c2e"/>',
        '<g font-family="Segoe UI,Arial,sans-serif" fill="#d2dfef" font-size="15">',
        '<text x="35" y="39" font-size="22" font-weight="bold">Wall time per step</text>',
        '<text x="966" y="38" text-anchor="end">RTX 4060   /   80 images   /   two epochs</text>',
    ]

    def x(i):
        return 69 + (i - 2) * 5.66

    def y(t):
        return 281 - 3.35 * t

    for t in (0, 20, 40, 60):
        svg.append(
            f'<path d="M66 {y(t)}H970" stroke="#304058"/><text x="55" y="{y(t) + 5}" text-anchor="end">{t}s</text>'
        )
    svg.append(f'<path d="M{x(80.5):.1f} 59V281" stroke="#a8b7d4" stroke-dasharray="4 5"/>')
    for row in rows:
        i = int(row["step"])
        t = float(row["seconds"])
        shape = row["inferred_bucket"]
        color = "#ffbd79" if shape == "1024x1024" else "#63e6c6" if shape else "#91a0c3"
        svg.append(
            f'<rect x="{x(i):.1f}" y="{y(t):.1f}" width="3.9" height="{281 - y(t):.1f}" fill="{color}"><title>Step {i} · {t:.3f}s · {shape or "unknown"}</title></rect>'
        )
    for i in [2, 20, 40, 60, 80, 100, 120, 140, 160]:
        svg.append(f'<text x="{x(i):.1f}" y="306" text-anchor="middle">{i}</text>')
    for left, label, color in (
        (66, "Unknown shape", "#91a0c3"),
        (326, "Inferred portrait", "#63e6c6"),
        (645, "Inferred 1024 × 1024", "#ffbd79"),
    ):
        svg.append(
            f'<circle cx="{left}" cy="341" r="5" fill="{color}"/><text x="{left + 15}" y="346">{label}</text>'
        )
    svg.append("</g></svg>")
    (ROOT.parent / "docs" / "shapes.svg").write_text(
        "\n".join(svg) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    draw()
