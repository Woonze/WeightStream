"""Render the matched timing plot with no external plotting dependencies."""

from statistics import mean

from summarize import ROOT, collect


def main():
    timings = collect("steps.csv", "seconds")
    shared = sorted(timings["production1"].keys() & timings["production2"].keys())
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="398" viewBox="0 0 960 398" role="img">',
        "<title>Seconds per step for two streaming prototypes on an RTX 4060</title>",
        '<rect width="960" height="398" rx="14" fill="#101c2e"/>',
        '<g font-family="Segoe UI,Arial,sans-serif" fill="#cfddec" font-size="16">',
        '<text x="36" y="42" font-size="22" font-weight="bold">Wall time per step</text>',
        '<text x="924" y="41" text-anchor="end">RTX 4060   /   8 GiB   /   lower is better</text>',
    ]

    def x(i):
        return 86 + 838 * i / (len(shared) - 1)

    def y(t):
        return 330 - 4 * t

    for tick in range(0, 61, 15):
        svg.append(
            f'<path d="M80 {y(tick)}h850" stroke="#304058"/><text x="64" y="{y(tick) + 5}" text-anchor="end">{tick}s</text>'
        )
    for i, step in enumerate(shared):
        svg.append(f'<text x="{x(i):.1f}" y="363" text-anchor="middle">{step}</text>')
    svg.append('<text x="22" y="363">Step</text>')
    for name, color, label, left in (
        ("production1", "#a4a8ff", "Earlier stream", 86),
        ("production2", "#56edc1", "Packed stream", 403),
    ):
        series = [timings[name][i] for i in shared]
        points = " ".join(f"{x(i):.1f},{y(t):.1f}" for i, t in enumerate(series))
        svg.append(
            f'<text x="{left}" y="72" fill="{color}">{label}  /  {mean(series):.2f}s mean</text>'
        )
        svg.append(f'<polyline points="{points}" stroke="{color}" stroke-width="3" fill="none"/>')
        for i, t in enumerate(series):
            svg.append(
                f'<circle cx="{x(i):.1f}" cy="{y(t):.1f}" r="4.3" fill="{color}"><title>Step {shared[i]} · {t:.3f}s</title></circle>'
            )
    svg.append("</g></svg>")
    (ROOT.parent / "docs" / "timings.svg").write_text(
        "\n".join(svg) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
