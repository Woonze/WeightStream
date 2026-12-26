"""Regenerate the inference figure with only the Python standard library."""

from analyze_inference import ROOT, replay

stats = replay()
labels = ("Original queue", "Fixed queue", "+ Full block cache", "+ Auto placement")
parts = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="416" viewBox="0 0 1040 416" '
    'role="img" aria-labelledby="title description">',
    '<title id="title">Time for one 50-step BF16 render</title>',
    '<desc id="description">Four sequential RTX 4060 trials, 1193 to 665 seconds. '
    'Each PNG matched the reference byte for byte.</desc>',
    '<rect width="1040" height="416" fill="#101d2a" rx="18"/>',
    '<g fill="#f3f8fa" font-family="Segoe UI,Arial,sans-serif">',
    '<text x="34" y="46" font-size="26" font-weight="bold">50 steps, one reference image</text>',
    '<text x="34" y="77" fill="#bed2df" font-size="17">'
    'RTX 4060 8 GiB   /   896 × 1120   /   Euler   /   BF16   /   cached prompt</text>',
    '<g font-size="14" fill="#a2c6d9" letter-spacing="1">',
    '<text x="34" y="117">CONFIGURATION</text><text x="267" y="117">WALL TIME</text>',
    '<text x="823" y="117">STEP¹</text><text x="919" y="117">RESETS</text></g>',
]
for index, (label, row) in enumerate(zip(labels, stats.values())):
    y = 135 + index * 52
    length = 444 * row["wall"] / stats["baseline"]["wall"]
    minutes, seconds = divmod(round(row["wall"]), 60)
    color = ("#849fb8", "#86b7d7", "#7ed3cc", "#60e8bb")[index]
    parts += [
        f'<text x="34" y="{y+22}" font-size="19">{label}</text>',
        f'<rect x="267" y="{y}" width="{length:.1f}" height="28" rx="5" fill="{color}"/>',
        f'<text x="{281+length:.1f}" y="{y+21}" font-size="18" font-weight="bold">'
        f'{minutes}:{seconds:02d}</text>',
        f'<text x="823" y="{y+21}" font-size="18">{row["median"]:.2f}s</text>',
        f'<text x="946" y="{y+21}" font-size="18">{row["resets"]}</text>',
    ]
parts += [
    '<text x="34" y="366" font-size="16" fill="#bed2df">'
    '¹ Median of steps 2–50. Wall time includes startup, the GPU audit and decode.</text>',
    '<text x="34" y="391" font-size="16" fill="#bed2df">'
    'One run per configuration. Cache construction excluded. All four PNGs matched exactly.</text>',
    '</g></svg>',
]
(ROOT.parent / "docs" / "inference.svg").write_text(
    "\n".join(parts) + "\n", encoding="utf-8", newline="\n"
)
