"""Compare the actual decoded RGB frames and PCM samples of two local H3 outputs."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def fingerprint(video, bin_dir=None):
    def tool(name):
        return str(Path(bin_dir).resolve() / name) if bin_dir else name

    path = str(Path(video).resolve(strict=True))
    streams = json.loads(
        subprocess.check_output(
            [
                tool("ffprobe"),
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,width,height,r_frame_rate,sample_rate,channels",
                "-of",
                "json",
                path,
            ]
        )
    )["streams"]
    if sorted(s["codec_type"] for s in streams) != ["audio", "video"]:
        raise ValueError("Expected one video stream and one audio stream")
    result = {"streams": streams}
    for name, fmt in [
        ("rgb24", ["-an", "-pix_fmt", "rgb24", "-fps_mode", "passthrough", "-f", "rawvideo"]),
        ("pcm16", ["-vn", "-acodec", "pcm_s16le", "-f", "s16le"]),
    ]:
        size = 0
        checksum = hashlib.sha256()
        args = [tool("ffmpeg"), "-nostdin", "-v", "error", "-xerror", "-i", path, *fmt, "-"]
        with subprocess.Popen(args, stdout=subprocess.PIPE) as proc:
            for chunk in iter(lambda: proc.stdout.read(1024**2), b""):
                size += len(chunk)
                checksum.update(chunk)
            if proc.wait() or not size:
                raise RuntimeError(f"Unable to decode {name}")
        result[name] = {"size": size, "sha256": checksum.hexdigest()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first")
    parser.add_argument("second")
    parser.add_argument("--bin-dir", help="Directory holding ffmpeg and ffprobe")
    args = parser.parse_args()
    if Path(args.first).samefile(args.second):
        parser.error("Choose different output files")
    results = [fingerprint(p, args.bin_dir) for p in (args.first, args.second)]
    print(json.dumps(results, indent=2))
    if results[0] != results[1]:
        raise SystemExit("Decoded streams differ")
    print("Matching stream formats, RGB24 and PCM16")


if __name__ == "__main__":
    main()
