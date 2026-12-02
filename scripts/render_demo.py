"""Render recorded terminal events to MP4; needs Pillow and imageio-ffmpeg."""

import argparse
import json
import math
from pathlib import Path
import re
import textwrap

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--font", type=Path, required=True, help="Monospace font with Cyrillic glyphs")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must not exist")
    events = [json.loads(line) for line in args.recording.read_text().splitlines()]
    duration, fps = events[-1]["t"], 10
    width, height = 1600, 896
    body = ImageFont.truetype(str(args.font), 18)
    heading = ImageFont.truetype(str(args.font), 26)
    small = ImageFont.truetype(str(args.font), 15)
    ansi = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
    writer = imageio_ffmpeg.write_frames(str(args.output), (width, height), fps=fps,
                                        codec="libx264", quality=8, ffmpeg_log_level="error",
                                        output_params=["-movflags", "+faststart"])
    writer.send(None)
    cursor, lines, title = 0, [], "Запись демонстрации"
    try:
        for frame_number in range(math.ceil(duration * fps) + 1):
            elapsed = frame_number / fps
            while cursor < len(events) and events[cursor]["t"] <= elapsed:
                event = events[cursor]
                if event["kind"] in ("command", "summary"):
                    lines, title = [], event["title"]
                for line in ansi.sub("", event["text"]).replace("\r", "").splitlines():
                    for part in textwrap.wrap(line, width=139, replace_whitespace=False, drop_whitespace=False) or [""]:
                        lines.append((event["kind"], part))
                cursor += 1
            frame = Image.new("RGB", (width, height), "#111827")
            draw = ImageDraw.Draw(frame)
            draw.text((28, 22), "КТ2 · Ray: акторы и восстановление · команда 10", font=heading, fill="#f1f5f9")
            draw.text((28, 64), title, font=body, fill="#67e8f9")
            draw.line((28, 100, width - 28, 100), fill="#334155", width=2)
            for index, (kind, line) in enumerate(lines[-30:]):
                color = "#86efac" if kind in ("command", "summary") or line.startswith("PASS") else "#e2e8f0"
                draw.text((28, 118 + 23 * index), line, font=body, fill=color)
            draw.text((28, height - 51), "Реальные команды и вывод · без ускорения · паузы для чтения", font=small, fill="#94a3b8")
            draw.text((width - 210, height - 51), f"{min(elapsed, duration):04.1f} / {duration:.1f} s", font=small, fill="#94a3b8")
            draw.rectangle((0, height - 6, int(width * min(elapsed / duration, 1)), height), fill="#22d3ee")
            writer.send(frame.tobytes())
        frame.save(args.output.with_suffix(".png"))
    finally:
        writer.close()
    print(json.dumps({"video": str(args.output), "seconds": duration, "fps": fps,
                      "size": [width, height], "recording": str(args.recording)}, indent=2))


if __name__ == "__main__":
    main()
