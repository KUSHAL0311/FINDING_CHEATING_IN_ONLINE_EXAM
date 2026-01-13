#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
WebM → MKV Batch Converter
--------------------------
Converts all .webm videos in a given input folder to .mkv format using FFmpeg.

Usage Example:
    python webm_to_mkv.py --input "input_videos" --output "output_videos"
"""

import os
import argparse
import subprocess

def convert_all_webm(input_dir, output_dir, ffmpeg_path):
    """Converts all .webm files in the input directory to .mkv format."""
    if not os.path.exists(input_dir):
        print(f"❌ Input directory not found: {input_dir}")
        return

    os.makedirs(output_dir, exist_ok=True)

    # Check FFmpeg path
    if not os.path.isfile(ffmpeg_path):
        print(f"❌ FFmpeg not found at: {ffmpeg_path}")
        print("👉 Please provide the correct path using --ffmpeg or update the default in the script.")
        return

    # List all .webm files
    webm_files = [f for f in os.listdir(input_dir) if f.lower().endswith(".webm")]

    if not webm_files:
        print("⚠️ No .webm files found in the input directory.")
        return

    print(f"🎥 Found {len(webm_files)} .webm videos to convert...\n")

    for filename in webm_files:
        input_video = os.path.join(input_dir, filename)
        output_video = os.path.join(output_dir, os.path.splitext(filename)[0] + ".mkv")

        # ✅ Skip if already converted
        if os.path.exists(output_video):
            print(f"⏩ Skipping (already exists): {filename}")
            continue

        print(f"➡️ Converting: {filename}")

        try:
            subprocess.run([
                ffmpeg_path,
                '-i', input_video,
                '-c:v', 'libx264',
                '-c:a', 'aac',
                '-r', '30',
                '-strict', 'experimental',
                '-preset', 'ultrafast',
                output_video
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
            print(f"✅ Saved: {output_video}\n")

        except subprocess.CalledProcessError:
            print(f"❌ Failed to convert: {filename}\n")

    print("🏁 Conversion process completed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert all .webm videos in a folder to .mkv format using FFmpeg")
    parser.add_argument("--input", required=True, help="Input folder containing .webm videos")
    parser.add_argument("--output", required=True, help="Output folder for converted .mkv videos")
    parser.add_argument(
        "--ffmpeg",
        default="C:\\Program Files\\ffmpeg\\bin\\ffmpeg.exe",
        help="Path to ffmpeg executable (default: 'C:\\Program Files\\ffmpeg\\bin\\ffmpeg.exe')"
    )
    args = parser.parse_args()

    convert_all_webm(args.input, args.output, args.ffmpeg)
