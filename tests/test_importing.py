"""A user's own video file is made into what the pipeline expects."""
import shutil
import subprocess

import pytest

from frctrack.ingest.importing import conversion, import_video, probe

PLAIN = {"width": 1280, "height": 720, "codec": "h264", "fps": 59.94, "steady": True, "turned": False, "suffix": ".mp4"}


def test_only_unsuitable_videos_are_converted():
    assert conversion(PLAIN) is None
    for change in ({"height": 1080}, {"height": 480}, {"codec": "hevc"}, {"suffix": ".mkv"}, {"steady": False},
                   {"fps": 120.0}, {"turned": True}):
        args = conversion(PLAIN | change)
        assert args is not None and "scale=-2:720:flags=lanczos,format=yuv420p" in args
    assert conversion(PLAIN | {"fps": 120.0})[conversion(PLAIN | {"fps": 120.0}).index("-r") + 1] == "60"
    args = conversion(PLAIN | {"height": 480, "fps": 29.97})
    assert args[args.index("-r") + 1] == "30"


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg not installed")
def test_a_small_file_comes_out_720_rows_and_the_original_is_left_alone(tmp_path):
    source = tmp_path / "phone video.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=30:duration=1",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source)], check=True)
    before = source.read_bytes()
    dest = tmp_path / "videos" / "2026test_qm1.mp4"
    assert import_video(source, dest).startswith("converted from 640x360")
    info = probe(dest)
    assert (info["width"], info["height"], info["codec"], round(info["fps"])) == (1280, 720, "h264", 30)
    assert source.read_bytes() == before and [f.name for f in dest.parent.iterdir()] == [dest.name]
    assert import_video(dest, dest.with_name("again.mp4")) == "copied as it is"


def test_a_file_that_is_no_video_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        import_video(tmp_path / "nothing.mp4", tmp_path / "out.mp4")
