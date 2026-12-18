import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from le2i_keypoints import fall_span, find_annotation, scene_of


def test_scene_from_folder_names():
    assert scene_of(Path("/in/Coffee_room_01/Videos/video (3).avi")) == "coffee"
    assert scene_of(Path("/in/Lecture room/Videos/video (1).avi")) == "lecture"
    assert scene_of(Path("/in/other/x.avi")) == "unknown"


def test_fall_span_reads_the_first_two_lines(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("45\n80\n1,45,120,80,200,150\n")
    assert fall_span(f) == (45, 80)
    f.write_text("0\n0\n")
    assert fall_span(f) is None
    assert fall_span(tmp_path / "missing.txt") is None


def test_annotation_lookup_prefers_the_same_scene():
    ann = {"home/video (1)": Path("home.txt"), "video (1)": Path("other.txt")}
    assert find_annotation(Path("/in/Home_01/video (1).avi"), ann) == Path("home.txt")
