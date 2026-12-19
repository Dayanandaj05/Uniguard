from src.frontend.relink import later_ids, successors


def box(x):
    return [x, 0, x + 10, 20]


def test_new_id_after_gap_nearby_is_linked():
    n = 40
    a = [box(0) if i < 10 else None for i in range(n)]
    b = [box(3) if 15 <= i < 30 else None for i in range(n)]
    far = [box(200) if 12 <= i < 20 else None for i in range(n)]
    c = [box(5) if 33 <= i else None for i in range(n)]
    links = successors({"fps": 10, "track_ids": [1, 2, 3, 4], "boxes": [a, b, far, c]})
    assert links == {"1": "2", "2": "4"}
    assert later_ids(1, links) == ["2", "4"]
    assert later_ids(3, links) == []


def test_overlapping_or_late_tracks_are_not_linked():
    n = 60
    a = [box(0) if i < 10 else None for i in range(n)]
    overlap = [box(2) if 5 <= i < 20 else None for i in range(n)]
    late = [box(2) if 40 <= i else None for i in range(n)]  # 3 s later at 10 fps
    assert successors({"fps": 10, "track_ids": [1, 2, 3], "boxes": [a, overlap, late]}) == {}
