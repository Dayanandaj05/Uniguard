"""The RLVS split must be disjoint and ignore the duplicate copy."""

from __future__ import annotations

from pathlib import Path

from scripts.train_cata import rlvs_items


def test_rlvs_split_is_disjoint_and_deduplicated(tmp_path: Path) -> None:
    for copy in ("a", "b"):
        for folder, tag in (("Violence", "V"), ("NonViolence", "NV")):
            d = tmp_path / copy / folder
            d.mkdir(parents=True)
            for i in range(20):
                (d / f"{tag}_{i}.mp4").touch()
    items = rlvs_items(tmp_path)
    names = [p.name for v in items.values() for p, _ in v]
    assert len(names) == len(set(names)) == 40
    assert [len(items[s]) for s in ("train", "val", "test")] == [28, 6, 6]
