import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from verify_install import check_files, check_packages


def test_missing_file_is_reported_with_a_reason(tmp_path):
    (tmp_path / "a.pt").write_bytes(b"x")
    res = check_files(tmp_path, {"a.pt": "present", "b.pt": "needed for X"})
    assert res[0][1] is True and res[1][1] is False and "needed for X" in res[1][2]


def test_missing_package_is_a_failure_not_a_crash():
    res = check_packages(["numpy", "definitely_not_a_package_xyz"])
    assert [ok for _, ok, _ in res] == [True, False]
