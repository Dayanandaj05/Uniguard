from src.app.ui_helpers import evidence_file, fmt_ids, top_level


def test_fmt_ids():
    assert fmt_ids(None) == "no one singled out"
    assert fmt_ids("None") == "no one singled out"
    assert fmt_ids("5") == "ID 5"
    assert fmt_ids("45,6") == "IDs 45 and 6"
    assert fmt_ids("1,2,3") == "IDs 1, 2 and 3"


def test_top_level_counts_alerts_as_well_as_windows():
    windows = [{"level": "Normal"}]
    assert top_level({"windows": windows, "alerts": []}) == "Normal"
    assert top_level({"windows": windows, "alerts": [{"level": "Potential"}]}) == "Potential"
    assert top_level({"windows": [{"level": "Critical"}], "alerts": []}) == "Critical"
    assert top_level({"windows": [], "alerts": []}) == "Normal"


def test_evidence_file_finds_moved_runs(tmp_path):
    (tmp_path / "evidence").mkdir()
    real = tmp_path / "evidence" / "alert_0.mp4"
    real.write_bytes(b"x")
    assert evidence_file(tmp_path, "/old/place/evidence/alert_0.mp4") == real
    assert evidence_file(tmp_path, str(real)) == real
    assert evidence_file(tmp_path, "/old/place/evidence/missing.mp4") is None
    assert evidence_file(tmp_path, None) is None


def test_fmt_ids_names_later_ids():
    from src.app.ui_helpers import fmt_ids
    assert fmt_ids("1", {"1": ["11"]}) == "ID 1 (likely later ID 11)"
    assert fmt_ids("4,6", {"6": ["9"]}) == "IDs 4 and 6 (likely later ID 9)"


def test_module_label_uses_field_or_infers_from_category():
    from src.app.ui_helpers import module_label

    assert module_label({"module": "Violence", "category": "fall"}) == "Violence"
    assert module_label({"category": "fall"}) == "Distress"  # runs saved before alerts carried a module
    assert module_label({"category": "violence"}) == "Violence"
    assert module_label({"category": "Stealing"}) == "Suspicious activity"
    assert module_label({}) == "Alert"


def test_telegram_message_names_the_module():
    from src.actions.telegram import format_alert_message

    first = format_alert_message({"level": "Critical", "category": "fall", "track_id": "1"}).splitlines()[0]
    assert first == "[UniGuard Critical] Distress: fall"


def test_changing_clip_or_upload_forgets_the_shown_run():
    from src.app.ui_helpers import forget_stale_run

    state = {"source": ("a.avi", None), "run": "runs/1", "recorded": True}
    forget_stale_run(state, ("a.avi", None))
    assert state["run"] == "runs/1"  # same choice: the result stays
    forget_stale_run(state, ("b.avi", None))
    assert "run" not in state and "recorded" not in state
    state["run"] = "runs/2"
    forget_stale_run(state, ("b.avi", "upload-1"))
    assert "run" not in state


def test_results_screen_shows_no_model_left_out_of_the_demo():
    from src.app.ui_helpers import demo_results

    rows, note = demo_results({"rows": [{"model": "A (in this demo)"}, {"model": "B (NOT in the demo: whole videos only)"}],
                               "note": "Rows marked NOT in the demo are research results. Lists had been scored before."})
    assert [r["model"] for r in rows] == ["A (in this demo)"]
    assert note == "Lists had been scored before."


def test_prepared_clips_are_in_number_order_and_clip_6_matches_the_model():
    from src.app.ui_helpers import clip_label, clip_order

    names = ["2_fall.mp4", "1_cafe.avi", "6_x.avi", "3_shop.mp4"]
    assert sorted(names, key=clip_order) == ["1_cafe.avi", "2_fall.mp4", "3_shop.mp4", "6_x.avi"]
    assert clip_label("6_missed_fight_failure_case", False) == "6 missed fight failure case"
    assert clip_label("6_missed_fight_failure_case", True) == "6 fight the previous model missed"


def test_violence_reason_when_nobody_is_singled_out():
    from src.app.ui_helpers import violence_reason

    assert violence_reason(0.962, (None, None)) == (
        "The violence model scored this 5-second window 0.96. No one is singled out: nobody was tracked long enough.")
    assert "people named (ID 10)" in violence_reason(0.95, ("10", None))


def test_score_chart_time_axis_has_short_labels(tmp_path):
    """A one-window clip used to label its time axis 5.000000."""
    from src.app.dashboard import score_chart

    result = {"fps": 30.0, "windows": [{"end_frame": 150, "violence_score": 0.9}]}
    assert score_chart(result, tmp_path).to_dict()["encoding"]["x"]["axis"]["format"] == ".1f"


def test_results_note_drops_the_finished_overnight_message():
    from src.app.ui_helpers import demo_results

    assert demo_results({"rows": [], "note": "Work in progress: larger models are training overnight; "
                                             "their results are not included here."}) == ([], "")
