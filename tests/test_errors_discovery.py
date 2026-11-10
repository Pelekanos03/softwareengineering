from bpm.data_loader import XES_PATH, load_xes, to_pm4py
from bpm.process_discovery import variants_table
from bpm.timestamp_errors import detect_errors, erroneous_event_ids


def test_log_shape(log):
    assert len(log) == 500
    assert log["CaseID"].nunique() == 100


def test_csv_and_xes_agree(log):
    xes = load_xes(XES_PATH)
    assert (log["Timestamp"].fillna("") == xes["Timestamp"].fillna("")).all()


def test_error_counts(log):
    flags = detect_errors(log, include_outliers=False)
    counts = flags.groupby("error_type")["event_id"].nunique().to_dict()
    assert counts == {"MISSING": 5, "LOW_PRECISION": 5, "NEGATIVE_GAP": 5, "ORDER_SWAP": 14}
    assert len(erroneous_event_ids(log)) == 29


def test_negative_gaps_are_fifteen_minutes(log):
    flags = detect_errors(log, include_outliers=False)
    neg = flags[flags.error_type == "NEGATIVE_GAP"]
    assert set(neg["Activity"]) == {"Approve Claim"}
    assert neg["detail"].str.startswith("-15 min").all()


def test_missing_events_are_dropped_for_discovery(log):
    assert len(to_pm4py(log)) == 495
    assert variants_table(to_pm4py(log))["cases"].sum() == 100
