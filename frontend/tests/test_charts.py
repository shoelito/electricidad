import pandas as pd

from monitor_frontend.charts import (
    AVERAGE_SERIES,
    PREDICTION_SERIES,
    build_chart_data,
    build_live_chart,
    build_power_chart,
)

INTERVALS = [
    {"interval_start": "2026-11-25T18:03:00Z", "average_power_kw": 0.3},
    {"interval_start": "2026-11-25T18:10:00Z", "average_power_kw": 0.4},
]
PREDICTIONS = [
    {"target_time": "2026-11-25T19:06:00Z", "predicted_power_kw": 1.5, "peak_threshold_kw": 1.2},
]


def test_chart_data_uses_costa_rica_local_time():
    data = build_chart_data(INTERVALS, PREDICTIONS)

    assert data["hora"].tolist() == [
        pd.Timestamp("2026-11-25 12:03"),
        pd.Timestamp("2026-11-25 12:10"),
        pd.Timestamp("2026-11-25 13:06"),
    ]
    assert data["serie"].tolist() == [AVERAGE_SERIES, AVERAGE_SERIES, PREDICTION_SERIES]


def test_no_chart_without_data():
    assert build_power_chart([], []) is None


def test_chart_has_average_prediction_and_threshold_layers():
    chart = build_power_chart(INTERVALS, PREDICTIONS)

    specification = chart.to_dict()
    marks = [layer["mark"]["type"] if isinstance(layer["mark"], dict) else layer["mark"] for layer in specification["layer"]]
    assert marks == ["line", "point", "rule"]


def test_chart_without_predictions_has_no_threshold():
    chart = build_power_chart(INTERVALS, [])

    assert len(chart.to_dict()["layer"]) == 2


def test_live_chart_shows_each_reading_in_local_time():
    readings = [
        {"timestamp": "2026-11-25T18:00:01Z", "power_kw": 0.41},
        {"timestamp": "2026-11-25T18:00:02Z", "power_kw": 0.43},
    ]

    specification = build_live_chart(readings).to_dict()

    rows = next(iter(specification["datasets"].values()))
    assert [row["kw"] for row in rows] == [0.41, 0.43]
    assert rows[0]["hora"].startswith("2026-11-25T12:00:01")
    assert specification["encoding"]["x"]["axis"]["format"] == "%H:%M:%S"


def test_no_live_chart_without_readings():
    assert build_live_chart([]) is None
