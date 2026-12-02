from datetime import UTC, datetime, timedelta

import joblib
import pytest

from app.ml.synthetic_data import generate_synthetic_readings
from app.ml.training import InvalidModelArtifactError, load_model_artifact, save_model_artifact
from app.repositories.readings_repository import StoredReading
from tests.conftest import FIXED_NOW, TEST_DEVICE_ID, build_reading_batch

# FIXED_NOW = 18:07 UTC cae en el intervalo de 7 min 18:03–18:10 (en curso); el próximo empieza a las 18:10.
CURRENT_INTERVAL_START = datetime(2026, 11, 25, 18, 3, tzinfo=UTC)
NEXT_INTERVAL_START = datetime(2026, 11, 25, 18, 10, tzinfo=UTC)


def store_recent_synthetic_readings(app_context, days: int = 2, end: datetime = FIXED_NOW) -> None:
    readings = generate_synthetic_readings(end - timedelta(days=days), days=days)
    app_context.devices.ensure_device_exists(TEST_DEVICE_ID, end)
    app_context.readings.insert_readings(
        TEST_DEVICE_ID,
        [StoredReading(row.measured_at.to_pydatetime(), row.power_kw) for row in readings.itertuples()],
        received_at=end,
    )


@pytest.fixture
def loaded_model(app_context, trained_result, settings):
    save_model_artifact(trained_result.artifact, settings.model_path)
    app_context.prediction_service.load_model()
    assert app_context.prediction_service.is_model_loaded


def test_without_model_no_prediction_is_made(app_context):
    store_recent_synthetic_readings(app_context)

    assert app_context.prediction_service.predict_and_store(TEST_DEVICE_ID, FIXED_NOW) is None


def test_prediction_targets_the_next_interval_using_the_current_one(app_context, loaded_model):
    store_recent_synthetic_readings(app_context)

    prediction = app_context.prediction_service.predict_and_store(TEST_DEVICE_ID, FIXED_NOW)

    assert prediction is not None
    assert prediction.target_time == NEXT_INTERVAL_START  # 7 min después del intervalo en curso
    assert prediction.predicted_power_kw >= 0
    assert prediction.is_peak == (prediction.predicted_power_kw > prediction.peak_threshold_kw)
    stored = app_context.predictions.list_predictions(TEST_DEVICE_ID, since=FIXED_NOW - timedelta(days=1))
    assert stored == [prediction]


def test_prediction_changes_as_new_readings_arrive_in_the_current_interval(app_context, loaded_model):
    store_recent_synthetic_readings(app_context, end=CURRENT_INTERVAL_START)
    first_reading_of_interval = [StoredReading(CURRENT_INTERVAL_START + timedelta(seconds=10), 0.3)]
    app_context.readings.insert_readings(TEST_DEVICE_ID, first_reading_of_interval, received_at=FIXED_NOW)
    first = app_context.prediction_service.predict_and_store(TEST_DEVICE_ID, CURRENT_INTERVAL_START + timedelta(seconds=30))

    surge = [StoredReading(CURRENT_INTERVAL_START + timedelta(seconds=second), 3.0) for second in range(60, 120)]
    app_context.readings.insert_readings(TEST_DEVICE_ID, surge, received_at=FIXED_NOW)
    second = app_context.prediction_service.predict_and_store(TEST_DEVICE_ID, CURRENT_INTERVAL_START + timedelta(seconds=120))

    assert first.target_time == second.target_time == NEXT_INTERVAL_START
    assert second.predicted_power_kw != first.predicted_power_kw
    assert len(app_context.predictions.list_predictions(TEST_DEVICE_ID, since=FIXED_NOW)) == 1  # se reemplaza


def test_no_prediction_when_sensor_stopped_sending(app_context, loaded_model):
    store_recent_synthetic_readings(app_context, end=FIXED_NOW - timedelta(hours=2))

    assert app_context.prediction_service.predict_and_store(TEST_DEVICE_ID, FIXED_NOW) is None


def test_each_new_batch_triggers_a_prediction(client, app_context, loaded_model):
    store_recent_synthetic_readings(app_context, end=FIXED_NOW - timedelta(seconds=5))

    response = client.post("/api/lecturas", json=build_reading_batch([FIXED_NOW - timedelta(seconds=1)], power_kw=0.4))

    assert response.status_code == 201
    stored = app_context.predictions.list_predictions(TEST_DEVICE_ID, since=FIXED_NOW)
    assert [prediction.target_time for prediction in stored] == [NEXT_INTERVAL_START]
    assert stored[0].made_at == FIXED_NOW


def test_duplicate_batch_does_not_trigger_a_prediction(client, app_context, monkeypatch):
    calls = []
    monkeypatch.setattr(app_context.prediction_service, "predict_after_new_readings", calls.append)
    batch = build_reading_batch([FIXED_NOW - timedelta(seconds=1)])

    client.post("/api/lecturas", json=batch)
    client.post("/api/lecturas", json=batch)

    assert calls == [TEST_DEVICE_ID]


def test_batches_arriving_during_a_prediction_are_coalesced_into_one_extra_run(app_context, monkeypatch):
    service = app_context.prediction_service
    runs = []

    def predict_while_more_batches_arrive(device_id, now):
        runs.append(now)
        if len(runs) == 1:
            service.predict_after_new_readings(device_id)  # llegan dos envíos mientras se calcula
            service.predict_after_new_readings(device_id)

    monkeypatch.setattr(service, "predict_and_store", predict_while_more_batches_arrive)

    service.predict_after_new_readings(TEST_DEVICE_ID)

    assert len(runs) == 2  # el cálculo original y una sola repetición con los datos nuevos


def test_prediction_errors_do_not_break_ingestion(client, app_context, monkeypatch):
    def explode(device_id, now):
        raise RuntimeError("fallo interno")

    monkeypatch.setattr(app_context.prediction_service, "predict_and_store", explode)

    response = client.post("/api/lecturas", json=build_reading_batch([FIXED_NOW - timedelta(seconds=1)]))

    assert response.status_code == 201
    app_context.prediction_service.predict_after_new_readings(TEST_DEVICE_ID)  # puede volver a ejecutarse


def test_missing_model_file_leaves_service_without_model(app_context):
    app_context.prediction_service.load_model()

    assert not app_context.prediction_service.is_model_loaded


def test_model_trained_for_another_horizon_is_rejected(trained_result, tmp_path):
    old_model_path = tmp_path / "modelo_63_min.joblib"
    joblib.dump({**trained_result.artifact, "forecast_horizon_intervals": 9}, old_model_path)

    with pytest.raises(InvalidModelArtifactError, match="otro horizonte"):
        load_model_artifact(old_model_path)


def test_reload_endpoint_loads_model_and_returns_prediction(client, app_context, trained_result, settings):
    store_recent_synthetic_readings(app_context)
    save_model_artifact(trained_result.artifact, settings.model_path)

    response = client.post("/api/modelo/recargar", params={"device_id": TEST_DEVICE_ID})

    assert response.status_code == 200
    summary = response.json()
    assert summary["modelo_cargado"] is True
    assert summary["latest"] is not None
    assert summary["history"] == [summary["latest"]]
    assert client.get("/api/salud").json()["modelo_cargado"] is True
