"""Predicción del próximo intervalo, recalculada con cada envío de lecturas que llega."""

import logging
import threading
from collections.abc import Callable
from datetime import datetime, timedelta

import pandas as pd

from app.config import Settings
from app.ml.features import (
    FORECAST_HORIZON_INTERVALS,
    HISTORY_NEEDED_FOR_FEATURES,
    INTERVAL_DURATION,
    POWER_COLUMN,
    RESAMPLING_INTERVAL,
    build_feature_frame,
    resample_power_series,
)
from app.ml.training import InvalidModelArtifactError, load_model_artifact
from app.repositories.predictions_repository import PredictionsRepository, StoredPrediction
from app.repositories.readings_repository import ReadingsRepository

logger = logging.getLogger(__name__)

KILOWATT_DECIMALS = 3  # precisión de 1 W
# El rango de consulta incluye un segundo extra para que entre la lectura de "ahora mismo".
END_OF_RANGE_MARGIN = timedelta(seconds=1)


class PredictionService:
    def __init__(
        self,
        settings: Settings,
        readings: ReadingsRepository,
        predictions: PredictionsRepository,
        clock: Callable[[], datetime],
    ) -> None:
        self.settings = settings
        self.readings = readings
        self.predictions = predictions
        self.clock = clock
        self._artifact: dict | None = None
        self._artifact_lock = threading.Lock()
        self._coalescing_lock = threading.Lock()
        self._devices_predicting: set[str] = set()
        self._devices_with_newer_data: set[str] = set()

    @property
    def is_model_loaded(self) -> bool:
        return self._artifact is not None

    def load_model(self) -> None:
        """Carga el modelo desde la ruta configurada. Si falta o es inválido, se sigue sin predicciones."""
        model_path = self.settings.model_path
        if not model_path.is_file():
            logger.warning("No existe el modelo en %s; no se harán predicciones", model_path)
            self._set_artifact(None)
            return
        try:
            self._set_artifact(load_model_artifact(model_path))
            logger.info("Modelo cargado desde %s", model_path)
        except InvalidModelArtifactError:
            logger.exception("Modelo inválido en %s", model_path)
            self._set_artifact(None)

    def predict_after_new_readings(self, device_id: str) -> None:
        """Se llama tras cada envío del sensor (en segundo plano, después de responder al ESP32).

        No hay límite de frecuencia, pero los cálculos no se acumulan: si llegan envíos mientras se está
        prediciendo para ese medidor, al terminar se repite una sola vez con los datos más recientes.
        """
        with self._coalescing_lock:
            if device_id in self._devices_predicting:
                self._devices_with_newer_data.add(device_id)
                return
            self._devices_predicting.add(device_id)
        try:
            while True:
                with self._coalescing_lock:
                    self._devices_with_newer_data.discard(device_id)
                self.predict_and_store(device_id, self.clock())
                with self._coalescing_lock:
                    if device_id not in self._devices_with_newer_data:
                        break
        except Exception:
            logger.exception("Falló la predicción para %s", device_id)
        finally:
            with self._coalescing_lock:
                self._devices_predicting.discard(device_id)
                self._devices_with_newer_data.discard(device_id)

    def predict_and_store(self, device_id: str, now: datetime) -> StoredPrediction | None:
        """Predice el promedio (kW) del próximo intervalo de 7 min a partir de los datos recibidos hasta 'now',
        incluido el intervalo en curso. None si no hay modelo o no hay datos recientes."""
        artifact = self._artifact
        if artifact is None:
            return None

        latest_reading = self.readings.latest_measured_at(device_id)
        if latest_reading is None:
            return None
        if now - latest_reading > timedelta(minutes=self.settings.max_minutes_without_data_for_prediction):
            logger.info("Sin datos recientes de %s; se omite la predicción", device_id)
            return None

        history_start = pd.Timestamp(now).floor(RESAMPLING_INTERVAL) - HISTORY_NEEDED_FOR_FEATURES
        interval_averages = self.readings.fetch_interval_averages_dataframe(
            device_id, start=history_start.to_pydatetime(), end=now + END_OF_RANGE_MARGIN
        )
        power_series = resample_power_series(interval_averages)
        features = build_feature_frame(power_series, self.settings.local_timezone)
        latest_features = features.iloc[[-1]]
        if latest_features[POWER_COLUMN].isna().iloc[0]:
            return None

        predicted_power = float(artifact["model"].predict(latest_features[artifact["feature_columns"]])[0])
        peak_threshold = float(artifact["peak_threshold"])
        latest_interval_start = latest_features.index[0]
        prediction = StoredPrediction(
            target_time=(latest_interval_start + FORECAST_HORIZON_INTERVALS * INTERVAL_DURATION).to_pydatetime(),
            made_at=now,
            predicted_power_kw=round(max(predicted_power, 0.0), KILOWATT_DECIMALS),
            peak_threshold_kw=round(peak_threshold, KILOWATT_DECIMALS),
            is_peak=predicted_power > peak_threshold,
        )
        self.predictions.save_prediction(device_id, prediction)
        return prediction

    def _set_artifact(self, artifact: dict | None) -> None:
        with self._artifact_lock:
            self._artifact = artifact
