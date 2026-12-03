"""Dashboard en vivo: lecturas segundo a segundo, predicción, alerta de pico, historial y entrenamiento."""

from datetime import UTC, datetime

import streamlit as st

from monitor_frontend.api_client import ApiError, get_api_client
from monitor_frontend.charts import build_live_chart, build_power_chart
from monitor_frontend.formatting import (
    TrainingStatusView,
    describe_device_status,
    describe_model_status,
    describe_prediction,
    describe_training_status,
    format_kilowatts,
)

# El ESP32 envía cada 1–5 s por la red local; el bloque en vivo se refresca a ese ritmo.
LIVE_REFRESH_INTERVAL = "2s"
# La gráfica de 24 h cambia poco de un segundo a otro.
HISTORY_REFRESH_INTERVAL = "60s"
LIVE_WINDOW_SECONDS = 600
# La potencia actual se muestra con precisión de 1 W (3 decimales en kW).
CURRENT_POWER_DECIMALS = 3
# Solo mientras hay un entrenamiento en curso.
TRAINING_POLL_INTERVAL = "3s"
CONFLICT_STATUS_CODE = 409

client = get_api_client()


def show_training_message(view: TrainingStatusView) -> None:
    show_by_level = {"info": st.info, "success": st.success, "warning": st.warning, "error": st.error}
    if view.level:
        show_by_level[view.level](view.message)


@st.fragment(run_every=LIVE_REFRESH_INTERVAL)
def render_live_data(device_id: str) -> None:
    """Lo que cambia con cada envío del sensor: lecturas, potencia actual, predicción y alerta de pico."""
    try:
        device = next((item for item in client.list_devices() if item["device_id"] == device_id), None)
        readings = client.recent_readings(device_id, LIVE_WINDOW_SECONDS)
        summary = client.predictions(device_id)
    except ApiError as error:
        st.error(f"No se pudieron cargar los datos del medidor: {error}")
        return

    prediction = describe_prediction(summary, datetime.now(UTC))
    if prediction.peak_alert_text:
        st.error(prediction.peak_alert_text)

    current_power, predicted_power, sensor_status = st.columns(3, border=True)
    with current_power:
        current_power_text = (
            format_kilowatts(readings[-1]["power_kw"], decimals=CURRENT_POWER_DECIMALS) if readings else "—"
        )
        st.metric("Potencia actual", current_power_text)
        st.caption("Última lectura recibida")
    with predicted_power:
        st.metric("Predicción próximos 7 min", prediction.value_text)
        st.caption(prediction.detail_text)
    with sensor_status:
        status = describe_device_status(device)
        st.metric("Estado del sensor", status.label)
        st.caption(status.detail)

    st.subheader("En vivo: últimos 10 minutos (kW)")
    live_chart = build_live_chart(readings)
    if live_chart is None:
        st.caption("No llegaron lecturas en los últimos 10 minutos.")
    else:
        st.altair_chart(live_chart, width="stretch")


@st.fragment(run_every=HISTORY_REFRESH_INTERVAL)
def render_history(device_id: str) -> None:
    try:
        intervals = client.power_by_interval(device_id)
        summary = client.predictions(device_id)
    except ApiError as error:
        st.error(f"No se pudo cargar el historial: {error}")
        return
    st.subheader("Últimas 24 h: promedios de 7 min (kW)")
    chart = build_power_chart(intervals, summary["history"])
    if chart is None:
        st.caption("No hay lecturas en las últimas 24 h.")
    else:
        st.altair_chart(chart, width="stretch")


@st.fragment(run_every=TRAINING_POLL_INTERVAL)
def render_training_progress() -> None:
    try:
        view = describe_training_status(client.training_status())
    except ApiError as error:
        st.error(f"No se pudo consultar el entrenamiento: {error}")
        return
    if not view.is_running:
        st.rerun()  # terminó: recargar toda la página para mostrar el modelo y la predicción nuevos
    show_training_message(view)


def render_model_section(device_id: str) -> None:
    st.subheader("Modelo de predicción")
    try:
        training_view = describe_training_status(client.training_status())
        model_is_loaded = client.health()["modelo_cargado"]
    except ApiError as error:
        st.error(f"No se pudo consultar el estado del modelo: {error}")
        return

    st.caption(describe_model_status(model_is_loaded))
    if training_view.is_running:
        render_training_progress()
    else:
        show_training_message(training_view)

    train_column, reload_column, _ = st.columns([1, 1, 3])
    if train_column.button("Entrenar modelo", type="primary", disabled=training_view.is_running, width="stretch"):
        try:
            client.start_training(device_id)
        except ApiError as error:
            if error.status_code == CONFLICT_STATUS_CODE:
                st.warning("Ya hay un entrenamiento en curso.")
            else:
                st.error(f"No se pudo iniciar el entrenamiento: {error}")
        else:
            st.rerun()
    if reload_column.button("Recargar modelo", width="stretch"):
        try:
            client.reload_model(device_id)
        except ApiError as error:
            st.error(f"No se pudo recargar el modelo: {error}")
        else:
            st.rerun()


st.title("Monitor eléctrico")

try:
    devices = client.list_devices()
except ApiError as error:
    st.error(f"No se pudo conectar con el backend: {error}")
    st.stop()

if not devices:
    st.info(
        "Sin medidores todavía. Un medidor aparece solo cuando el ESP32 envía su primer lote de lecturas a "
        "`POST /api/lecturas`. Para probar, envíe una lectura desde el **Explorador de la API**."
    )
    st.stop()

with st.sidebar:
    selected_device_id = st.selectbox("Medidor", [device["device_id"] for device in devices])
    if st.button("Actualizar", width="stretch"):
        st.rerun()

render_live_data(selected_device_id)
render_history(selected_device_id)
render_model_section(selected_device_id)
