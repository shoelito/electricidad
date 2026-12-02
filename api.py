"""Script para enviar lotes de lecturas con múltiples timestamps a POST /api/lecturas."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import random
import time
from urllib import error, request

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_DEVICE_ID = "medidor-01"
MAX_READINGS_PER_BATCH = 500
MAX_POWER_KW = 25.0


def generar_lecturas(
    cantidad: int = 10,
    paso_segundos: int = 1,
    potencia_base_kw: float = 0.41,
    variacion_kw: float = 0.08,
    fin_utc: datetime | None = None,
) -> list[dict[str, float | str]]:
    """Genera una lista cronológica de lecturas válidas (timestamp UTC + power_kw)."""
    if cantidad < 1:
        raise ValueError("La cantidad de lecturas debe ser al menos 1.")
    if paso_segundos < 1:
        raise ValueError("El paso en segundos debe ser al menos 1.")

    # Se usa la hora actual en UTC para cumplir con la ventana válida del backend (-7 días a +120 s).
    fin = (fin_utc or datetime.now(timezone.utc)).replace(microsecond=0)
    inicio = fin - timedelta(seconds=paso_segundos * (cantidad - 1))

    lecturas: list[dict[str, float | str]] = []
    potencia = potencia_base_kw
    for indice in range(cantidad):
        instante = inicio + timedelta(seconds=indice * paso_segundos)
        potencia = max(0.0, min(MAX_POWER_KW, potencia + random.uniform(-variacion_kw, variacion_kw)))
        lecturas.append(
            {
                "power_kw": round(potencia, 3),
                "timestamp": instante.strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )
    return lecturas


def enviar_lote(
    base_url: str,
    device_id: str,
    lecturas: list[dict[str, float | str]],
    reintentos: int = 2,
    timeout: float = 10.0,
) -> dict:
    """Envía un lote (máx. 500 lecturas) a POST /api/lecturas."""
    url = f"{base_url.rstrip('/')}/api/lecturas"
    payload = {"device_id": device_id, "lecturas": lecturas}
    body = json.dumps(payload).encode("utf-8")

    for intento in range(reintentos + 1):
        req = request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return {"status": resp.status, "body": data}
        except error.HTTPError as exc:
            detalle = exc.read().decode("utf-8", errors="replace")
            # 4xx: error de datos o formato, no reintentar según el contrato de la API.
            if 400 <= exc.code < 500:
                raise RuntimeError(f"Error {exc.code} (no reintentar): {detalle}") from exc
            if intento == reintentos:
                raise RuntimeError(f"Error {exc.code} tras {reintentos + 1} intentos: {detalle}") from exc
        except error.URLError as exc:
            if intento == reintentos:
                raise RuntimeError(f"Error de red conectando a {url}: {exc.reason}") from exc

        time.sleep(1.0 * (intento + 1))

    raise RuntimeError("No se pudo completar el envío.")


def enviar_lecturas_en_lotes(
    base_url: str,
    device_id: str,
    lecturas: list[dict[str, float | str]],
) -> tuple[int, int]:
    """Divide listas largas en bloques de hasta 500 lecturas y acumula aceptadas/duplicadas."""
    total_aceptadas = 0
    total_duplicadas = 0

    for inicio in range(0, len(lecturas), MAX_READINGS_PER_BATCH):
        bloque = lecturas[inicio : inicio + MAX_READINGS_PER_BATCH]
        respuesta = enviar_lote(base_url=base_url, device_id=device_id, lecturas=bloque)
        resultado = respuesta["body"]
        total_aceptadas += resultado.get("aceptadas", 0)
        total_duplicadas += resultado.get("duplicadas", 0)
        print(
            f"[HTTP {respuesta['status']}] Bloque ({len(bloque)} lecturas): "
            f"aceptadas={resultado.get('aceptadas')}, duplicadas={resultado.get('duplicadas')}"
        )

    return total_aceptadas, total_duplicadas


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Enviar múltiples lecturas eléctricas a POST /api/lecturas")
    parser.add_argument("--url", default=DEFAULT_BASE_URL, help=f"URL base del backend (default: {DEFAULT_BASE_URL})")
    parser.add_argument("--device-id", default=DEFAULT_DEVICE_ID, help=f"ID del medidor (default: {DEFAULT_DEVICE_ID})")
    parser.add_argument("--cantidad", type=int, default=10, help="Cantidad de lecturas a generar (default: 10)")
    parser.add_argument("--paso", type=int, default=1, help="Segundos entre cada timestamp (default: 1)")
    parser.add_argument("--potencia", type=float, default=0.412, help="Potencia inicial en kW (default: 0.412)")
    parser.add_argument("--continuo", action="store_true", help="Seguir enviando lotes periódicamente (Ctrl+C para salir)")
    parser.add_argument("--intervalo", type=float, default=5.0, help="Segundos entre envíos en modo --continuo (default: 5)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.continuo:
        lecturas = generar_lecturas(
            cantidad=args.cantidad,
            paso_segundos=args.paso,
            potencia_base_kw=args.potencia,
        )
        print(f"Enviando {len(lecturas)} lecturas a {args.url}/api/lecturas para '{args.device_id}':")
        print(json.dumps({"device_id": args.device_id, "lecturas": lecturas}, indent=2))
        aceptadas, duplicadas = enviar_lecturas_en_lotes(args.url, args.device_id, lecturas)
        print(f"Total -> aceptadas: {aceptadas}, duplicadas: {duplicadas}")
        return

    print(f"Modo continuo iniciado cada {args.intervalo}s hacia {args.url}/api/lecturas (Ctrl+C para detener)...")
    try:
        while True:
            lecturas = generar_lecturas(
                cantidad=args.cantidad,
                paso_segundos=args.paso,
                potencia_base_kw=args.potencia,
            )
            enviar_lecturas_en_lotes(args.url, args.device_id, lecturas)
            time.sleep(args.intervalo)
    except KeyboardInterrupt:
        print("\nEnvío continuo detenido.")


if __name__ == "__main__":
    main()

'''
con intervalos
.\backend\.venv\Scripts\python.exe api.py --cantidad 20 --paso 1 --continuo --intervalo 20

personalizacion 
.\backend\.venv\Scripts\python.exe api.py --device-id medidor-01 --cantidad 60 --paso 1 --potencia 0.5

envio normal
.\backend\.venv\Scripts\python.exe api.py
'''