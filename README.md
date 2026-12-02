# Monitor eléctrico: predicción de picos de consumo con IA

Proyecto universitario (Ingeniería en Software, UIA). Un medidor conectado a un microcontrolador envía la
**potencia en kilovatios (kW) cada segundo** a un backend local. Un modelo de Machine Learning predice el consumo de
los próximos 7 minutos y avisa cuando viene un **pico**. El dashboard, hecho con **Streamlit**, muestra las lecturas
en vivo. Todo corre en una computadora local; el dashboard se publica a Internet con **ngrok**.

## Arquitectura

```
Medidor → ESP32 (potencia en kW, 1 lectura/s) → WiFi de la casa (red local) → Backend FastAPI :8000
                                                                                ├─ SQLite (lecturas y predicciones)
                                                                                └─ Modelo de IA (HistGradientBoosting)
                                                                                       ↑ peticiones HTTP
Dispositivos de los usuarios → ngrok → Frontend Streamlit :8501 ──────────────────────┘
                                        ├─ Dashboard en vivo
                                        └─ Explorador de la API
```

Son **dos servidores**: el backend (FastAPI) recibe las lecturas del ESP32 y expone la API; el frontend (Streamlit)
muestra el dashboard y consulta al backend por HTTP. El frontend nunca toca la base de datos directamente.

**El ESP32 envía directo a la computadora por la red local, sin pasar por ngrok.** Así puede enviar cada pocos
segundos: por ngrok gratis no sería posible, porque el plan permite unas 20 000 peticiones al mes y enviar cada 5 s
serían unas 518 000. ngrok solo publica el dashboard para los usuarios.

| Responsable | Parte |
|---|---|
| Equipo de hardware | Medidor, ESP32 y envío de lecturas en kW |
| Equipo de backend | Computadora local, ngrok, backend, base de datos, IA y frontend |

El punto de unión entre ambos equipos es el **contrato de la API**, descrito más abajo.

## Estructura

```
backend/                   # API (FastAPI)
├── app/
│   ├── main.py            # crea la app FastAPI
│   ├── config.py          # configuración por variables de entorno
│   ├── schemas.py         # contrato de la API (modelos Pydantic)
│   ├── database.py        # esquema SQLite
│   ├── routes/            # ingesta, salud y consultas del dashboard
│   ├── repositories/      # acceso a dispositivos, lecturas y predicciones
│   ├── services/          # predicción periódica y entrenamiento en segundo plano
│   └── ml/                # features, entrenamiento y datos sintéticos
├── scripts/               # entrenar el modelo desde la consola
└── tests/
frontend/                  # interfaz (Streamlit)
├── app.py                 # punto de entrada y navegación
├── views/                 # páginas: dashboard y explorador de la API
├── monitor_frontend/      # cliente HTTP del backend, formatos, gráfica y lectura de OpenAPI
├── .streamlit/config.toml # puerto 8501, sin estadísticas de uso
└── tests/
```

## Requisitos

- Python 3.13
- ngrok, para publicar el dashboard
- El ESP32 y la computadora conectados a la **misma red WiFi**

## Instalación

.venv\Scripts\Activate.ps1      

Backend, desde la carpeta `backend/`:

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

```powershell
Copy-Item .env.example .env
```

Frontend, desde la carpeta `frontend/` (tiene su propio entorno virtual):

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

### Configuración (`backend/.env`)

| Variable | Por defecto | Descripción |
|---|---|---|
| `ELECTRICIDAD_DATABASE_PATH` | `data/electricidad.db` | Archivo SQLite |
| `ELECTRICIDAD_MODEL_PATH` | `models/modelo_picos.joblib` | Modelo entrenado |
| `ELECTRICIDAD_LOCAL_TIMEZONE` | `America/Costa_Rica` | Zona horaria para las features de hora y día |
| `ELECTRICIDAD_MAX_POWER_KW` | `25` | Potencia máxima aceptada por lectura (kW) |
| `ELECTRICIDAD_MAX_READING_AGE_DAYS` | `7` | Antigüedad máxima de una lectura reenviada |

El archivo `.env`, la base de datos y los modelos están en `.gitignore`; no se suben al repositorio.

El frontend se configura con la variable de entorno `MONITOR_API_URL` (por defecto `http://127.0.0.1:8000`), que
indica dónde está el backend.

## Puesta en marcha

Cada servidor va en su propia terminal.

1. **Backend**, desde `backend/`. Escucha en `0.0.0.0` para que el ESP32 lo alcance por la red local:

   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app.main:create_app --factory --host 0.0.0.0 --port 8000
   ```

   La primera vez, Windows pregunta si permite el acceso de Python a la red: hay que permitirlo **solo en redes
   privadas**. La IP local de la computadora (la que va en el ESP32) se ve con `ipconfig`, en "Dirección IPv4". Conviene
   reservarle una **IP fija** en el router (reserva DHCP), para que no cambie y el ESP32 la siga encontrando.

2. **Frontend**, desde `frontend/`:

   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```

3. **Publicar el dashboard con ngrok**, usando el dominio fijo de la cuenta:

   ```powershell
   ngrok http --url=<su-dominio>.ngrok-free.app 8501
   ```

No hace falta registrar los dispositivos: un `device_id` nuevo se da de alta solo con su primer lote de lecturas.

Páginas disponibles:

- `http://localhost:8501`: dashboard (lecturas en vivo, predicción, alertas de pico, historial y entrenamiento).
- `http://localhost:8501/api_explorer`: explorador de la API.
- `http://localhost:8000/openapi.json`: especificación OpenAPI del backend.

### Entrenar el modelo

Desde el dashboard: elegir el medidor y pulsar **Entrenar modelo**. El entrenamiento corre en segundo plano, el
dashboard muestra el avance y, al terminar, el error del modelo y el recall de picos. El modelo nuevo se carga solo,
sin reiniciar el servidor. Se puede entrenar desde **2 intervalos útiles de 7 min** (unos 20 minutos de lecturas),
pero con tan pocos datos el modelo suele ser peor que no predecir; solo es confiable con varios días, y lo
recomendable son 2–4 semanas.

También se puede entrenar desde la consola, por ejemplo con datos sintéticos mientras no haya datos reales:

```powershell
.\.venv\Scripts\python.exe -m scripts.train_model --synthetic-days 28
```

Un modelo entrenado desde la consola se activa con el botón **Recargar modelo** del dashboard.

## Contrato de la API para el ESP32

```http
POST http://<IP local de la computadora>:8000/api/lecturas
Content-Type: application/json

{
  "device_id": "medidor-01",
  "lecturas": [
    { "timestamp": "2026-11-25T18:00:00Z", "power_kw": 0.412 },
    { "timestamp": "2026-11-25T18:00:01Z", "power_kw": 0.408 }
  ]
}
```

- Medir cada **1 s** y enviar cada **1 a 5 s** (de 1 a 5 lecturas por envío) directo a la computadora por la red
  local. El dashboard se actualiza cada 2 s, así que enviar cada segundo da la vista más inmediata. Si el ESP32
  pierde la conexión, puede acumular lecturas y enviarlas juntas al volver (máximo 500 por envío).
- El `timestamp` lleva zona horaria y sale del reloj del ESP32 sincronizado por **NTP**.
- `power_kw` es la potencia en **kilovatios** medida en ese segundo, entre 0 y 25. Por ejemplo, 412 W se envían
  como `0.412`.
- `device_id`: de 3 a 40 caracteres en minúsculas, números o guiones (por ejemplo, `medidor-01`).
- Respuesta `201`: `{"aceptadas": n, "duplicadas": m}`. Reenviar un lote es seguro, porque los duplicados se ignoran.

| Respuesta | Qué hacer |
|---|---|
| `201` | Borrar el lote del búfer |
| `422` (datos inválidos) | **No reintentar**; revisar los datos enviados |
| `5xx` o error de red | Guardar el lote y **reintentar** más tarde |

Si una sola lectura del lote es inválida, se rechaza el lote completo.

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| `POST` | `/api/lecturas` | Recibe un lote de lecturas |
| `GET` | `/api/salud` | Estado del servicio y si hay modelo cargado |
| `GET` | `/api/dispositivos` | Dispositivos y tiempo desde su última lectura |
| `GET` | `/api/lecturas/recientes?device_id=&segundos=` | Cada lectura tal como llegó, de los últimos 10 min por defecto (máximo 1 h) |
| `GET` | `/api/consumo?device_id=&desde=&hasta=` | Potencia promedio y máxima cada 7 min (por defecto, últimas 24 h; rango máximo de 31 días) |
| `GET` | `/api/predicciones?device_id=` | Última predicción e historial de 24 h |
| `POST` | `/api/modelo/entrenar?device_id=` | Inicia el entrenamiento en segundo plano (`202`; `409` si ya hay uno en curso) |
| `GET` | `/api/modelo/entrenamiento` | Estado del último entrenamiento: `idle`, `running`, `succeeded` o `failed`, con sus métricas |
| `POST` | `/api/modelo/recargar?device_id=` | Recarga el modelo desde disco y predice al momento |

El **Explorador de la API** (página del frontend) lee `/openapi.json` del backend y muestra cada endpoint con sus
parámetros, esquemas y respuestas. También permite **enviar peticiones de prueba** y genera el comando `curl`
equivalente.

## Modelo de predicción

El modelo predice **cuánta potencia promedio (kW) habrá en el próximo intervalo de 7 minutos**, y recalcula esa
predicción **con cada envío del sensor**. Si esa predicción supera un umbral, la
marca como **pico** y el dashboard muestra una alerta. Todo el sistema trabaja en **kW**: lecturas, gráficas,
predicciones, umbral de pico y métricas.

### 1. De lecturas a una serie de intervalos de 7 minutos

El medidor envía una lectura de kW por segundo. Para el modelo eso es demasiado detalle y demasiado ruido, así que
primero se resume ([features.py](backend/app/ml/features.py)):

- **Promedio cada 7 min:** las ~420 lecturas de cada intervalo se convierten en un solo valor. Por ejemplo, de
  12:03 a 12:10 hubo 0,82 kW en promedio.
- **Huecos cortos:** si faltan datos hasta ~1 h (9 intervalos), se rellenan con una línea recta entre el valor
  anterior y el siguiente.
- **Huecos largos:** se dejan vacíos, para no inventar datos.

**Cuadrícula de intervalos.** Todos los intervalos se cuentan desde 1970-01-01 UTC, tanto en SQLite como en pandas
y en la predicción en vivo, para que siempre coincidan. Como 7 min no divide exactamente el día (1 440 / 7 = 205,7),
los intervalos empiezan en minutos distintos cada día (por ejemplo 12:03, 12:10, 12:17…) y la cuadrícula se corre
5 minutos de un día al siguiente.

**Duraciones redondeadas.** 7 min tampoco divide la hora, así que las duraciones se redondean al número de intervalos
más cercano:

| Concepto | Intervalos | Duración real |
|---|---|---|
| Horizonte de predicción | 1 | 7 min |
| "1 hora" (ventana móvil, huecos) | 9 | 63 min |
| "Ayer a esta hora" | 206 | 24 h 2 min |

### 2. Qué "mira" el modelo (features)

Para cada intervalo se calculan 10 datos de entrada:

| Feature | Qué representa | Por qué ayuda |
|---|---|---|
| `hour` | Hora local de Costa Rica (18,25 = 18:15) | El consumo depende de la hora: duchas en la mañana, cocina en la noche |
| `day_of_week` | Día de la semana (0 = lunes) | Entre semana y fin de semana el patrón cambia |
| `is_weekend` | 1 si es sábado o domingo | Refuerza lo anterior |
| `power_kw` | Consumo del intervalo actual | Punto de partida |
| `power_lag_1` | Consumo hace 7 min | Tendencia inmediata |
| `power_lag_2` | Consumo hace 14 min | ¿Va subiendo o bajando? |
| `power_lag_9` | Consumo hace ~1 h (63 min) | Tendencia de la última hora |
| `power_lag_206` | Consumo **a esta misma hora ayer** (24 h 2 min) | La pista más fuerte para predecir picos que se repiten cada día |
| `power_rolling_mean_1h` | Promedio de los últimos 9 intervalos (~1 h) | Nivel general reciente |
| `power_rolling_max_1h` | Máximo de los últimos 9 intervalos (~1 h) | Si hubo un salto reciente |

Todas se calculan **solo con datos del pasado**. Un test lo verifica, para que el modelo nunca "haga trampa" viendo
el futuro. El mismo código calcula las features al entrenar y al predecir, así que ambos usan exactamente las mismas
entradas.

### 3. Qué aprende a predecir (objetivo)

Para cada intervalo, la respuesta correcta es **el consumo del intervalo siguiente**, o sea 7 minutos adelante. Así,
el modelo aprende relaciones como: "a las 17:56 de un martes, con 1,0 kW en este intervalo, 0,3 kW hace 14 min y
1,4 kW ayer a esta hora, en el próximo intervalo habrá ~1,3 kW".

### 4. El algoritmo: `HistGradientBoostingRegressor`

Es un **conjunto de 300 árboles de decisión que se corrigen entre sí** ([training.py](backend/app/ml/training.py)):

1. El primer árbol hace una predicción burda, con reglas del tipo "si la hora está entre 17 y 21 y el consumo de ayer
   fue mayor que 1 kW, entonces 1,2 kW".
2. El segundo árbol no predice el consumo: predice **el error del primero** y lo corrige.
3. Así sucesivamente hasta 300 árboles (`max_iter=300`). Cada uno aporta solo el 5 % de su corrección
   (`learning_rate=0.05`), lo que lo hace lento para aprender pero estable.
4. "Hist" significa que agrupa los valores en rangos (histogramas): es rápido y **acepta datos faltantes**. Por
   ejemplo, si no hay datos de ayer, igual predice.

Se eligió este modelo porque entrena en segundos, acepta datos faltantes sin preprocesamiento y es el mismo enfoque
que usa scikit-learn en su ejemplo de pronóstico con lags. La documentación de scikit-learn advierte que, con muy
pocos datos, la versión clásica `GradientBoostingRegressor` puede ser preferible; comparar ambas con los datos reales
es una mejora pendiente.

### 5. Entrenamiento y evaluación

El entrenamiento se lanza con el botón **Entrenar modelo** del dashboard
([training_service.py](backend/app/services/training_service.py)):

- Corre en un **hilo aparte**, así que el servidor sigue recibiendo lecturas mientras entrena. Solo se permite **un
  entrenamiento a la vez**.
- Usa **todo el historial** del medidor. Para no cargar millones de lecturas en memoria, SQLite entrega directamente
  los promedios de 7 min.
- Al terminar, guarda el modelo, lo carga y genera una predicción inmediata.

Reglas del entrenamiento:

- **Mínimo 2 intervalos útiles de 7 min** (1 para entrenar y 1 para evaluar; unos 20 minutos de lecturas, porque el
  último intervalo solo sirve como objetivo). Es el mínimo técnico: con 1 solo intervalo no queda nada para evaluar.
- **Árboles adaptados a pocos datos:** por defecto, cada hoja de un árbol agrupa al menos 20 intervalos, así que con
  menos de 40 el modelo no puede hacer ningún corte y predice siempre el mismo promedio. Con pocos datos se exige
  1 de cada 5 intervalos por hoja (`min_samples_leaf`); desde 100 intervalos de entrenamiento queda el valor por
  defecto (20). En un experimento con datos sintéticos (promedio de 40 momentos del día), con 9 intervalos el error
  bajó de 0,110 a 0,038 kW y con 20 intervalos de 0,199 a 0,095 kW.
- **Sin datos de ayer:** con menos de un día de historial, la feature `power_lag_206` queda vacía. scikit-learn no
  puede entrenar con una columna sin datos, así que se llena con una constante. Una columna constante no permite
  cortes en los árboles, de modo que el modelo la ignora; al predecir, cuando ya hay datos de ayer, el modelo sigue
  funcionando.
- **División cronológica 80/20:** entrena con el primer 80 % del tiempo y se evalúa con el último 20 %. Nunca se
  mezcla al azar, porque sería como estudiar con las respuestas del examen.
- **Umbral de pico = percentil 90** del consumo en el entrenamiento: el 10 % de los intervalos más altos cuentan como
  pico.
- **Comparación contra un baseline de persistencia**, que supone que "en el próximo intervalo habrá lo mismo que
  ahora".
  Si el modelo no le gana a eso, no sirve, y el dashboard lo advierte en amarillo.

| Métrica | Qué mide |
|---|---|
| MAE (kW) | Error promedio de la predicción |
| Precisión de picos | De las alertas que dio, cuántas fueron picos reales |
| **Recall de picos** | De los picos reales, cuántos anticipó. **Es la métrica clave**: importa más no dejar pasar un pico que dar alguna falsa alarma |
| Picos en prueba | Cuántos picos reales hubo en el periodo de prueba. Si es 0, el recall **no se puede evaluar** y el dashboard lo indica |

**Cuántos datos hacen falta.** Experimento con datos sintéticos (mismo patrón diario, distintas cantidades de
historial, horizonte de 7 min):

| Historial | Intervalos de entrenamiento / prueba | MAE modelo | MAE persistencia | Recall de picos (modelo / persistencia) |
|---|---|---|---|---|
| ~1 h (9 intervalos) | 8 / 2 | 0,024 kW | 0,022 kW | no evaluable (0 picos en prueba) |
| ~13 h | 90 / 23 | 0,124 kW | 0,017 kW | no evaluable (0 picos en prueba) |
| 1 día | 164 / 42 | 0,155 kW | 0,049 kW | no evaluable (0 picos en prueba) |
| 3 días | 493 / 124 | 0,042 kW | 0,034 kW | no evaluable (0 picos en prueba) |
| 14 días | 2 304 / 576 | 0,027 kW | 0,038 kW | 95 % / 95 % |

Con pocas filas de prueba (2 o 23) cada número depende mucho del momento del día que tocó evaluar; sirven como
orientación, no como medición precisa.

**A 7 minutos, la persistencia es un rival difícil:** de un intervalo al siguiente el consumo casi no cambia, así que
"lo mismo que ahora" ya acierta mucho. El modelo solo la supera con unas 2 semanas de datos, y en detección de picos
la iguala. Su ventaja está en anticipar el **inicio** de un pico (cuando el consumo todavía es bajo pero la hora y el
día de ayer indican que va a subir). Con datos reales los números serán peores, porque los sintéticos son muy
regulares.

El resultado se guarda en un `.joblib` con el modelo, el umbral, la lista de features y las métricas.

### 6. Predicción en vivo

El backend recalcula la predicción **con cada envío del ESP32**
([prediction_service.py](backend/app/services/prediction_service.py)). El cálculo se hace después de responder al
ESP32, para que el envío no espere. Si llegan envíos mientras se está calculando, no se acumulan: al terminar se repite
una sola vez con los datos más recientes.

Por ejemplo, con un envío a las 12:07:30 (hora de Costa Rica):

1. SQLite entrega los promedios de 7 min de las últimas ~26 h (lo necesario para tener el dato de "ayer a esta hora"),
   incluido el **intervalo en curso** (12:03–12:10) con el promedio de lo recibido hasta ese momento.
2. Se calculan las features de ese intervalo en curso.
3. El modelo predice el consumo del **próximo intervalo (12:10–12:17)**.
4. Si la predicción supera el umbral, la marca como pico.
5. Se guarda en la tabla `predictions`. Con cada envío siguiente dentro del mismo intervalo se **reemplaza** por una
   predicción más actualizada. El dashboard la muestra en vivo y, si es un pico, aparece el aviso rojo.

Al principio de un intervalo el promedio en curso tiene pocos segundos de datos, así que la predicción puede variar más;
se estabiliza a medida que avanza el intervalo. No se predice si el medidor lleva más de 30 min sin enviar datos.

### 7. Limitaciones del modelo

- **Predice promedios de 7 min.** Un pico de 2 minutos, como un microondas, se diluye en el promedio. El dashboard sí
  muestra el máximo de cada intervalo, pero el modelo no lo predice.
- **Con poco historial el modelo no es confiable** (ver la tabla anterior). Hay que reentrenar a medida que se
  acumulan días.
- **El umbral queda fijo** en lo que se vio en el entrenamiento. Si cambian los hábitos de consumo, hay que volver a
  pulsar "Entrenar modelo".
- **No conoce feriados ni eventos especiales.** Un feriado entre semana lo tratará como día laboral.
- **Solo mira 7 minutos adelante.** Avisa con poca anticipación y no sirve para planificar el día siguiente.

## Tests

Backend, desde `backend/`:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Frontend, desde `frontend/` (incluye pruebas de las páginas con `streamlit.testing`, contra un backend simulado):

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Seguridad

El proyecto **no tiene autenticación**: no hay login ni API key. Cualquiera que conozca la URL de ngrok puede ver el
consumo, entrenar y recargar el modelo, y **cualquier equipo conectado a la misma red WiFi** puede enviar lecturas
al backend. Conviene no compartir la URL públicamente y usar una red WiFi con contraseña.

Lo que sí se mantiene:

- El servidor valida tipos, rangos y fechas de cada lectura, y rechaza los campos desconocidos. Así se evita que
  datos corruptos lleguen al modelo.
- Las respuestas del backend llevan encabezados de seguridad (`nosniff`, `X-Frame-Options`, CSP).
- Streamlit está configurado para **no enviar estadísticas de uso** (`gatherUsageStats = false`).
- Los archivos `.joblib` pueden ejecutar código al cargarse: solo se cargan modelos generados por este proyecto.

## Limitaciones

- El backend confía en que el medidor envía potencia real en kW; no puede corregir errores de calibración del
  medidor.
- Con una lectura por segundo se guardan unas 86 400 filas al día por medidor (unos 2,6 millones al mes). SQLite
  lo maneja bien, pero conviene respaldar el archivo con regularidad.
- La computadora local debe estar encendida y sin suspensión para no perder datos.
- Las métricas con datos sintéticos son optimistas: el patrón es muy regular.
- Si la computadora cambia de IP en la red local, el ESP32 deja de encontrarla; por eso se recomienda la IP fija.
