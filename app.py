"""Streamlit entry point for the session-scoped SIGINT/EW simulator."""

from __future__ import annotations

import math
import time
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from sigint_sim.config import AppConfig, EmitterConfig, FusionConfig, SensorConfig
from sigint_sim.database import Database
from sigint_sim.engine import SimulationEngine
from sigint_sim.models import Sensor


WORLD_SIZE = 1000.0
LOB_COLORS = (
    "#dc2626", "#2563eb", "#16a34a", "#9333ea", "#ea580c",
    "#0891b2", "#db2777", "#65a30d", "#4f46e5", "#0f766e",
)
TOLERANCE_FIELDS = (
    ("frequency", "Frecuencia (%)"),
    ("power", "Potencia (%)"),
    ("duration", "Duración (%)"),
    ("timestamp", "Inicio / fin (%)"),
    ("bearing", "Bearing / geometría (%)"),
    ("length", "Longitud RF (%)"),
    ("crc_errors", "CRC errors (%)"),
    ("metadata", "Metadatos (%)"),
)


def _initialize_session() -> None:
    if "sim_database" in st.session_state:
        return
    database = Database(":memory:")
    config = AppConfig()
    engine = SimulationEngine(database, config)
    engine.stop()
    st.session_state.sim_database = database
    st.session_state.sim_engine = engine
    st.session_state.last_tick = time.monotonic()
    st.session_state.selected_emission = None


def _ray_endpoint(sensor: Sensor, bearing: float) -> tuple[float, float]:
    angle = math.radians(bearing)
    dx, dy = math.sin(angle), math.cos(angle)
    distances = [float("inf")]
    if dx > 0:
        distances.append((WORLD_SIZE - sensor.x) / dx)
    elif dx < 0:
        distances.append((0.0 - sensor.x) / dx)
    if dy > 0:
        distances.append((WORLD_SIZE - sensor.y) / dy)
    elif dy < 0:
        distances.append((0.0 - sensor.y) / dy)
    distance = min(value for value in distances if value >= 0)
    return sensor.x + dx * distance, sensor.y + dy * distance


def _scene_figure(engine: SimulationEngine) -> go.Figure:
    figure = go.Figure()
    for transmission_traces in engine.active_lobs.values():
        for trace in transmission_traces:
            sensor = engine.sensors_by_id.get(trace.sensor_id)
            if sensor is None:
                continue
            end_x, end_y = _ray_endpoint(sensor, trace.bearing)
            color = LOB_COLORS[(trace.fused_emission_id - 1) % len(LOB_COLORS)]
            figure.add_trace(go.Scatter(
                x=[sensor.x, end_x],
                y=[sensor.y, end_y],
                mode="lines",
                line={"color": color, "width": 2, "dash": "dash"},
                hoverinfo="skip",
                showlegend=False,
            ))

    figure.add_trace(go.Scatter(
        x=[sensor.x for sensor in engine.sensors],
        y=[sensor.y for sensor in engine.sensors],
        mode="markers+text",
        text=[sensor.name for sensor in engine.sensors],
        textposition="top center",
        name="Sensores",
        marker={"symbol": "triangle-up", "size": 15, "color": "#1d4ed8"},
        customdata=[[sensor.name] for sensor in engine.sensors],
        hovertemplate="%{customdata[0]}<br>X=%{x:.1f}, Y=%{y:.1f}<extra></extra>",
    ))
    figure.add_trace(go.Scatter(
        x=[emitter.x for emitter in engine.emitters],
        y=[emitter.y for emitter in engine.emitters],
        mode="markers+text",
        text=[emitter.name for emitter in engine.emitters],
        textposition="top center",
        name="Emisores",
        marker={
            "size": 13,
            "color": ["#ef4444" if emitter.transmitting else "#94a3b8"
                      for emitter in engine.emitters],
            "line": {"color": "#7f1d1d", "width": 1},
        },
        customdata=[["Transmitiendo" if emitter.transmitting else "En silencio"]
                    for emitter in engine.emitters],
        hovertemplate="%{text}<br>%{customdata[0]}<br>"
                      "X=%{x:.1f}, Y=%{y:.1f}<extra></extra>",
    ))
    figure.update_layout(
        height=590,
        margin={"l": 10, "r": 10, "t": 25, "b": 10},
        plot_bgcolor="#f8fafc",
        paper_bgcolor="#ffffff",
        legend={"orientation": "h", "y": 1.04, "x": 0},
        xaxis={
            "title": "X",
            "range": [0, WORLD_SIZE],
            "dtick": 200,
            "showgrid": True,
            "gridcolor": "#e2e8f0",
            "constrain": "domain",
        },
        yaxis={
            "title": "Y",
            "range": [0, WORLD_SIZE],
            "dtick": 200,
            "showgrid": True,
            "gridcolor": "#e2e8f0",
            "scaleanchor": "x",
            "scaleratio": 1,
        },
    )
    return figure


def _heatmap_figure(database: Database, emission_id: int) -> tuple[go.Figure, int, int]:
    points = database.geolocation_history(emission_id)
    grid = [[0 for _ in range(24)] for _ in range(24)]
    visible_points: list[Any] = []
    for point in points:
        x, y = point["x"], point["y"]
        if 0 <= x <= WORLD_SIZE and 0 <= y <= WORLD_SIZE:
            ix = min(23, int(x / WORLD_SIZE * 24))
            iy = min(23, int(y / WORLD_SIZE * 24))
            grid[iy][ix] += 1
            visible_points.append(point)

    figure = go.Figure(go.Heatmap(
        z=grid,
        x=[(index + 0.5) * WORLD_SIZE / 24 for index in range(24)],
        y=[(index + 0.5) * WORLD_SIZE / 24 for index in range(24)],
        colorscale=[[0, "#eff6ff"], [0.35, "#60a5fa"], [1, "#991b1b"]],
        colorbar={"title": "Soluciones"},
        hovertemplate="X=%{x:.1f}<br>Y=%{y:.1f}<br>Soluciones=%{z}<extra></extra>",
        showscale=any(any(row) for row in grid),
    ))
    if visible_points:
        figure.add_trace(go.Scatter(
            x=[point["x"] for point in visible_points],
            y=[point["y"] for point in visible_points],
            mode="markers",
            name="Soluciones",
            marker={"size": 5, "color": "#7f1d1d", "opacity": 0.55},
            hovertemplate="X=%{x:.1f}<br>Y=%{y:.1f}<extra>Solución</extra>",
        ))
    figure.update_layout(
        height=590,
        margin={"l": 10, "r": 10, "t": 25, "b": 10},
        xaxis={"title": "X", "range": [0, WORLD_SIZE], "dtick": 200},
        yaxis={
            "title": "Y",
            "range": [0, WORLD_SIZE],
            "dtick": 200,
            "scaleanchor": "x",
            "scaleratio": 1,
        },
    )
    return figure, len(visible_points), sum(bool(value) for row in grid for value in row)


def _render_configuration(engine: SimulationEngine) -> None:
    config = engine.config
    st.subheader("Parámetros del escenario")
    count_columns = st.columns(2)
    sensor_count = count_columns[0].number_input(
        "Número de sensores (mínimo 2)", min_value=2, max_value=100,
        value=len(config.sensors), step=1, key="config_sensor_count",
    )
    emitter_count = count_columns[1].number_input(
        "Número de emisores", min_value=1, max_value=100,
        value=len(config.emitters), step=1, key="config_emitter_count",
    )
    mode = st.selectbox(
        "Modo de fusión", ("simple", "advanced"),
        index=0 if config.fusion.mode == "simple" else 1,
        key="config_fusion_mode",
    )

    with st.form("scenario_configuration"):
        noise = st.number_input(
            "Ruido RF / metadatos (%)", min_value=0.0, max_value=50.0,
            value=float(config.metadata_noise_pct), step=0.5,
        )
        st.markdown("**Sensores: posición y error angular**")
        sensors: list[SensorConfig] = []
        for index in range(int(sensor_count)):
            previous = config.sensors[index] if index < len(config.sensors) else None
            columns = st.columns([1, 1, 1, 1])
            columns[0].caption(f"Sensor {index + 1}")
            x = columns[1].number_input(
                "X", min_value=0.0, max_value=1000.0,
                value=float(previous.x if previous else 100 + (index * 173) % 800),
                key=f"sensor_{index}_x",
            )
            y = columns[2].number_input(
                "Y", min_value=0.0, max_value=1000.0,
                value=float(previous.y if previous else 150 + (index * 239) % 700),
                key=f"sensor_{index}_y",
            )
            error = columns[3].number_input(
                "Error ±°", min_value=0.01, max_value=45.0,
                value=float(previous.angular_error_deg if previous else 2.0),
                key=f"sensor_{index}_error",
            )
            sensors.append(SensorConfig(x, y, error))

        st.markdown("**Emisores: velocidad y probabilidad de transmisión**")
        emitters: list[EmitterConfig] = []
        for index in range(int(emitter_count)):
            previous = config.emitters[index] if index < len(config.emitters) else None
            columns = st.columns([1, 1, 1])
            columns[0].caption(f"Emisor {index + 1}")
            speed = columns[1].number_input(
                "Velocidad (u/s)", min_value=0.0, max_value=300.0,
                value=float(previous.speed if previous else 10.0),
                key=f"emitter_{index}_speed",
            )
            probability = columns[2].number_input(
                "Probabilidad (0–1)", min_value=0.0, max_value=1.0,
                value=float(previous.transmit_probability if previous else 0.3),
                key=f"emitter_{index}_probability",
            )
            emitters.append(EmitterConfig(speed, probability))

        st.markdown("**Correlación y scoring**")
        fusion_columns = st.columns(2)
        global_tolerance = fusion_columns[0].number_input(
            "Tolerancia global (%)", min_value=0.0, max_value=100.0,
            value=float(config.fusion.global_tolerance_pct), step=1.0,
        )
        threshold = fusion_columns[1].number_input(
            "Umbral de fusión (0–100)", min_value=0.0, max_value=100.0,
            value=float(config.fusion.threshold), step=1.0,
        )
        tolerances = dict(config.fusion.tolerances)
        if mode == "advanced":
            st.markdown("**Tolerancias individuales**")
            for index in range(0, len(TOLERANCE_FIELDS), 2):
                columns = st.columns(2)
                for column, (key, label) in zip(columns, TOLERANCE_FIELDS[index:index + 2]):
                    tolerances[key] = column.number_input(
                        label, min_value=0.0, max_value=100.0,
                        value=float(config.fusion.tolerances.get(key, 5.0)),
                        step=1.0, key=f"tolerance_{key}",
                    )

        submitted = st.form_submit_button(
            "Aplicar cambios y reiniciar escenario", type="primary",
        )

    if submitted:
        updated = AppConfig(
            sensors=sensors,
            emitters=emitters,
            metadata_noise_pct=noise,
            fusion=FusionConfig(
                mode=mode,
                global_tolerance_pct=global_tolerance,
                threshold=threshold,
                tolerances=tolerances,
            ),
        )
        try:
            updated.validate()
            engine.replace_config(updated)
            st.success("Escenario actualizado. El historial de esta sesión se conserva.")
        except ValueError as error:
            st.error(f"No se pudo aplicar la configuración: {error}")


def _render_live_view(engine: SimulationEngine, database: Database) -> None:
    now = time.monotonic()
    engine.tick(now - st.session_state.last_tick)
    st.session_state.last_tick = now

    state = "Simulando" if engine.running else (
        "Pausada" if engine.started else "Detenida"
    )
    counts = database.counts()
    metrics = st.columns(4)
    metrics[0].metric("Estado", state)
    metrics[1].metric("Sensores", len(engine.sensors))
    metrics[2].metric("Emisores", len(engine.emitters))
    metrics[3].metric("Interceptaciones", counts["intercepts"])

    controls = st.columns(4)
    if controls[0].button(
        "Reanudar" if engine.started and not engine.running else "Iniciar",
        disabled=engine.running,
        use_container_width=True,
    ):
        engine.start()
    if controls[1].button(
        "Pausar", disabled=not engine.running, use_container_width=True,
    ):
        engine.set_running(False)
    if controls[2].button(
        "Detener", disabled=not engine.started, use_container_width=True,
    ):
        engine.stop()
    controls[3].caption("Los datos existen solo durante esta sesión.")

    scene, side = st.columns([3, 2])
    with scene:
        st.plotly_chart(_scene_figure(engine), use_container_width=True)
    with side:
        st.subheader("Emisores")
        st.dataframe(
            [
                {
                    "Emisor": emitter.name,
                    "Estado": "TX (pausa)" if emitter.transmitting and not engine.running
                    and engine.started else "TX" if emitter.transmitting else "Silencio",
                    "Vel. u/s": round(emitter.speed, 1),
                    "P(tx)": round(emitter.transmit_probability, 2),
                    "MHz": round(emitter.metadata.frequency, 4),
                }
                for emitter in engine.emitters
            ],
            hide_index=True,
            use_container_width=True,
        )
        st.subheader("Emisiones fusionadas activas")
        active = database.active_emissions()
        st.dataframe(
            [
                {
                    "ID": row["id"],
                    "Interceptos": row["intercept_count"],
                    "Score": round(row["fusion_score"], 1),
                    "Inicio": time.strftime(
                        "%H:%M:%S", time.localtime(row["timestamp_start"]),
                    ),
                }
                for row in active
            ],
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "Las líneas son bearings observados con error; no representan una "
            "identidad persistente de emisor."
        )


def _render_locations(database: Database) -> None:
    st.subheader("Heatmap histórico de soluciones")
    history = database.emission_history()
    if not history:
        st.info("Aún no hay emisiones. Inicia la simulación para generar datos.")
        return
    ids = [row["id"] for row in history]
    labels = {
        row["id"]: (
            f"Emisión #{row['id']} · {row['status']} · "
            f"{row['intercept_count']} interceptos · {row['solution_count']} soluciones"
        )
        for row in history
    }
    preferred = st.session_state.selected_emission
    index = ids.index(preferred) if preferred in ids else 0
    selected_id = st.selectbox(
        "Emisión fusionada",
        options=ids,
        index=index,
        format_func=lambda emission_id: labels[emission_id],
    )
    st.session_state.selected_emission = selected_id
    figure, point_count, occupied_cells = _heatmap_figure(database, selected_id)
    st.caption(
        f"Emisión #{selected_id}: {point_count} soluciones de localización · "
        f"{occupied_cells} celdas ocupadas. Pasa el cursor por el mapa para consultar "
        "coordenadas."
    )
    st.plotly_chart(figure, use_container_width=True)


def _render_app() -> None:
    _initialize_session()
    engine: SimulationEngine = st.session_state.sim_engine
    database: Database = st.session_state.sim_database

    st.title("Simulador didáctico SIGINT / EW")
    st.caption(
        "Escenario ficticio cartesiano para experimentar con correlación de "
        "interceptaciones multisensor y localización por bearings."
    )
    simulation_tab, locations_tab, config_tab = st.tabs(
        ["Simulación", "Localizaciones", "Configuración"],
    )
    with simulation_tab:
        _render_live_view(engine, database)
    with locations_tab:
        _render_locations(database)
    with config_tab:
        _render_configuration(engine)
    st.divider()
    st.caption(
        "Cada sesión tiene una base SQLite en memoria independiente. La configuración, "
        "interceptaciones e historial no se guardan en disco ni se comparten entre usuarios."
    )


st.set_page_config(
    page_title="Simulador SIGINT / EW",
    page_icon="📡",
    layout="wide",
)
st.fragment(run_every="500ms")(_render_app)()
