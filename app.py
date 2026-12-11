from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.api as sm
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Energy Home Analytics",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

RUTA_DATASET_LOCAL = Path(__file__).resolve().parent / "dataset_consumo_energetico_hogares.csv"

COLUMNAS_NUMERICAS_LIMPIEZA = [
    "superficie_m2",
    "horas_aire_acondicionado_dia",
    "consumo_mensual_kwh",
    "costo_estimado_mxn",
]

VARIABLES_CLUSTER = [
    "habitantes",
    "superficie_m2",
    "electrodomesticos",
    "tiene_aire_acondicionado",
    "temperatura_promedio_c",
    "paneles_solares",
    "horas_aire_acondicionado_dia",
    "consumo_mensual_kwh",
]

COLUMNAS_REQUERIDAS = ["id_hogar", *VARIABLES_CLUSTER, "costo_estimado_mxn"]

ETIQUETAS_VARIABLES = {
    "habitantes": "Habitantes (personas)",
    "superficie_m2": "Superficie (m²)",
    "electrodomesticos": "Electrodomésticos (unidades)",
    "tiene_aire_acondicionado": "Aire acondicionado (0 = No, 1 = Sí)",
    "temperatura_promedio_c": "Temperatura promedio (°C)",
    "paneles_solares": "Paneles solares (0 = No, 1 = Sí)",
    "horas_aire_acondicionado_dia": "Horas de aire acondicionado al día (h/día)",
    "consumo_mensual_kwh": "Consumo mensual (kWh)",
    "costo_estimado_mxn": "Costo mensual estimado (MXN)",
}

ETIQUETAS_CORTAS_CLUSTER = {
    "habitantes": "Habitantes",
    "superficie_m2": "Superficie (m²)",
    "electrodomesticos": "Electrodomésticos",
    "tiene_aire_acondicionado": "Tiene A/C",
    "temperatura_promedio_c": "Temperatura (°C)",
    "paneles_solares": "Paneles solares",
    "horas_aire_acondicionado_dia": "Horas A/C (h/día)",
    "consumo_mensual_kwh": "Consumo (kWh)",
}

VARIABLES_DISPERSION = [
    "superficie_m2",
    "horas_aire_acondicionado_dia",
    "habitantes",
    "electrodomesticos",
    "temperatura_promedio_c",
    "consumo_mensual_kwh",
    "costo_estimado_mxn",
]

COLOR_PRIMARIO = "#1f6feb"
COLOR_SECUNDARIO = "#0ea5e9"
COLOR_SOLAR = "#10b981"
COLOR_ACENTO = "#f59e0b"
COLOR_NEUTRO = "#64748b"
COLORES_SEGMENTOS = ["#1f6feb", "#10b981", "#f59e0b"]
COLORES_AC = {
    "Sin aire acondicionado": COLOR_NEUTRO,
    "Con aire acondicionado": COLOR_PRIMARIO,
}
COLORES_SOLAR = {
    "Sin paneles solares": COLOR_NEUTRO,
    "Con paneles solares": COLOR_SOLAR,
}

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }
    h1, h2, h3 {
        color: #16324f;
        letter-spacing: -0.01em;
    }
    [data-testid="stMetric"] {
        background-color: #ffffff;
        padding: 14px 16px;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    [data-testid="stMetricLabel"] {
        font-weight: 600;
        color: #475569;
    }
    .filter-summary {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #1f6feb;
        border-radius: 10px;
        padding: 10px 14px;
        margin: 0.6rem 0 1rem 0;
        font-size: 0.92rem;
        color: #1e293b;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def cargar_datos_locales(ruta_csv: str) -> pd.DataFrame:
    """Carga el dataset local desde disco usando caché."""
    return pd.read_csv(ruta_csv)


@st.cache_data
def cargar_datos_subidos(contenido_bytes: bytes, nombre_archivo: str) -> pd.DataFrame:
    """Carga un CSV subido por el usuario manteniendo caché por contenido."""
    _ = nombre_archivo
    return pd.read_csv(io.BytesIO(contenido_bytes))


@st.cache_data
def preparar_datos(df_original: pd.DataFrame) -> pd.DataFrame:
    """Convierte variables numéricas, imputa nulos con mediana y recorta atípicos por IQR."""
    df = df_original.copy()
    for col in COLUMNAS_NUMERICAS_LIMPIEZA:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        mediana = df[col].median()
        df[col] = df[col].fillna(mediana)
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        limite_inf = max(0, q1 - 1.5 * iqr)
        limite_sup = q3 + 1.5 * iqr
        df[col] = df[col].clip(limite_inf, limite_sup)

    for col in VARIABLES_CLUSTER:
        if col not in COLUMNAS_NUMERICAS_LIMPIEZA:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].median())

    df["costo_estimado_mxn"] = pd.to_numeric(df["costo_estimado_mxn"], errors="coerce")
    if df["costo_estimado_mxn"].isna().any():
        df["costo_estimado_mxn"] = df["costo_estimado_mxn"].fillna(
            df["costo_estimado_mxn"].median()
        )
    return df


def construir_nombres_segmentos(resumen_base: pd.DataFrame) -> dict[int, str]:
    """Asigna nombres descriptivos según las características promedio de cada segmento."""
    nombres: dict[int, str] = {}
    restantes = resumen_base.copy()

    idx_solar = restantes["paneles_solares"].idxmax()
    if restantes.loc[idx_solar, "paneles_solares"] >= 0.5:
        seg_solar = int(restantes.loc[idx_solar, "segmento"])
        nombres[seg_solar] = "Hogares con paneles solares"
        restantes = restantes[restantes["segmento"] != seg_solar]

    if not restantes.empty:
        idx_ac = restantes["horas_aire_acondicionado_dia"].idxmax()
        seg_ac = int(restantes.loc[idx_ac, "segmento"])
        if restantes.loc[idx_ac, "tiene_aire_acondicionado"] >= 0.5:
            nombres[seg_ac] = "Uso intensivo de A/C"
        else:
            nombres[seg_ac] = "Mayor consumo residencial"
        restantes = restantes[restantes["segmento"] != seg_ac]

    if len(restantes) == 1:
        seg_rest = int(restantes.iloc[0]["segmento"])
        if restantes.iloc[0]["tiene_aire_acondicionado"] < 0.35:
            nombres[seg_rest] = "Sin A/C / consumo moderado"
        else:
            nombres[seg_rest] = "Consumo moderado"
    elif len(restantes) > 1:
        restantes = restantes.sort_values("consumo_mensual_kwh")
        etiquetas_respaldo = ["Consumo bajo", "Consumo moderado", "Consumo alto"]
        for pos, (_, fila) in enumerate(restantes.iterrows()):
            seg_id = int(fila["segmento"])
            nombres[seg_id] = etiquetas_respaldo[min(pos, len(etiquetas_respaldo) - 1)]

    return nombres


@st.cache_data
def ejecutar_kmeans(df_limpio: pd.DataFrame):
    """Ejecuta K-means (k=3) con variables estandarizadas y calcula métricas de perfil."""
    df_modelo = df_limpio.copy()
    scaler = StandardScaler()
    matriz_x = scaler.fit_transform(df_modelo[VARIABLES_CLUSTER])
    modelo = KMeans(n_clusters=3, random_state=42, n_init=20)
    df_modelo["segmento"] = modelo.fit_predict(matriz_x)

    sil_score = float(silhouette_score(matriz_x, df_modelo["segmento"]))

    resumen_base = (
        df_modelo.groupby("segmento", as_index=False)
        .agg(
            hogares=("id_hogar", "count"),
            habitantes=("habitantes", "mean"),
            superficie_m2=("superficie_m2", "mean"),
            electrodomesticos=("electrodomesticos", "mean"),
            horas_aire_acondicionado_dia=("horas_aire_acondicionado_dia", "mean"),
            consumo_mensual_kwh=("consumo_mensual_kwh", "mean"),
            costo_estimado_mxn=("costo_estimado_mxn", "mean"),
            paneles_solares=("paneles_solares", "mean"),
            tiene_aire_acondicionado=("tiene_aire_acondicionado", "mean"),
        )
        .sort_values("segmento")
        .reset_index(drop=True)
    )

    mapa_nombres = construir_nombres_segmentos(resumen_base)
    df_modelo["segmento_nombre"] = df_modelo["segmento"].map(mapa_nombres)
    df_modelo["segmento_base_txt"] = df_modelo["segmento"].apply(lambda s: f"Segmento {s}")
    df_modelo["segmento_etiqueta"] = df_modelo.apply(
        lambda fila: f"Segmento {int(fila['segmento'])} · {fila['segmento_nombre']}",
        axis=1,
    )

    resumen_base["perfil_descriptivo"] = resumen_base["segmento"].map(mapa_nombres)

    centroides_z = pd.DataFrame(modelo.cluster_centers_, columns=VARIABLES_CLUSTER)
    centroides_z["segmento"] = range(len(centroides_z))
    centroides_largo = centroides_z.melt(
        id_vars="segmento",
        var_name="variable",
        value_name="z_score",
    )
    medias_reales = (
        df_modelo.groupby("segmento")[VARIABLES_CLUSTER]
        .mean()
        .reset_index()
        .melt(id_vars="segmento", var_name="variable", value_name="promedio_real")
    )
    centroides_df = centroides_largo.merge(medias_reales, on=["segmento", "variable"])
    centroides_df["variable_etiqueta"] = centroides_df["variable"].map(
        ETIQUETAS_CORTAS_CLUSTER
    )
    centroides_df["segmento_nombre"] = centroides_df["segmento"].map(mapa_nombres)
    centroides_df["segmento_base_txt"] = centroides_df["segmento"].apply(
        lambda s: f"Segmento {s}"
    )
    centroides_df["segmento_etiqueta"] = centroides_df.apply(
        lambda fila: f"Segmento {int(fila['segmento'])} · {fila['segmento_nombre']}",
        axis=1,
    )

    return df_modelo, resumen_base, centroides_df, sil_score, mapa_nombres


def estilizar_figura(fig: go.Figure, titulo_leyenda: str | None = None) -> go.Figure:
    """Aplica estilo visual uniforme a todas las gráficas Plotly."""
    layout_kwargs = {
        "template": "plotly_white",
        "font": {"color": "#16324f", "size": 12},
        "title_font": {"size": 16, "color": "#16324f"},
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "#ffffff",
        "margin": {"l": 48, "r": 24, "t": 56, "b": 48},
    }
    if titulo_leyenda is not None:
        layout_kwargs["legend_title_text"] = titulo_leyenda
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(showgrid=True, gridcolor="#eef2f6", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#eef2f6", zeroline=False)
    return fig


def calcular_regresion_ols(df_datos: pd.DataFrame) -> dict[str, float] | None:
    """Calcula correlación de Pearson y regresión OLS entre horas de A/C y consumo."""
    sub = df_datos[["horas_aire_acondicionado_dia", "consumo_mensual_kwh"]].dropna()
    if (
        len(sub) < 2
        or sub["horas_aire_acondicionado_dia"].std() == 0
        or sub["consumo_mensual_kwh"].std() == 0
    ):
        return None

    x = sub["horas_aire_acondicionado_dia"]
    y = sub["consumo_mensual_kwh"]
    r_pearson = float(x.corr(y))
    modelo_ols = sm.OLS(y, sm.add_constant(x)).fit()
    return {
        "n": float(len(sub)),
        "r": r_pearson,
        "r2": float(modelo_ols.rsquared),
        "intercepto": float(modelo_ols.params.iloc[0]),
        "pendiente": float(modelo_ols.params.iloc[1]),
        "p_valor": float(modelo_ols.pvalues.iloc[1]),
    }


def construir_tabla_segmentos_legible(resumen_base: pd.DataFrame) -> pd.DataFrame:
    """Formatea la tabla de perfiles K-means con porcentajes y unidades claras."""
    tabla = pd.DataFrame(
        {
            "Segmento (K-means)": resumen_base["segmento"].astype(int),
            "Perfil descriptivo": resumen_base["perfil_descriptivo"],
            "Hogares (n)": resumen_base["hogares"].astype(int),
            "Habitantes prom. (personas)": resumen_base["habitantes"].round(2),
            "Superficie prom. (m²)": resumen_base["superficie_m2"].round(1),
            "Electrodomésticos prom. (u.)": resumen_base["electrodomesticos"].round(1),
            "Uso de A/C prom. (h/día)": resumen_base["horas_aire_acondicionado_dia"].round(2),
            "Consumo prom. (kWh/mes)": resumen_base["consumo_mensual_kwh"].round(1),
            "Costo prom. (MXN/mes)": resumen_base["costo_estimado_mxn"].round(2),
            "Hogares con paneles solares (%)": (resumen_base["paneles_solares"] * 100).round(1),
            "Hogares con A/C (%)": (resumen_base["tiene_aire_acondicionado"] * 100).round(1),
        }
    )
    return tabla


def inicializar_estado_filtros(segmentos_disponibles: list[int], consumo_limite: int) -> None:
    """Inicializa y valida el estado de filtros en st.session_state."""
    if "filtro_ac" not in st.session_state:
        st.session_state["filtro_ac"] = [0, 1]
    if "filtro_solar" not in st.session_state:
        st.session_state["filtro_solar"] = [0, 1]
    if "filtro_segmento" not in st.session_state:
        st.session_state["filtro_segmento"] = list(segmentos_disponibles)
    else:
        validos = [s for s in st.session_state["filtro_segmento"] if s in segmentos_disponibles]
        if not validos:
            st.session_state["filtro_segmento"] = list(segmentos_disponibles)
        else:
            st.session_state["filtro_segmento"] = validos

    if "filtro_consumo" not in st.session_state:
        st.session_state["filtro_consumo"] = (0, consumo_limite)
    else:
        c_min, c_max = st.session_state["filtro_consumo"]
        c_min = max(0, min(int(c_min), consumo_limite))
        c_max = max(c_min, min(int(c_max), consumo_limite))
        st.session_state["filtro_consumo"] = (c_min, c_max)


def restablecer_filtros(segmentos_disponibles: list[int], consumo_limite: int) -> None:
    """Restablece todos los filtros del panel lateral a sus valores iniciales."""
    st.session_state["filtro_ac"] = [0, 1]
    st.session_state["filtro_solar"] = [0, 1]
    st.session_state["filtro_segmento"] = list(segmentos_disponibles)
    st.session_state["filtro_consumo"] = (0, consumo_limite)


def describir_binario(seleccion: list[int], etiqueta_uno: str, etiqueta_cero: str) -> str:
    """Genera texto compacto para el resumen de filtros binarios."""
    if set(seleccion) == {0, 1}:
        return "Todos"
    if seleccion == [1]:
        return etiqueta_uno
    if seleccion == [0]:
        return etiqueta_cero
    return ", ".join(etiqueta_uno if v == 1 else etiqueta_cero for v in seleccion)


# Encabezado principal
st.title("⚡ ENERGY HOME ANALYTICS")
st.subheader("Consumo, eficiencia energética y perfiles de hogares")
st.write(
    "Explora cómo se relacionan las características de la vivienda, el aire acondicionado y "
    "los paneles solares con el consumo eléctrico mensual, junto con la segmentación K-means."
)

# Panel lateral: carga de datos
with st.sidebar:
    st.header("Panel de control")
    archivo_subido = st.file_uploader("Carga un dataset CSV personalizado", type=["csv"])
    st.caption("Por defecto se utiliza dataset_consumo_energetico_hogares.csv")

if archivo_subido is not None:
    try:
        df_raw = cargar_datos_subidos(archivo_subido.getvalue(), archivo_subido.name)
        st.sidebar.success(f"Archivo cargado: {archivo_subido.name}")
    except Exception as exc:
        st.error(f"No se pudo leer el archivo CSV cargado: {exc}")
        st.stop()
else:
    if not RUTA_DATASET_LOCAL.exists():
        st.info("Carga el archivo CSV desde el panel lateral para comenzar.")
        st.stop()
    df_raw = cargar_datos_locales(str(RUTA_DATASET_LOCAL))
    st.sidebar.success("Dataset local cargado correctamente.")

faltantes = [col for col in COLUMNAS_REQUERIDAS if col not in df_raw.columns]
if faltantes:
    st.error(
        "El archivo CSV no contiene las columnas requeridas: "
        + ", ".join(faltantes)
    )
    st.stop()

df_preparado = preparar_datos(df_raw)
df, resumen_segmentos_base, centroides_df, sil_score, mapa_nombres_segmento = ejecutar_kmeans(
    df_preparado
)

segmentos_disponibles = sorted(df["segmento"].unique().tolist())
consumo_max_limite = max(int(np.ceil(df["consumo_mensual_kwh"].max() / 50) * 50), 500)
inicializar_estado_filtros(segmentos_disponibles, consumo_max_limite)

# Panel lateral: filtros y botón de reinicio
with st.sidebar:
    st.divider()
    st.markdown("**Filtros de análisis**")

    opciones_ac = st.multiselect(
        "Aire acondicionado",
        options=[0, 1],
        key="filtro_ac",
        format_func=lambda x: "Con aire acondicionado" if x == 1 else "Sin aire acondicionado",
    )
    opciones_solar = st.multiselect(
        "Paneles solares",
        options=[0, 1],
        key="filtro_solar",
        format_func=lambda x: "Con paneles solares" if x == 1 else "Sin paneles solares",
    )
    opciones_segmento = st.multiselect(
        "Segmentos K-means",
        options=segmentos_disponibles,
        key="filtro_segmento",
        format_func=lambda s: f"Seg. {s} · {mapa_nombres_segmento.get(s, '')}",
    )
    rango_consumo = st.slider(
        "Consumo mensual (kWh)",
        min_value=0,
        max_value=consumo_max_limite,
        step=25,
        key="filtro_consumo",
    )

    st.button(
        "Restablecer todos los filtros",
        on_click=restablecer_filtros,
        args=(segmentos_disponibles, consumo_max_limite),
        use_container_width=True,
    )

    # Respaldo ante deselección completa en multiselect para evitar vistas vacías accidentales
    ac_efectivo = opciones_ac if opciones_ac else [0, 1]
    solar_efectivo = opciones_solar if opciones_solar else [0, 1]
    segmento_efectivo = opciones_segmento if opciones_segmento else segmentos_disponibles

    if not opciones_ac or not opciones_solar or not opciones_segmento:
        st.warning(
            "Uno o más filtros quedaron sin selección; se aplican todas sus categorías "
            "para evitar dejar el análisis vacío."
        )

filtrado = df[
    df["tiene_aire_acondicionado"].isin(ac_efectivo)
    & df["paneles_solares"].isin(solar_efectivo)
    & df["segmento"].isin(segmento_efectivo)
    & df["consumo_mensual_kwh"].between(rango_consumo[0], rango_consumo[1])
].copy()

# Resumen de filtros activos
pct_activo = (len(filtrado) / len(df) * 100) if len(df) > 0 else 0.0
texto_seg = (
    "Todos"
    if set(segmento_efectivo) == set(segmentos_disponibles)
    else ", ".join(f"Seg. {s}" for s in sorted(segmento_efectivo))
)
st.markdown(
    f"""
    <div class="filter-summary">
        <strong>Filtros activos:</strong>
        Hogares visibles: <strong>{len(filtrado):,} de {len(df):,} ({pct_activo:.1f}%)</strong> &nbsp;|&nbsp;
        Aire acondicionado: <strong>{describir_binario(ac_efectivo, "Con A/C", "Sin A/C")}</strong> &nbsp;|&nbsp;
        Paneles solares: <strong>{describir_binario(solar_efectivo, "Con paneles", "Sin paneles")}</strong> &nbsp;|&nbsp;
        Segmentos: <strong>{texto_seg}</strong> &nbsp;|&nbsp;
        Consumo: <strong>{rango_consumo[0]:,} – {rango_consumo[1]:,} kWh</strong>
    </div>
    """,
    unsafe_allow_html=True,
)

if filtrado.empty:
    st.warning(
        "Ningún hogar coincide con la combinación actual de filtros. "
        "Amplía el rango de consumo o restablece los filtros para continuar."
    )
    st.button(
        "Restablecer filtros ahora",
        key="btn_reset_vacio",
        on_click=restablecer_filtros,
        args=(segmentos_disponibles, consumo_max_limite),
    )
    st.stop()

# KPIs principales con referencia respecto al conjunto completo
media_global = float(df["consumo_mensual_kwh"].mean())
mediana_global = float(df["consumo_mensual_kwh"].median())
costo_global = float(df["costo_estimado_mxn"].mean())

total_filtrado = len(filtrado)
media_filtrada = float(filtrado["consumo_mensual_kwh"].mean())
mediana_filtrada = float(filtrado["consumo_mensual_kwh"].median())
costo_filtrado = float(filtrado["costo_estimado_mxn"].mean())

m1, m2, m3, m4 = st.columns(4)
m1.metric(
    "Hogares analizados",
    f"{total_filtrado:,}",
    delta=f"{pct_activo:.1f}% del total ({len(df):,})",
    delta_color="off",
)
m2.metric(
    "Consumo promedio",
    f"{media_filtrada:,.1f} kWh/mes",
    delta=f"{media_filtrada - media_global:+.1f} kWh vs. global",
    delta_color="inverse",
)
m3.metric(
    "Consumo mediano",
    f"{mediana_filtrada:,.1f} kWh/mes",
    delta=f"{mediana_filtrada - mediana_global:+.1f} kWh vs. global",
    delta_color="inverse",
)
m4.metric(
    "Costo estimado promedio",
    f"${costo_filtrado:,.2f} MXN/mes",
    delta=f"{costo_filtrado - costo_global:+.2f} MXN vs. global",
    delta_color="inverse",
)

tabla_segmentos_legible = construir_tabla_segmentos_legible(resumen_segmentos_base)
mapa_colores_seg_base = {
    f"Segmento {s}": COLORES_SEGMENTOS[i % len(COLORES_SEGMENTOS)]
    for i, s in enumerate(segmentos_disponibles)
}
mapa_colores_seg_etiqueta = {
    f"Segmento {s} · {mapa_nombres_segmento.get(s, '')}": COLORES_SEGMENTOS[
        i % len(COLORES_SEGMENTOS)
    ]
    for i, s in enumerate(segmentos_disponibles)
}

tab_panorama, tab_regresion, tab_kmeans, tab_solar, tab_privacidad = st.tabs(
    [
        "Panorama general",
        "Aire acondicionado y regresión",
        "Segmentación K-means",
        "Paneles solares",
        "Datos y privacidad",
    ]
)

# ---------------------------------------------------------------------------
# PESTAÑA 1: Panorama general
# ---------------------------------------------------------------------------
with tab_panorama:
    st.header("1. Distribución del consumo eléctrico")
    ctrl_p1, ctrl_p2, ctrl_p3 = st.columns(3)
    with ctrl_p1:
        mostrar_graf_panorama = st.checkbox(
            "Mostrar gráficas de distribución", value=True, key="pan_mostrar_graf"
        )
    with ctrl_p2:
        comparar_ac = st.checkbox(
            "Activar comparación con vs. sin A/C", value=True, key="pan_comp_ac"
        )
    with ctrl_p3:
        mostrar_info_panorama = st.checkbox(
            "Mostrar resumen estadístico y hallazgos", value=True, key="pan_info"
        )

    if mostrar_graf_panorama:
        col_izq, col_der = st.columns(2)
        with col_izq:
            fig_hist = px.histogram(
                filtrado,
                x="consumo_mensual_kwh",
                nbins=25,
                color_discrete_sequence=[COLOR_PRIMARIO],
                title="Distribución del consumo mensual (kWh)",
                labels={"consumo_mensual_kwh": "Consumo mensual (kWh)"},
            )
            fig_hist.add_vline(
                x=media_filtrada,
                line_dash="dash",
                line_color=COLOR_ACENTO,
                annotation_text=f"Media: {media_filtrada:.1f} kWh",
                annotation_position="top right",
            )
            fig_hist.update_yaxes(title_text="Número de hogares")
            st.plotly_chart(estilizar_figura(fig_hist), use_container_width=True)

        with col_der:
            if comparar_ac:
                resumen_ac = (
                    filtrado.groupby("tiene_aire_acondicionado", as_index=False)
                    .agg(
                        consumo_promedio=("consumo_mensual_kwh", "mean"),
                        hogares=("id_hogar", "count"),
                    )
                )
                resumen_ac["tipo_hogar"] = resumen_ac["tiene_aire_acondicionado"].map(
                    {0: "Sin aire acondicionado", 1: "Con aire acondicionado"}
                )
                fig_bar_ac = px.bar(
                    resumen_ac,
                    x="tipo_hogar",
                    y="consumo_promedio",
                    color="tipo_hogar",
                    color_discrete_map=COLORES_AC,
                    text=resumen_ac["consumo_promedio"].round(1),
                    hover_data={"hogares": True, "consumo_promedio": ":.1f"},
                    title="Consumo promedio según aire acondicionado (kWh/mes)",
                    labels={
                        "tipo_hogar": "Tipo de hogar",
                        "consumo_promedio": "Consumo promedio (kWh/mes)",
                        "hogares": "Hogares (n)",
                    },
                )
                fig_bar_ac.update_traces(texttemplate="%{text} kWh", textposition="outside")
                fig_bar_ac.update_layout(showlegend=False)
                st.plotly_chart(estilizar_figura(fig_bar_ac), use_container_width=True)
            else:
                st.info(
                    "La comparación por aire acondicionado está desactivada. "
                    "Activa el checkbox superior para visualizarla."
                )
    else:
        st.info("Las gráficas de distribución están ocultas según tu selección.")

    if mostrar_info_panorama:
        st.subheader("Estadísticas descriptivas de la selección actual")
        cols_resumen = [
            "habitantes",
            "superficie_m2",
            "electrodomesticos",
            "temperatura_promedio_c",
            "horas_aire_acondicionado_dia",
            "consumo_mensual_kwh",
            "costo_estimado_mxn",
        ]
        resumen_desc = (
            filtrado[cols_resumen]
            .describe()
            .T[["count", "mean", "std", "min", "50%", "max"]]
            .rename(
                index=ETIQUETAS_VARIABLES,
                columns={
                    "count": "Hogares (n)",
                    "mean": "Promedio",
                    "std": "Desv. estándar",
                    "min": "Mínimo",
                    "50%": "Mediana",
                    "max": "Máximo",
                },
            )
            .round(2)
        )
        st.dataframe(resumen_desc, use_container_width=True)

        st.subheader("Hallazgos y recomendaciones clave")
        st.markdown(
            """
            - **Aire acondicionado:** en los datos analizados, los hogares con aire acondicionado presentan un consumo promedio mayor. Se recomienda ajustar la temperatura, usar temporizadores y mejorar el aislamiento térmico.
            - **Horas de uso:** la correlación de Pearson de referencia en el análisis U4 (`r = 0.579`, `R² = 0.335`) muestra una asociación positiva moderada entre las horas diarias de uso y el consumo mensual.
            - **Paneles solares:** revisa la pestaña dedicada para comparar consumo y costo entre hogares con y sin paneles en este conjunto sintético.
            - **Segmentación K-means:** los tres perfiles permiten adaptar recomendaciones según equipamiento climático, presencia de paneles solares y nivel de consumo.
            """
        )

# ---------------------------------------------------------------------------
# PESTAÑA 2: Aire acondicionado y regresión
# ---------------------------------------------------------------------------
with tab_regresion:
    st.header("2. Uso del aire acondicionado y regresión lineal (OLS)")
    c_r1, c_r2, c_r3, c_r4 = st.columns(4)
    with c_r1:
        mostrar_graf_reg = st.checkbox(
            "Mostrar gráfica de dispersión", value=True, key="reg_mostrar_graf"
        )
    with c_r2:
        mostrar_tendencia_ols = st.checkbox(
            "Mostrar línea de tendencia OLS", value=True, key="reg_ols"
        )
    with c_r3:
        colorear_seg_reg = st.checkbox(
            "Diferenciar segmentos K-means", value=True, key="reg_color_seg"
        )
    with c_r4:
        mostrar_etiquetas_reg = st.checkbox(
            "Usar etiquetas descriptivas", value=True, key="reg_etiquetas_seg"
        )

    mostrar_info_reg = st.checkbox(
        "Mostrar detalle estadístico de correlación y regresión",
        value=True,
        key="reg_info",
    )

    stats_ols = calcular_regresion_ols(filtrado)
    stats_ols_con_ac = calcular_regresion_ols(
        filtrado[filtrado["tiene_aire_acondicionado"] == 1]
    )

    if mostrar_graf_reg:
        col_seg_reg = "segmento_etiqueta" if mostrar_etiquetas_reg else "segmento_base_txt"
        paleta_reg = (
            mapa_colores_seg_etiqueta if mostrar_etiquetas_reg else mapa_colores_seg_base
        )

        if colorear_seg_reg:
            fig_reg = px.scatter(
                filtrado,
                x="horas_aire_acondicionado_dia",
                y="consumo_mensual_kwh",
                color=col_seg_reg,
                color_discrete_map=paleta_reg,
                hover_data={
                    "id_hogar": True,
                    "habitantes": True,
                    "superficie_m2": ":.1f",
                    "costo_estimado_mxn": ":.2f",
                },
                labels={
                    "horas_aire_acondicionado_dia": "Horas de aire acondicionado al día (h/día)",
                    "consumo_mensual_kwh": "Consumo mensual (kWh)",
                    col_seg_reg: "Segmento K-means",
                },
                title="Relación entre horas diarias de aire acondicionado y consumo mensual",
            )
        else:
            fig_reg = px.scatter(
                filtrado,
                x="horas_aire_acondicionado_dia",
                y="consumo_mensual_kwh",
                color_discrete_sequence=[COLOR_PRIMARIO],
                hover_data={
                    "id_hogar": True,
                    "habitantes": True,
                    "superficie_m2": ":.1f",
                    "costo_estimado_mxn": ":.2f",
                },
                labels={
                    "horas_aire_acondicionado_dia": "Horas de aire acondicionado al día (h/día)",
                    "consumo_mensual_kwh": "Consumo mensual (kWh)",
                },
                title="Relación entre horas diarias de aire acondicionado y consumo mensual",
            )

        if mostrar_tendencia_ols and stats_ols is not None:
            x_min = float(filtrado["horas_aire_acondicionado_dia"].min())
            x_max = float(filtrado["horas_aire_acondicionado_dia"].max())
            x_linea = np.linspace(x_min, x_max, 50)
            y_linea = stats_ols["intercepto"] + stats_ols["pendiente"] * x_linea
            fig_reg.add_trace(
                go.Scatter(
                    x=x_linea,
                    y=y_linea,
                    mode="lines",
                    name=(
                        f"Tendencia OLS global "
                        f"(R² = {stats_ols['r2']:.3f})"
                    ),
                    line={"color": "#0f172a", "width": 2.5, "dash": "solid"},
                )
            )

        st.plotly_chart(
            estilizar_figura(fig_reg, titulo_leyenda="Segmento / Tendencia"),
            use_container_width=True,
        )
    else:
        st.info("La gráfica de dispersión y regresión está oculta según tu selección.")

    if mostrar_info_reg:
        if stats_ols is not None:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Correlación de Pearson (r)", f"{stats_ols['r']:.3f}")
            k2.metric("Coef. de determinación (R²)", f"{stats_ols['r2']:.3f}")
            k3.metric("Pendiente OLS", f"{stats_ols['pendiente']:+.2f} kWh / h")
            k4.metric("Observaciones en ajuste", f"{int(stats_ols['n']):,}")
            if stats_ols_con_ac is not None:
                st.caption(
                    f"En el subconjunto con aire acondicionado (n = {int(stats_ols_con_ac['n']):,}): "
                    f"r = {stats_ols_con_ac['r']:.3f}, R² = {stats_ols_con_ac['r2']:.3f}."
                )
        else:
            st.info(
                "No hay suficiente variación en horas de aire acondicionado para calcular "
                "la regresión OLS con los filtros actuales."
            )

        st.caption(
            "Referencia del análisis U4 (dataset completo original): r = 0.579 y R² = 0.335 — "
            "relación positiva moderada; asociación estadística no implica causalidad."
        )

# ---------------------------------------------------------------------------
# PESTAÑA 3: Segmentación K-means
# ---------------------------------------------------------------------------
with tab_kmeans:
    st.header("3. Perfiles de hogares: segmentación K-means (k = 3)")

    k_m1, k_m2, k_m3 = st.columns(3)
    k_m1.metric("Número de segmentos (k)", "3")
    k_m2.metric("Silhouette Score del modelo", f"{sil_score:.3f}")
    k_m3.metric("Variables estandarizadas", f"{len(VARIABLES_CLUSTER)}")

    ck1, ck2, ck3, ck4 = st.columns(4)
    with ck1:
        usar_etiquetas_seg = st.checkbox(
            "Mostrar etiquetas de segmentos K-means",
            value=True,
            key="km_etiquetas",
        )
    with ck2:
        mostrar_centroides_graf = st.checkbox(
            "Mostrar perfiles normalizados",
            value=True,
            key="km_mostrar_centroides",
        )
    with ck3:
        mostrar_disp_kmeans = st.checkbox(
            "Mostrar dispersión interactiva",
            value=True,
            key="km_mostrar_disp",
        )
    with ck4:
        mostrar_info_kmeans = st.checkbox(
            "Mostrar detalles metodológicos",
            value=True,
            key="km_info",
        )

    st.subheader("Resumen por perfil de segmento (dataset completo del modelo)")
    st.dataframe(tabla_segmentos_legible, use_container_width=True, hide_index=True)

    st.download_button(
        "Descargar tabla de segmentos K-means (CSV)",
        data=tabla_segmentos_legible.to_csv(index=False).encode("utf-8"),
        file_name="energy_home_segmentos_kmeans.csv",
        mime="text/csv",
        key="dl_segmentos_tab3",
    )

    col_seg_km = "segmento_etiqueta" if usar_etiquetas_seg else "segmento_base_txt"
    paleta_km = (
        mapa_colores_seg_etiqueta if usar_etiquetas_seg else mapa_colores_seg_base
    )

    if mostrar_centroides_graf:
        st.subheader("Perfiles normalizados de los centroides (puntaje Z)")
        vars_centroides_sel = st.multiselect(
            "Variables visibles en la gráfica de centroides",
            options=VARIABLES_CLUSTER,
            default=VARIABLES_CLUSTER,
            format_func=lambda v: ETIQUETAS_CORTAS_CLUSTER.get(v, v),
            key="km_vars_centroides",
        )
        if not vars_centroides_sel:
            st.info(
                "Selecciona al menos una variable para visualizar los perfiles normalizados."
            )
        else:
            centroides_vis = centroides_df[
                centroides_df["variable"].isin(vars_centroides_sel)
            ].copy()
            fig_centroides = px.bar(
                centroides_vis,
                x="variable_etiqueta",
                y="z_score",
                color=col_seg_km,
                barmode="group",
                color_discrete_map=paleta_km,
                hover_data={"promedio_real": ":.2f", "z_score": ":.2f"},
                labels={
                    "variable_etiqueta": "Variable del modelo",
                    "z_score": "Desviación estandarizada (z-score)",
                    "promedio_real": "Promedio en unidad original",
                    col_seg_km: "Segmento",
                },
                title="Comparación de centroides estandarizados (0 = promedio global del dataset)",
            )
            fig_centroides.add_hline(
                y=0, line_dash="dash", line_color="#475569", line_width=1.2
            )
            st.plotly_chart(
                estilizar_figura(fig_centroides, titulo_leyenda="Segmento K-means"),
                use_container_width=True,
            )

    if mostrar_disp_kmeans:
        st.subheader("Mapa de dispersión con variables seleccionables")
        sx1, sx2, sx3 = st.columns([2, 2, 1.5])
        with sx1:
            var_x = st.selectbox(
                "Variable en eje X",
                options=VARIABLES_DISPERSION,
                index=0,
                format_func=lambda v: ETIQUETAS_VARIABLES.get(v, v),
                key="km_var_x",
            )
        with sx2:
            var_y = st.selectbox(
                "Variable en eje Y",
                options=VARIABLES_DISPERSION,
                index=5,
                format_func=lambda v: ETIQUETAS_VARIABLES.get(v, v),
                key="km_var_y",
            )
        with sx3:
            st.write("")
            marcar_centroides_2d = st.checkbox(
                "Marcar centroides en el plano",
                value=True,
                key="km_marcar_cent_2d",
            )

        if var_x == var_y:
            st.info(
                "Selecciona dos variables distintas en los ejes X y Y para visualizar la dispersión."
            )
        else:
            fig_km_scatter = px.scatter(
                filtrado,
                x=var_x,
                y=var_y,
                color=col_seg_km,
                color_discrete_map=paleta_km,
                hover_data={
                    "id_hogar": True,
                    "habitantes": True,
                    "superficie_m2": ":.1f",
                    "paneles_solares": True,
                    "tiene_aire_acondicionado": True,
                },
                labels={
                    var_x: ETIQUETAS_VARIABLES.get(var_x, var_x),
                    var_y: ETIQUETAS_VARIABLES.get(var_y, var_y),
                    col_seg_km: "Segmento K-means",
                },
                title=(
                    f"Segmentación K-means: {ETIQUETAS_VARIABLES.get(var_x, var_x)} "
                    f"vs. {ETIQUETAS_VARIABLES.get(var_y, var_y)}"
                ),
            )

            if marcar_centroides_2d:
                cent_2d = (
                    df[df["segmento"].isin(segmento_efectivo)]
                    .groupby(["segmento", col_seg_km], as_index=False)[[var_x, var_y]]
                    .mean()
                )
                fig_km_scatter.add_trace(
                    go.Scatter(
                        x=cent_2d[var_x],
                        y=cent_2d[var_y],
                        mode="markers+text",
                        name="Centroides del modelo",
                        text=[f"C{int(s)}" for s in cent_2d["segmento"]],
                        textposition="top center",
                        marker={
                            "size": 14,
                            "symbol": "diamond",
                            "color": "#0f172a",
                            "line": {"width": 2, "color": "#ffffff"},
                        },
                    )
                )

            st.plotly_chart(
                estilizar_figura(fig_km_scatter, titulo_leyenda="Segmento K-means"),
                use_container_width=True,
            )

    if mostrar_info_kmeans:
        st.info(
            "El modelo K-means (k = 3, random_state = 42, n_init = 20) se entrena sobre las 8 "
            "variables estandarizadas del dataset completo para conservar etiquetas consistentes "
            "(0, 1 y 2) al aplicar filtros. Los nombres descriptivos ayudan a interpretar cada "
            "grupo sin alterar las etiquetas originales del modelo."
        )

# ---------------------------------------------------------------------------
# PESTAÑA 4: Paneles solares
# ---------------------------------------------------------------------------
with tab_solar:
    st.header("4. Comparativa de hogares con y sin paneles solares")

    cs1, cs2, cs3, cs4 = st.columns(4)
    with cs1:
        mostrar_graf_solar = st.checkbox(
            "Mostrar gráficas comparativas", value=True, key="sol_mostrar_graf"
        )
    with cs2:
        segmentar_ac_solar = st.checkbox(
            "Segmentar por uso de A/C", value=True, key="sol_seg_ac"
        )
    with cs3:
        mostrar_boxplot_solar = st.checkbox(
            "Mostrar distribución (boxplot)", value=False, key="sol_boxplot"
        )
    with cs4:
        mostrar_tabla_solar = st.checkbox(
            "Mostrar tabla e información adicional", value=True, key="sol_info"
        )

    solar_df = filtrado.copy()
    solar_df["grupo_solar"] = solar_df["paneles_solares"].map(
        {0: "Sin paneles solares", 1: "Con paneles solares"}
    )
    solar_df["grupo_ac"] = solar_df["tiene_aire_acondicionado"].map(
        {0: "Sin aire acondicionado", 1: "Con aire acondicionado"}
    )

    resumen_solar_simple = solar_df.groupby("grupo_solar", as_index=False).agg(
        hogares=("id_hogar", "count"),
        consumo_prom=("consumo_mensual_kwh", "mean"),
        costo_prom=("costo_estimado_mxn", "mean"),
    )

    con_paneles = resumen_solar_simple[
        resumen_solar_simple["grupo_solar"] == "Con paneles solares"
    ]
    sin_paneles = resumen_solar_simple[
        resumen_solar_simple["grupo_solar"] == "Sin paneles solares"
    ]

    sm1, sm2, sm3, sm4 = st.columns(4)
    if not con_paneles.empty:
        sm1.metric(
            "Consumo prom. (con paneles)",
            f"{con_paneles.iloc[0]['consumo_prom']:,.1f} kWh/mes",
            delta=f"n = {int(con_paneles.iloc[0]['hogares']):,}",
            delta_color="off",
        )
        sm2.metric(
            "Costo prom. (con paneles)",
            f"${con_paneles.iloc[0]['costo_prom']:,.2f} MXN/mes",
        )
    else:
        sm1.metric("Consumo prom. (con paneles)", "Sin datos filtrados")
        sm2.metric("Costo prom. (con paneles)", "Sin datos filtrados")

    if not sin_paneles.empty:
        sm3.metric(
            "Consumo prom. (sin paneles)",
            f"{sin_paneles.iloc[0]['consumo_prom']:,.1f} kWh/mes",
            delta=f"n = {int(sin_paneles.iloc[0]['hogares']):,}",
            delta_color="off",
        )
        sm4.metric(
            "Costo prom. (sin paneles)",
            f"${sin_paneles.iloc[0]['costo_prom']:,.2f} MXN/mes",
        )
    else:
        sm3.metric("Consumo prom. (sin paneles)", "Sin datos filtrados")
        sm4.metric("Costo prom. (sin paneles)", "Sin datos filtrados")

    if con_paneles.empty or sin_paneles.empty:
        st.info(
            "Con los filtros actuales solo hay hogares en una categoría de paneles solares. "
            "Incluye ambas categorías en el panel lateral para ver la comparación completa."
        )

    if mostrar_graf_solar:
        if segmentar_ac_solar:
            agrupado_solar = solar_df.groupby(
                ["grupo_solar", "grupo_ac"], as_index=False
            ).agg(
                hogares=("id_hogar", "count"),
                consumo_prom=("consumo_mensual_kwh", "mean"),
                costo_prom=("costo_estimado_mxn", "mean"),
            )
            col_s1, col_s2 = st.columns(2)
            with col_s1:
                fig_s_cons = px.bar(
                    agrupado_solar,
                    x="grupo_solar",
                    y="consumo_prom",
                    color="grupo_ac",
                    barmode="group",
                    color_discrete_map=COLORES_AC,
                    text=agrupado_solar["consumo_prom"].round(1),
                    hover_data={"hogares": True},
                    title="Consumo promedio por paneles solares y uso de A/C (kWh/mes)",
                    labels={
                        "grupo_solar": "Paneles solares",
                        "consumo_prom": "Consumo promedio (kWh/mes)",
                        "grupo_ac": "Aire acondicionado",
                        "hogares": "Hogares (n)",
                    },
                )
                fig_s_cons.update_traces(texttemplate="%{text} kWh", textposition="outside")
                st.plotly_chart(
                    estilizar_figura(fig_s_cons, titulo_leyenda="Aire acondicionado"),
                    use_container_width=True,
                )

            with col_s2:
                fig_s_cost = px.bar(
                    agrupado_solar,
                    x="grupo_solar",
                    y="costo_prom",
                    color="grupo_ac",
                    barmode="group",
                    color_discrete_map=COLORES_AC,
                    text=agrupado_solar["costo_prom"].round(0),
                    hover_data={"hogares": True},
                    title="Costo estimado promedio por paneles solares y uso de A/C (MXN/mes)",
                    labels={
                        "grupo_solar": "Paneles solares",
                        "costo_prom": "Costo promedio (MXN/mes)",
                        "grupo_ac": "Aire acondicionado",
                        "hogares": "Hogares (n)",
                    },
                )
                fig_s_cost.update_traces(texttemplate="$%{text}", textposition="outside")
                st.plotly_chart(
                    estilizar_figura(fig_s_cost, titulo_leyenda="Aire acondicionado"),
                    use_container_width=True,
                )
        else:
            col_s1, col_s2 = st.columns(2)
            with col_s1:
                fig_s_cons = px.bar(
                    resumen_solar_simple,
                    x="grupo_solar",
                    y="consumo_prom",
                    color="grupo_solar",
                    color_discrete_map=COLORES_SOLAR,
                    text=resumen_solar_simple["consumo_prom"].round(1),
                    hover_data={"hogares": True},
                    title="Consumo promedio según paneles solares (kWh/mes)",
                    labels={
                        "grupo_solar": "Paneles solares",
                        "consumo_prom": "Consumo promedio (kWh/mes)",
                        "hogares": "Hogares (n)",
                    },
                )
                fig_s_cons.update_traces(texttemplate="%{text} kWh", textposition="outside")
                fig_s_cons.update_layout(showlegend=False)
                st.plotly_chart(estilizar_figura(fig_s_cons), use_container_width=True)

            with col_s2:
                fig_s_cost = px.bar(
                    resumen_solar_simple,
                    x="grupo_solar",
                    y="costo_prom",
                    color="grupo_solar",
                    color_discrete_map=COLORES_SOLAR,
                    text=resumen_solar_simple["costo_prom"].round(0),
                    hover_data={"hogares": True},
                    title="Costo estimado promedio según paneles solares (MXN/mes)",
                    labels={
                        "grupo_solar": "Paneles solares",
                        "costo_prom": "Costo promedio (MXN/mes)",
                        "hogares": "Hogares (n)",
                    },
                )
                fig_s_cost.update_traces(texttemplate="$%{text}", textposition="outside")
                fig_s_cost.update_layout(showlegend=False)
                st.plotly_chart(estilizar_figura(fig_s_cost), use_container_width=True)

        if mostrar_boxplot_solar:
            color_box = "grupo_ac" if segmentar_ac_solar else "grupo_solar"
            mapa_box = COLORES_AC if segmentar_ac_solar else COLORES_SOLAR
            col_b1, col_b2 = st.columns(2)
            with col_b1:
                fig_box_cons = px.box(
                    solar_df,
                    x="grupo_solar",
                    y="consumo_mensual_kwh",
                    color=color_box,
                    color_discrete_map=mapa_box,
                    title="Distribución de consumo mensual (kWh)",
                    labels={
                        "grupo_solar": "Paneles solares",
                        "consumo_mensual_kwh": "Consumo mensual (kWh)",
                        "grupo_ac": "Aire acondicionado",
                    },
                )
                st.plotly_chart(estilizar_figura(fig_box_cons), use_container_width=True)
            with col_b2:
                fig_box_cost = px.box(
                    solar_df,
                    x="grupo_solar",
                    y="costo_estimado_mxn",
                    color=color_box,
                    color_discrete_map=mapa_box,
                    title="Distribución de costo estimado mensual (MXN)",
                    labels={
                        "grupo_solar": "Paneles solares",
                        "costo_estimado_mxn": "Costo estimado (MXN/mes)",
                        "grupo_ac": "Aire acondicionado",
                    },
                )
                st.plotly_chart(estilizar_figura(fig_box_cost), use_container_width=True)
    else:
        st.info("Las gráficas comparativas de paneles solares están ocultas.")

    if mostrar_tabla_solar:
        agrupadores = ["grupo_solar", "grupo_ac"] if segmentar_ac_solar else ["grupo_solar"]
        tabla_solar = (
            solar_df.groupby(agrupadores, as_index=False)
            .agg(
                hogares=("id_hogar", "count"),
                consumo_prom=("consumo_mensual_kwh", "mean"),
                consumo_med=("consumo_mensual_kwh", "median"),
                costo_prom=("costo_estimado_mxn", "mean"),
                costo_med=("costo_estimado_mxn", "median"),
            )
            .rename(
                columns={
                    "grupo_solar": "Paneles solares",
                    "grupo_ac": "Aire acondicionado",
                    "hogares": "Hogares (n)",
                    "consumo_prom": "Consumo prom. (kWh/mes)",
                    "consumo_med": "Consumo mediano (kWh/mes)",
                    "costo_prom": "Costo prom. (MXN/mes)",
                    "costo_med": "Costo mediano (MXN/mes)",
                }
            )
            .round(2)
        )
        st.dataframe(tabla_solar, use_container_width=True, hide_index=True)

        st.warning(
            "Nota interpretativa: esta comparativa es estrictamente descriptiva sobre un "
            "conjunto de datos sintético y transversal. Observar diferencias (o similitudes) en "
            "consumo o costo entre hogares con y sin paneles solares no permite demostrar "
            "causalidad ni atribuir reducciones directas al uso de paneles, ya que influyen "
            "otras variables del hogar (superficie, habitantes, electrodomésticos y uso de A/C)."
        )

# ---------------------------------------------------------------------------
# PESTAÑA 5: Datos y privacidad
# ---------------------------------------------------------------------------
with tab_privacidad:
    st.header("5. Exploración de datos, descargas y privacidad")

    cd1, cd2 = st.columns(2)
    with cd1:
        mostrar_tabla_datos = st.checkbox(
            "Mostrar tabla de datos filtrados", value=True, key="dat_mostrar_tabla"
        )
    with cd2:
        mostrar_aviso_tecnico = st.checkbox(
            "Mostrar detalle de columnas descargables", value=True, key="dat_info_dl"
        )

    cols_exportar = [
        c for c in filtrado.columns if c not in {"segmento_base_txt", "segmento_etiqueta"}
    ]
    datos_exportar = filtrado[cols_exportar]

    if mostrar_tabla_datos:
        columnas_disponibles = cols_exportar
        columnas_defecto = [
            col
            for col in [
                "id_hogar",
                "habitantes",
                "superficie_m2",
                "electrodomesticos",
                "tiene_aire_acondicionado",
                "horas_aire_acondicionado_dia",
                "paneles_solares",
                "temperatura_promedio_c",
                "consumo_mensual_kwh",
                "costo_estimado_mxn",
                "segmento",
                "segmento_nombre",
            ]
            if col in columnas_disponibles
        ]
        columnas_ver = st.multiselect(
            "Selecciona las columnas a mostrar en la tabla",
            options=columnas_disponibles,
            default=columnas_defecto,
            key="dat_cols_tabla",
        )
        if columnas_ver:
            st.dataframe(datos_exportar[columnas_ver], use_container_width=True, hide_index=True)
        else:
            st.info("Selecciona al menos una columna para mostrar la tabla de registros.")

    st.subheader("Descarga de resultados")
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "Descargar datos filtrados (CSV)",
            data=datos_exportar.to_csv(index=False).encode("utf-8"),
            file_name="energy_home_datos_filtrados.csv",
            mime="text/csv",
            use_container_width=True,
            key="dl_datos_tab5",
        )
    with dl2:
        st.download_button(
            "Descargar tabla de segmentos K-means (CSV)",
            data=tabla_segmentos_legible.to_csv(index=False).encode("utf-8"),
            file_name="energy_home_segmentos_kmeans.csv",
            mime="text/csv",
            use_container_width=True,
            key="dl_segmentos_tab5",
        )

    st.divider()
    st.subheader("Privacidad y protección de datos")
    st.info(
        """
        - **Naturaleza sintética del dataset:** el archivo `dataset_consumo_energetico_hogares.csv` es un conjunto de datos sintético generado con fines académicos y educativos.
        - **Sin registros personales reales:** los identificadores (`HOG0001`–`HOG1000`), consumos y costos simulados no corresponden a personas, domicilios ni tarifas oficiales de CFE.
        - **Recomendación para archivos propios:** si utilizas el cargador de CSV, **no subas** nombres, domicilios, teléfonos, correos electrónicos ni ningún otro dato personal identificable.
        - **Alcance de la aplicación:** el procesamiento se ejecuta únicamente en memoria durante tu sesión activa; esta aplicación **no** implementa cifrado de datos, autenticación de usuarios ni almacenamiento persistente seguro.
        """
    )

    if mostrar_aviso_tecnico:
        st.markdown(
            """
            **Contenido de los archivos descargables y uso responsable:**
            - `energy_home_datos_filtrados.csv`: incluye únicamente los registros visibles tras aplicar tus filtros actuales, con sus variables de vivienda y consumo (tras limpieza IQR), el número de `segmento` K-means original y su etiqueta descriptiva.
            - `energy_home_segmentos_kmeans.csv`: contiene únicamente métricas agregadas por segmento (conteo, promedios, porcentajes y unidades), sin registros individuales.
            - **Manejo responsable:** si cargas un archivo propio y exportas resultados, resguarda los CSV descargados de forma responsable y evita compartirlos si contienen información sensible.
            """
        )

st.divider()
st.caption("ENERGY HOME ANALYTICS | Proyecto académico INC-2505 · Datos sintéticos de uso educativo")
