
import streamlit as st
import pandas as pd
import numpy as np
import duckdb
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

st.set_page_config(page_title="AgroInsight | Rendimiento y riego", page_icon="ðŸŒ±", layout="wide")

st.markdown("""
<style>
.main {background-color: #f7faf7;}
[data-testid="stMetric"] {background: white; padding: 14px; border-radius: 12px; border: 1px solid #e4ece4;}
h1, h2, h3 {color: #174d35;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    con = duckdb.connect(database=":memory:")
    # Semilla determinista solicitada en la guÃ­a.
    con.execute("SELECT setseed(0.42)")
    con.execute("""
        CREATE TABLE telemetria AS
        WITH base AS (
            SELECT
                i AS parcela_id,
                ROUND(100 + random() * 200, 2) AS volumen_riego,
                ROUND(50 + random() * 100, 2) AS fertilizante_kg,
                ROUND(18 + random() * 14, 2) AS temperatura_c,
                CASE WHEN random() < 0.50
                     THEN 'Tratamiento_A' ELSE 'Tratamiento_B' END AS tipo_tratamiento,
                random() AS ruido_u
            FROM range(1, 101) AS t(i)
        )
        SELECT
            parcela_id, volumen_riego, fertilizante_kg, temperatura_c,
            tipo_tratamiento,
            ROUND(
                5.0 + (0.035 * volumen_riego) + (0.020 * fertilizante_kg)
                + CASE WHEN tipo_tratamiento = 'Tratamiento_B' THEN 1.8 ELSE 0.0 END
                + ((ruido_u * 1.6) - 0.8), 2
            ) AS rendimiento_ton
        FROM base
        ORDER BY parcela_id
    """)
    df = con.execute("SELECT * FROM telemetria").df()
    con.close()
    return df

df = load_data()
st.title("ðŸŒ± AgroInsight")
st.subheader("OptimizaciÃ³n inferencial del rendimiento agrÃ­cola y eficiencia de riego")
st.caption("Panel demostrativo con 100 parcelas simuladas de invernadero. Los datos son sintÃ©ticos y reproducibles.")

with st.sidebar:
    st.header("Filtros")
    tratamiento = st.multiselect(
        "Tipo de tratamiento",
        options=["Tratamiento_A", "Tratamiento_B"],
        default=["Tratamiento_A", "Tratamiento_B"]
    )
    riego_min, riego_max = st.slider(
        "Volumen de riego (mÂ³/ha)",
        min_value=100.0, max_value=300.0, value=(100.0, 300.0), step=1.0
    )
    st.markdown("---")
    st.caption("A = mÃ©todo tradicional Â· B = bioestimulante")

filtered = df[
    df["tipo_tratamiento"].isin(tratamiento)
    & df["volumen_riego"].between(riego_min, riego_max)
].copy()

if filtered.empty:
    st.warning("No hay registros para los filtros seleccionados. AmplÃ­a el rango o selecciona otro tratamiento.")
    st.stop()

# RegresiÃ³n mÃºltiple solicitada: rendimiento ~ riego + fertilizante.
X = sm.add_constant(df[["volumen_riego", "fertilizante_kg"]])
model = sm.OLS(df["rendimiento_ton"], X).fit()
pred = model.predict(X)
residuals = df["rendimiento_ton"] - pred
rmse = float(np.sqrt(np.mean(residuals ** 2)))

# Prueba unilateral: B > A, segÃºn H1: mu_B - mu_A > 0.
a = df.loc[df.tipo_tratamiento == "Tratamiento_A", "rendimiento_ton"]
b = df.loc[df.tipo_tratamiento == "Tratamiento_B", "rendimiento_ton"]
test = stats.ttest_ind(b, a, equal_var=True, alternative="greater")
n_a, n_b = len(a), len(b)
sp2 = (((n_a - 1) * a.var(ddof=1)) + ((n_b - 1) * b.var(ddof=1))) / (n_a + n_b - 2)
se_diff = np.sqrt(sp2 * (1/n_a + 1/n_b))
diff = b.mean() - a.mean()
crit = stats.t.ppf(0.975, n_a + n_b - 2)
ci_low, ci_high = diff - crit * se_diff, diff + crit * se_diff

c1, c2, c3, c4 = st.columns(4)
c1.metric("Rendimiento promedio", f"{filtered.rendimiento_ton.mean():.2f} t/ha")
c2.metric("RÂ² ajustado", f"{model.rsquared_adj:.3f}")
c3.metric("P-valor (B > A)", f"{test.pvalue:.4g}")
c4.metric("RMSE del modelo", f"{rmse:.3f} t/ha")

st.markdown("### Resumen del anÃ¡lisis")
left, right = st.columns(2)
with left:
    st.write("**HipÃ³tesis inferencial**")
    st.latex(r"H_0: \\mu_B-\\mu_A\\leq 0")
    st.latex(r"H_1: \\mu_B-\\mu_A>0")
    st.write(f"Diferencia de medias (B âˆ’ A): **{diff:.3f} t/ha**")
    st.write(f"IC del 95% bilateral para B âˆ’ A: **[{ci_low:.3f}, {ci_high:.3f}] t/ha**")
    if test.pvalue < 0.05:
        st.success("DecisiÃ³n: se rechaza Hâ‚€ al nivel Î± = 0.05. Hay evidencia estadÃ­stica de que B supera a A.")
    else:
        st.info("DecisiÃ³n: no se rechaza Hâ‚€ al nivel Î± = 0.05. No hay evidencia suficiente para afirmar que B supera a A.")
with right:
    st.write("**Modelo OLS**")
    st.code(
        f"Rendimiento = {model.params['const']:.3f}"
        f" + ({model.params['volumen_riego']:.4f} Ã— Riego)"
        f" + ({model.params['fertilizante_kg']:.4f} Ã— Fertilizante)"
    )
    st.write(f"RÂ²: **{model.rsquared:.4f}** Â· RÂ² ajustado: **{model.rsquared_adj:.4f}**")
    st.write(f"p-valor riego: **{model.pvalues['volumen_riego']:.4g}**")
    st.write(f"p-valor fertilizante: **{model.pvalues['fertilizante_kg']:.4g}**")

st.markdown("### Visualizaciones estadÃ­sticas")
g1, g2 = st.columns(2)
with g1:
    st.markdown("**1. Matriz de correlaciÃ³n de Pearson**")
    corr = filtered[["volumen_riego", "fertilizante_kg", "temperatura_c", "rendimiento_ton"]].corr()
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(corr, annot=True, cmap="YlGnBu", vmin=-1, vmax=1, fmt=".2f", ax=ax)
    ax.set_title("CorrelaciÃ³n entre variables")
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with g2:
    st.markdown("**2. DispersiÃ³n y lÃ­nea de regresiÃ³n OLS**")
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.regplot(data=filtered, x="volumen_riego", y="rendimiento_ton",
                scatter_kws={"alpha": 0.7}, line_kws={"color": "darkred"}, ax=ax)
    ax.set_xlabel("Volumen de riego (mÂ³/ha)")
    ax.set_ylabel("Rendimiento (t/ha)")
    ax.set_title("Rendimiento frente al riego")
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

g3, g4 = st.columns(2)
with g3:
    st.markdown("**3. ComparaciÃ³n de tratamientos (boxplot)**")
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.boxplot(data=filtered, x="tipo_tratamiento", y="rendimiento_ton", ax=ax)
    sns.stripplot(data=filtered, x="tipo_tratamiento", y="rendimiento_ton",
                  color="black", alpha=0.35, size=3, ax=ax)
    ax.set_xlabel("Tipo de tratamiento")
    ax.set_ylabel("Rendimiento (t/ha)")
    ax.set_title("DistribuciÃ³n del rendimiento por tratamiento")
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with g4:
    st.markdown("**4. Histograma de residuos del modelo**")
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.histplot(residuals, bins=14, stat="density", kde=True, ax=ax)
    ax.axvline(0, linestyle="--", linewidth=1)
    ax.set_xlabel("Residuo (observado âˆ’ predicho)")
    ax.set_title("DistribuciÃ³n de residuos OLS")
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

st.markdown("### Datos de parcelas")
st.dataframe(filtered, use_container_width=True, hide_index=True)
csv = filtered.to_csv(index=False).encode("utf-8")
st.download_button("Descargar datos filtrados (CSV)", data=csv,
                   file_name="telemetria_invernadero.csv", mime="text/csv")

with st.expander("Notas metodolÃ³gicas y limitaciones"):
    st.write("""
    - La base contiene 100 observaciones simuladas; no representa mediciones reales de campo.
    - La guÃ­a solicita temperatura en la matriz de correlaciÃ³n, aunque no aparece en la tabla mÃ­nima inicial. Por ello se agregÃ³ `temperatura_c` como variable complementaria simulada; no se incluyÃ³ como predictor en el OLS principal.
    - La prueba t es unilateral (B > A), coherente con la hipÃ³tesis alternativa de las fases 3 y 4 del documento.
    - El intervalo mostrado es bilateral al 95% para la diferencia B âˆ’ A, tal como solicita la guÃ­a.
    - La simulaciÃ³n y sus resultados sirven para demostrar el procedimiento; cualquier decisiÃ³n agronÃ³mica real requiere datos de campo y diseÃ±o experimental controlado.
    """)
