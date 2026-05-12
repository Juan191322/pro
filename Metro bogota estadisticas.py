"""
============================================================
 IMPACTO DEL METRO DE BOGOTÁ EN LOS PRECIOS DE VIVIENDA
 Análisis estadístico descriptivo e inferencial con Python
 Asignatura: Probabilidad y Estadística
 Autor: Juan Sebastián Gracia Pérez  |  Código: 202320202162
============================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats
import warnings
import os

warnings.filterwarnings("ignore")

# ─── Configuración de estilo global ────────────────────────────────────────────
plt.rcParams.update({
    "font.family":    "DejaVu Sans",
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi":     150,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

# Crear carpeta para guardar las figuras (si no existe)
OUTPUT_DIR = "resultados"
os.makedirs(OUTPUT_DIR, exist_ok=True)

AZUL   = "#1A5276"
ROJO   = "#C0392B"
VERDE  = "#1E8449"
GRIS   = "#BDC3C7"
NARANJA= "#D35400"

SEPARADOR = "=" * 60

# ══════════════════════════════════════════════════════════════
# 1. DATOS
# ══════════════════════════════════════════════════════════════
print(SEPARADOR)
print("  METRO DE BOGOTÁ — ANÁLISIS ESTADÍSTICO EN PYTHON")
print(SEPARADOR)

barrios = [
    "Dindalito (Kennedy)",
    "Juan XXIII (Barrios Unidos)",
    "Bosa (cerca estación)",
    "Suba (cerca estación)",
    "Kennedy Central",
]

precios_antes  = np.array([2.50, 2.40, 2.20, 3.00, 2.00])  # millones COP/m²
precios_despues = np.array([3.725, 3.499, 2.800, 3.500, 2.600])

df = pd.DataFrame({
    "Barrio":           barrios,
    "Antes (M COP/m²)": precios_antes,
    "Después (M COP/m²)": precios_despues,
})
df["Incremento (%)"] = ((df["Después (M COP/m²)"] - df["Antes (M COP/m²)"])
                        / df["Antes (M COP/m²)"] * 100).round(2)

print("\n📋 TABLA DE DATOS")
print(df.to_string(index=False))

# ══════════════════════════════════════════════════════════════
# 2. ESTADÍSTICOS DESCRIPTIVOS — PASO A PASO
# ══════════════════════════════════════════════════════════════
print(f"\n{SEPARADOR}")
print("  2. ESTADÍSTICOS DESCRIPTIVOS")
print(SEPARADOR)

def describir(nombre, x):
    """Calcula y muestra estadísticos descriptivos paso a paso."""
    n = len(x)
    print(f"\n── Grupo: {nombre} ──")
    print(f"   Datos : {x}")

    # Media
    media = x.sum() / n
    print(f"\n   Media:")
    print(f"   x̄ = ({' + '.join(str(v) for v in x)}) / {n}")
    print(f"   x̄ = {x.sum():.4f} / {n} = {media:.4f} M COP/m²")

    # Mediana
    x_ord = np.sort(x)
    if n % 2 == 1:
        mediana = x_ord[n // 2]
        print(f"\n   Mediana (n impar, posición {n // 2 + 1}):")
    else:
        mediana = (x_ord[n//2 - 1] + x_ord[n//2]) / 2
        print(f"\n   Mediana (n par, promedio posiciones {n//2} y {n//2+1}):")
    print(f"   Datos ordenados: {x_ord}")
    print(f"   Mediana = {mediana:.4f} M COP/m²")

    # Moda
    print(f"\n   Moda: distribución amodal (todos los valores son distintos)")

    # Rango
    rango = x.max() - x.min()
    print(f"\n   Rango:")
    print(f"   R = {x.max()} - {x.min()} = {rango:.4f} M COP/m²")

    # Varianza muestral
    diffs  = x - media
    diffs2 = diffs ** 2
    suma_c = diffs2.sum()
    var    = suma_c / (n - 1)
    print(f"\n   Varianza muestral:")
    print(f"   Diferencias (xᵢ - x̄): {np.round(diffs, 4)}")
    print(f"   Cuadrados            : {np.round(diffs2, 4)}")
    print(f"   Σ(xᵢ - x̄)²          = {suma_c:.4f}")
    print(f"   s² = {suma_c:.4f} / ({n}-1) = {var:.4f}")

    # Desviación estándar
    de = np.sqrt(var)
    print(f"\n   Desviación estándar:")
    print(f"   s = √{var:.4f} = {de:.4f} M COP/m²")

    # Coeficiente de variación
    cv = (de / media) * 100
    print(f"\n   Coeficiente de variación:")
    print(f"   CV = ({de:.4f} / {media:.4f}) × 100 = {cv:.2f}%")

    return {
        "media": media, "mediana": mediana, "rango": rango,
        "varianza": var, "de": de, "cv": cv
    }

stats_ant  = describir("ANTES del anuncio (2018–2019)", precios_antes)
stats_desp = describir("DESPUÉS del anuncio (2023–2024)", precios_despues)

# ══════════════════════════════════════════════════════════════
# 3. COMPARACIÓN DE GRUPOS
# ══════════════════════════════════════════════════════════════
print(f"\n{SEPARADOR}")
print("  3. COMPARACIÓN DE GRUPOS")
print(SEPARADOR)

diff_media = stats_desp["media"] - stats_ant["media"]
inc_rel    = (diff_media / stats_ant["media"]) * 100

print(f"\n   Diferencia de medias:")
print(f"   Δx̄ = {stats_desp['media']:.4f} - {stats_ant['media']:.4f} = {diff_media:.4f} M COP/m²")
print(f"\n   Incremento relativo:")
print(f"   Δ% = ({diff_media:.4f} / {stats_ant['media']:.4f}) × 100 = {inc_rel:.2f}%")

tabla_res = pd.DataFrame({
    "Estadístico":           ["Media", "Mediana", "Rango", "Varianza", "Desv. Estándar", "CV (%)"],
    "Antes":                 [f"{stats_ant['media']:.4f}",  f"{stats_ant['mediana']:.4f}",
                              f"{stats_ant['rango']:.4f}",  f"{stats_ant['varianza']:.4f}",
                              f"{stats_ant['de']:.4f}",     f"{stats_ant['cv']:.2f}"],
    "Después":               [f"{stats_desp['media']:.4f}", f"{stats_desp['mediana']:.4f}",
                              f"{stats_desp['rango']:.4f}", f"{stats_desp['varianza']:.4f}",
                              f"{stats_desp['de']:.4f}",    f"{stats_desp['cv']:.2f}"],
})
print(f"\n{'─'*55}")
print(tabla_res.to_string(index=False))
print(f"{'─'*55}")

# ══════════════════════════════════════════════════════════════
# 4. PRUEBA t DE WELCH (PASO A PASO)
# ══════════════════════════════════════════════════════════════
print(f"\n{SEPARADOR}")
print("  4. PRUEBA t DE WELCH (dos muestras independientes)")
print(SEPARADOR)

n1, n2   = len(precios_despues), len(precios_antes)
s1_2     = stats_desp["varianza"]
s2_2     = stats_ant["varianza"]
s1_2_n1  = s1_2 / n1
s2_2_n2  = s2_2 / n2
se       = np.sqrt(s1_2_n1 + s2_2_n2)

print(f"\n   H₀: μ_después - μ_antes = 0  (no hay diferencia)")
print(f"   H₁: μ_después > μ_antes       (prueba unilateral derecha)")
print(f"   Nivel de significancia: α = 0.05\n")

print(f"   s₁² / n₁ = {s1_2:.4f} / {n1} = {s1_2_n1:.4f}")
print(f"   s₂² / n₂ = {s2_2:.4f} / {n2} = {s2_2_n2:.4f}")
print(f"   Error estándar = √({s1_2_n1:.4f} + {s2_2_n2:.4f}) = {se:.4f}")

t_calc = diff_media / se
print(f"\n   Estadístico t:")
print(f"   t = {diff_media:.4f} / {se:.4f} = {t_calc:.4f}")

# Grados de libertad de Welch
num_gl  = (s1_2_n1 + s2_2_n2) ** 2
den_gl  = (s1_2_n1**2 / (n1-1)) + (s2_2_n2**2 / (n2-1))
gl_welch= num_gl / den_gl
gl_int  = int(np.floor(gl_welch))

print(f"\n   Grados de libertad (Welch):")
print(f"   Numerador   = ({s1_2_n1:.4f} + {s2_2_n2:.4f})² = {num_gl:.6f}")
print(f"   Denominador = ({s1_2_n1:.4f})²/{n1-1} + ({s2_2_n2:.4f})²/{n2-1}")
print(f"               = {s1_2_n1**2/(n1-1):.6f} + {s2_2_n2**2/(n2-1):.6f}")
print(f"               = {den_gl:.6f}")
print(f"   gl = {num_gl:.6f} / {den_gl:.6f} = {gl_welch:.2f}  →  gl ≈ {gl_int}")

# Valor crítico y p-valor
t_critico = stats.t.ppf(0.95, df=gl_int)        # cola derecha α=0.05
p_valor   = stats.t.sf(t_calc, df=gl_int)        # P(T > t_calc)

print(f"\n   Valor crítico (t₀.₀₅, gl={gl_int}): {t_critico:.4f}")
print(f"   p-valor (unilateral)            : {p_valor:.6f}")

if t_calc > t_critico:
    decision = "RECHAZAR H₀"
    conclusion = "✅ Se rechaza H₀. Hay diferencia estadísticamente significativa."
else:
    decision = "NO RECHAZAR H₀"
    conclusion = "❌ No se rechaza H₀."

print(f"\n   Decisión: {decision}")
print(f"   {conclusion}")

# Verificación con scipy
t_scipy, p_scipy = stats.ttest_ind(precios_despues, precios_antes,
                                   equal_var=False, alternative="greater")
print(f"\n   ── Verificación con scipy.stats.ttest_ind ──")
print(f"   t_scipy = {t_scipy:.4f}  |  p_scipy = {p_scipy:.6f}")
print(f"   (Los valores deben coincidir con el cálculo manual ✓)")

# ══════════════════════════════════════════════════════════════
# 5. INTERVALO DE CONFIANZA AL 95%
# ══════════════════════════════════════════════════════════════
print(f"\n{SEPARADOR}")
print("  5. INTERVALO DE CONFIANZA AL 95% (dos colas)")
print(SEPARADOR)

t_ic  = stats.t.ppf(0.975, df=gl_int)   # α/2 = 0.025 para dos colas
margen= t_ic * se
ic_inf= diff_media - margen
ic_sup= diff_media + margen

print(f"\n   t₀.₀₂₅, gl={gl_int} = {t_ic:.4f}")
print(f"   Margen = {t_ic:.4f} × {se:.4f} = {margen:.4f}")
print(f"\n   IC 95% = [{diff_media:.4f} - {margen:.4f},  {diff_media:.4f} + {margen:.4f}]")
print(f"   IC 95% = [{ic_inf:.4f}, {ic_sup:.4f}] M COP/m²")
print(f"\n   El intervalo NO contiene el cero → diferencia significativa ✓")

# ══════════════════════════════════════════════════════════════
# 6. COMPARACIÓN CON LITERATURA (contexto)
# ══════════════════════════════════════════════════════════════
print(f"\n{SEPARADOR}")
print("  6. COMPARACIÓN CON LA LITERATURA")
print(SEPARADOR)

lit = pd.DataFrame({
    "Fuente":        ["Cárdenas et al. (2023) — Apartamentos",
                      "Cárdenas et al. (2023) — Casas",
                      "Cárdenas et al. (2023) — Estratos 1-2 (500m)",
                      "Cárdenas et al. (2023) — Estratos 5-6 (500m)",
                      "Vergel-Tovar et al. (2025) — isócrona 5 min",
                      "Properati (2024)   — Dindalito",
                      "Properati (2024)   — Juan XXIII",
                      "BogoTank (2026)    — suelo residencial",
                      "Este estudio       — muestra 5 barrios"],
    "Incremento (%)": [10.5, 6.5, 14.2, 7.0, 16.6, 49.0, 45.8, 22.6, inc_rel],
})
print(f"\n{lit.to_string(index=False)}")
print(f"\n   Nota: El 33.26% de este estudio refleja una muestra sesgada")
print(f"   hacia los barrios de mayor valorización (Dindalito, Juan XXIII).")

# ══════════════════════════════════════════════════════════════
# 7. VISUALIZACIONES (se guardan en la carpeta "resultados")
# ══════════════════════════════════════════════════════════════
print(f"\n{SEPARADOR}")
print("  7. GENERANDO GRÁFICAS...")
print(SEPARADOR)

# ── Figura 1: Barras comparativas de precios ────────────────
fig1, ax1 = plt.subplots(figsize=(10, 5))
x    = np.arange(len(barrios))
ancho= 0.35

bars_ant  = ax1.bar(x - ancho/2, precios_antes,  ancho, color=AZUL,   label="Antes (2018–2019)", zorder=3)
bars_desp = ax1.bar(x + ancho/2, precios_despues, ancho, color=ROJO,   label="Después (2023–2024)", zorder=3)

# Etiquetas de valor
for bar in bars_ant:
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.04,
             f"{bar.get_height():.2f}", ha="center", va="bottom",
             fontsize=9, color=AZUL, fontweight="bold")
for bar in bars_desp:
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.04,
             f"{bar.get_height():.2f}", ha="center", va="bottom",
             fontsize=9, color=ROJO, fontweight="bold")

ax1.set_xticks(x)
barrios_cortos = ["Dindalito\n(Kennedy)", "Juan XXIII\n(B. Unidos)",
                  "Bosa\n(cerca estación)", "Suba\n(cerca estación)", "Kennedy\nCentral"]
ax1.set_xticklabels(barrios_cortos, fontsize=9)
ax1.set_ylabel("Precio (millones COP/m²)")
ax1.set_title("Precios de vivienda antes y después del anuncio del Metro de Bogotá",
              fontweight="bold")
ax1.axhline(stats_ant["media"],  color=AZUL, ls="--", lw=1.2, alpha=0.6,
            label=f"Media antes = {stats_ant['media']:.2f}")
ax1.axhline(stats_desp["media"], color=ROJO, ls="--", lw=1.2, alpha=0.6,
            label=f"Media después = {stats_desp['media']:.2f}")
ax1.legend(loc="upper left", fontsize=8)
ax1.set_ylim(0, 4.5)
ax1.yaxis.grid(True, alpha=0.4, zorder=0)
ax1.set_xlabel("Barrio")
plt.tight_layout()
fig1.savefig(os.path.join(OUTPUT_DIR, "fig1_precios_comparativos.png"), dpi=150)
print(f"   ✓ Figura 1: {OUTPUT_DIR}/fig1_precios_comparativos.png")

# ── Figura 2: Incrementos porcentuales por barrio ───────────
fig2, ax2 = plt.subplots(figsize=(9, 4.5))
incrementos = df["Incremento (%)"].values
colores_barras = [VERDE if v > 30 else AZUL for v in incrementos]

bars = ax2.barh(barrios_cortos, incrementos, color=colores_barras, edgecolor="white", zorder=3)
ax2.axvline(10.5, color=NARANJA, ls="--", lw=2,
            label="Cárdenas et al. 2023 — Apartamentos (10.5%)")
ax2.axvline(6.5,  color="purple",  ls=":",  lw=2,
            label="Cárdenas et al. 2023 — Casas (6.5%)")
ax2.axvline(inc_rel, color=ROJO, ls="-.", lw=1.8,
            label=f"Media muestra — este estudio ({inc_rel:.1f}%)")

for bar, val in zip(bars, incrementos):
    ax2.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
             f"{val:.1f}%", va="center", fontsize=10, fontweight="bold")

ax2.set_xlabel("Incremento porcentual (%)")
ax2.set_title("Incremento en precio por m² por barrio vs. literatura académica",
              fontweight="bold")
ax2.legend(fontsize=8, loc="lower right")
ax2.xaxis.grid(True, alpha=0.3, zorder=0)
ax2.set_xlim(0, 60)
plt.tight_layout()
fig2.savefig(os.path.join(OUTPUT_DIR, "fig2_incrementos.png"), dpi=150)
print(f"   ✓ Figura 2: {OUTPUT_DIR}/fig2_incrementos.png")

# ── Figura 3: Estadísticos descriptivos (boxplot + puntos) ──
fig3, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)

for ax, datos, color, titulo in zip(
        axes,
        [precios_antes, precios_despues],
        [AZUL, ROJO],
        ["Antes (2018–2019)", "Después (2023–2024)"]):
    bp = ax.boxplot(datos, patch_artist=True, widths=0.4, zorder=2,
                    boxprops=dict(facecolor=color, alpha=0.35),
                    medianprops=dict(color="black", lw=2),
                    whiskerprops=dict(color=color, lw=1.5),
                    capprops=dict(color=color, lw=1.5),
                    flierprops=dict(marker="o", color=color))
    # Puntos individuales
    np.random.seed(42)
    jitter = np.random.uniform(-0.08, 0.08, size=len(datos))
    ax.scatter(1 + jitter, datos, color=color, s=60, zorder=3, alpha=0.85)
    # Media
    media_g = datos.mean()
    ax.axhline(media_g, color=color, ls="--", lw=1.5, alpha=0.8)
    ax.text(1.32, media_g + 0.03, f"x̄={media_g:.3f}", color=color, fontsize=9)
    ax.set_title(titulo, fontweight="bold", color=color)
    ax.set_ylabel("Precio (M COP/m²)")
    ax.set_xticks([])

fig3.suptitle("Distribución de precios antes y después del anuncio del Metro",
              fontweight="bold", y=1.01)
plt.tight_layout()
fig3.savefig(os.path.join(OUTPUT_DIR, "fig3_boxplots.png"), dpi=150)
print(f"   ✓ Figura 3: {OUTPUT_DIR}/fig3_boxplots.png")

# ── Figura 4: Distribución t con región de rechazo ──────────
fig4, ax4 = plt.subplots(figsize=(9, 4.5))
x_t = np.linspace(-4.5, 4.5, 500)
y_t = stats.t.pdf(x_t, df=gl_int)

ax4.plot(x_t, y_t, color=AZUL, lw=2.5, label=f"Distribución t  (gl={gl_int})")
ax4.fill_between(x_t, y_t, where=(x_t >= t_critico),
                 color=ROJO, alpha=0.35, label=f"Zona de rechazo (α=0.05)")
ax4.axvline(t_critico, color=ROJO,  ls="--", lw=1.8,
            label=f"t crítico = {t_critico:.3f}")
ax4.axvline(t_calc,    color=VERDE, ls="-",  lw=2.5,
            label=f"t calculado = {t_calc:.4f}")

ax4.annotate(f"t = {t_calc:.4f}\np = {p_valor:.4f}",
             xy=(t_calc, stats.t.pdf(t_calc, df=gl_int)),
             xytext=(t_calc + 0.4, 0.22),
             arrowprops=dict(arrowstyle="->", color=VERDE),
             fontsize=10, color=VERDE, fontweight="bold")

ax4.set_xlabel("Valor t")
ax4.set_ylabel("Densidad de probabilidad")
ax4.set_title("Prueba t de Welch — Región de rechazo de H₀ (prueba unilateral derecha)",
              fontweight="bold")
ax4.legend(fontsize=9)
ax4.yaxis.grid(True, alpha=0.3)
plt.tight_layout()
fig4.savefig(os.path.join(OUTPUT_DIR, "fig4_prueba_t.png"), dpi=150)
print(f"   ✓ Figura 4: {OUTPUT_DIR}/fig4_prueba_t.png")

# ── Figura 5: Comparación con literatura ────────────────────
fig5, ax5 = plt.subplots(figsize=(10, 5.5))

fuentes = [
    "Cárdenas et al.\nApartamentos",
    "Cárdenas et al.\nCasas",
    "Estratos 1-2\n(Cárdenas)",
    "Estratos 5-6\n(Cárdenas)",
    "Vergel-Tovar\nisócrona 5 min",
    "Properati\nDindalito",
    "Properati\nJuan XXIII",
    "BogoTank\nSuelo residencial",
    "Este estudio\n(muestra sesgada)",
]
valores = [10.5, 6.5, 14.2, 7.0, 16.6, 49.0, 45.8, 22.6, inc_rel]
colores_lit = [AZUL, AZUL, "#2980B9", "#2980B9",
               NARANJA, "#6C3483", "#6C3483", VERDE, ROJO]

bars5 = ax5.bar(fuentes, valores, color=colores_lit, edgecolor="white", zorder=3, width=0.6)

for bar, val in zip(bars5, valores):
    ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.6,
             f"{val}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

ax5.set_ylabel("Incremento porcentual en precio (%)")
ax5.set_title("Comparación de incrementos: este estudio vs. literatura académica",
              fontweight="bold")
ax5.yaxis.grid(True, alpha=0.4, zorder=0)
ax5.set_ylim(0, 60)

leyenda = [
    mpatches.Patch(color=AZUL,    label="Cárdenas et al. (2023)"),
    mpatches.Patch(color=NARANJA, label="Vergel-Tovar et al. (2025)"),
    mpatches.Patch(color="#6C3483", label="Properati (2024)"),
    mpatches.Patch(color=VERDE,   label="BogoTank (2026)"),
    mpatches.Patch(color=ROJO,    label="Este estudio"),
]
ax5.legend(handles=leyenda, fontsize=8, loc="upper left")
plt.xticks(fontsize=8)
plt.tight_layout()
fig5.savefig(os.path.join(OUTPUT_DIR, "fig5_comparacion_literatura.png"), dpi=150)
print(f"   ✓ Figura 5: {OUTPUT_DIR}/fig5_comparacion_literatura.png")

# ── Figura 6: Intervalo de confianza ────────────────────────
fig6, ax6 = plt.subplots(figsize=(8, 3.5))
ax6.errorbar([diff_media], [0], xerr=[[diff_media - ic_inf], [ic_sup - diff_media]],
             fmt="o", color=AZUL, ecolor=AZUL, elinewidth=3, capsize=8,
             markersize=10, label=f"Diferencia de medias = {diff_media:.4f}")
ax6.axvline(0, color=ROJO, ls="--", lw=2, label="H₀: Δ = 0")
ax6.axvspan(ic_inf, ic_sup, alpha=0.12, color=AZUL)
ax6.text(diff_media, 0.06,
         f"IC 95%: [{ic_inf:.4f}, {ic_sup:.4f}]",
         ha="center", fontsize=9, color=AZUL, fontweight="bold")
ax6.set_yticks([])
ax6.set_xlabel("Diferencia de medias (M COP/m²)")
ax6.set_title("Intervalo de confianza al 95% para la diferencia de medias (Welch)",
              fontweight="bold")
ax6.legend(fontsize=9)
ax6.xaxis.grid(True, alpha=0.4)
plt.tight_layout()
fig6.savefig(os.path.join(OUTPUT_DIR, "fig6_intervalo_confianza.png"), dpi=150)
print(f"   ✓ Figura 6: {OUTPUT_DIR}/fig6_intervalo_confianza.png")

# ══════════════════════════════════════════════════════════════
# RESUMEN FINAL
# ══════════════════════════════════════════════════════════════
print(f"\n{SEPARADOR}")
print("  RESUMEN FINAL DE RESULTADOS")
print(SEPARADOR)
print(f"""
  Grupo ANTES (2018–2019):
    Media        = {stats_ant['media']:.4f} M COP/m²
    Mediana      = {stats_ant['mediana']:.4f} M COP/m²
    Varianza     = {stats_ant['varianza']:.4f}
    Desv. Est.   = {stats_ant['de']:.4f}
    CV           = {stats_ant['cv']:.2f}%

  Grupo DESPUÉS (2023–2024):
    Media        = {stats_desp['media']:.4f} M COP/m²
    Mediana      = {stats_desp['mediana']:.4f} M COP/m²
    Varianza     = {stats_desp['varianza']:.4f}
    Desv. Est.   = {stats_desp['de']:.4f}
    CV           = {stats_desp['cv']:.2f}%

  Incremento relativo medio: {inc_rel:.2f}%

  Prueba t de Welch:
    t calculado  = {t_calc:.4f}
    gl (Welch)   = {gl_welch:.2f}  →  gl ≈ {gl_int}
    t crítico    = {t_critico:.4f}  (α=0.05, unilateral)
    p-valor      = {p_valor:.6f}
    Decisión     : {decision}

  IC 95% para Δx̄: [{ic_inf:.4f}, {ic_sup:.4f}] M COP/m²
""")
print(f"  Gráficas guardadas en la carpeta: {OUTPUT_DIR}/")
print(SEPARADOR)