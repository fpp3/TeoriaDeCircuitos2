#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
graficar_escalon.py - Graficas de respuesta al escalon (TP3, Ejercicio 1)

Lee todos los archivos CSV en tp3/sources/rta_escalon/ (capturados con graficador.py)
y genera graficas de las capturas completas, el detalle de los flancos de subida y
bajada con sus parametros caracteristicos (Mp, tp, ts, tr, zeta, wn, fn), y la
comparacion frente al modelo teorico Butterworth de 2do orden (fc = 10 Hz).

Salida: imagenes PNG en tp3/images/
"""
from pathlib import Path
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "sources" / "rta_escalon"
OUT_DIR = BASE_DIR / "images"


def cargar_csv(ruta: Path):
    """Carga un CSV de captura (t, entrada, salida) y su encabezado."""
    with ruta.open("r", encoding="utf-8") as fh:
        cabecera = fh.readline().strip()
    datos = np.loadtxt(ruta, delimiter=",", comments="#")
    t = datos[:, 0]
    x = datos[:, 1]
    y = datos[:, 2]
    info = {}
    for campo in cabecera.lstrip("# ").split():
        if "=" in campo:
            k, v = campo.split("=", 1)
            info[k] = v
    fs = float(info.get("fs", 0.0)) or 1.0 / (t[1] - t[0])
    return t, x, y, fs, info


def detectar_flancos(x: np.ndarray, umbral: float = 0.5):
    """Devuelve indices de la primera muestra posterior al salto de subida y bajada."""
    dx = np.diff(x)
    subidas = np.where(dx > umbral)[0] + 1
    bajadas = np.where(dx < -umbral)[0] + 1
    return subidas, bajadas


def analizar_flanco(t: np.ndarray, y: np.ndarray, idx0: int, subida: bool = True):
    """
    Calcula metricas de respuesta al escalon para un flanco que inicia en idx0.
    Devuelve diccionario con y0, yss, mp_pct, tp_ms, ts2_ms, ts5_ms, tr_ms, zeta, wn, fn.
    """
    dt = float(t[1] - t[0])
    pre_ini = max(0, idx0 - 150)
    pre_fin = max(1, idx0 - 2)
    y0 = float(np.mean(y[pre_ini:pre_fin]))

    post_ini = min(len(y) - 1, idx0 + 300)
    post_fin = min(len(y), idx0 + 700)
    yss = float(np.mean(y[post_ini:post_fin]))
    salto = yss - y0

    win = min(len(y) - idx0, 500)
    y_seg = y[idx0 : idx0 + win]
    t_rel = np.arange(win) * dt

    # Normalizado de 0 (y0) a 1 (yss)
    y_norm = (y_seg - y0) / salto

    pk_idx = int(np.argmax(y_norm))
    tp_s = float(t_rel[pk_idx])
    y_pk = float(y_seg[pk_idx])
    mp_frac = float(y_norm[pk_idx] - 1.0)
    mp_pct = mp_frac * 100.0

    # Tiempo de establecimiento al 2% y 5%
    err = np.abs(y_norm - 1.0)
    fuera_2 = np.where(err > 0.02)[0]
    ts2_s = float((fuera_2[-1] + 1) * dt) if len(fuera_2) else 0.0
    fuera_5 = np.where(err > 0.05)[0]
    ts5_s = float((fuera_5[-1] + 1) * dt) if len(fuera_5) else 0.0

    # Tiempo de subida / bajada (10% a 90% del salto) con interpolacion lineal
    def cruzar_nivel(nivel: float) -> float:
        cruces = np.where(y_norm >= nivel)[0]
        if len(cruces) == 0:
            return float("nan")
        k = int(cruces[0])
        if k == 0:
            return float(t_rel[0])
        y1, y2 = y_norm[k - 1], y_norm[k]
        frac = (nivel - y1) / (y2 - y1) if y2 != y1 else 0.0
        return float(t_rel[k - 1] + frac * dt)

    t10 = cruzar_nivel(0.10)
    t90 = cruzar_nivel(0.90)
    tr_s = t90 - t10

    # Identificacion de 2do orden a partir de Mp y tp
    if mp_frac > 0:
        ln_mp = math.log(mp_frac)
        zeta = -ln_mp / math.sqrt(math.pi ** 2 + ln_mp ** 2)
        wd = math.pi / tp_s
        wn = wd / math.sqrt(1.0 - zeta ** 2)
        fn = wn / (2.0 * math.pi)
    else:
        zeta, wn, fn = float("nan"), float("nan"), float("nan")

    return {
        "y0": y0,
        "yss": yss,
        "y_pk": y_pk,
        "mp_pct": mp_pct,
        "tp_ms": tp_s * 1e3,
        "ts2_ms": ts2_s * 1e3,
        "ts5_ms": ts5_s * 1e3,
        "tr_ms": tr_s * 1e3,
        "zeta": zeta,
        "wn": wn,
        "fn": fn,
    }


def respuesta_butterworth_continua(t_s: np.ndarray, fc: float = 10.0) -> np.ndarray:
    """Respuesta al escalon unitario de H(s) Butterworth 2do orden (zeta = 1/sqrt(2))."""
    wn = 2.0 * math.pi * fc
    zeta = 1.0 / math.sqrt(2.0)
    wd = wn * math.sqrt(1.0 - zeta ** 2)
    y = np.zeros_like(t_s, dtype=float)
    m = t_s >= 0.0
    tm = t_s[m]
    y[m] = 1.0 - np.exp(-zeta * wn * tm) * (
        np.cos(wd * tm) + (zeta / math.sqrt(1.0 - zeta ** 2)) * np.sin(wd * tm)
    )
    return y


def respuesta_butterworth_bilineal(n_pre: int, n_post: int, fc: float = 10.0, fs: float = 1000.0) -> np.ndarray:
    """Respuesta al escalon unitario del filtro IIR bilineal con prewarp en fc."""
    w0 = 2.0 * math.pi * fc
    K = w0 / math.tan(math.pi * fc / fs)
    a0_s, a1_s, a2_s = 1.0, math.sqrt(2.0) * w0, w0 ** 2
    b2_s = w0 ** 2
    den0 = a0_s * K ** 2 + a1_s * K + a2_s
    B = np.array([b2_s, 2.0 * b2_s, b2_s]) / den0
    A = np.array([den0, 2.0 * a2_s - 2.0 * a0_s * K ** 2, a0_s * K ** 2 - a1_s * K + a2_s]) / den0

    total = n_pre + n_post
    u = np.zeros(total, dtype=float)
    u[n_pre:] = 1.0
    y = np.zeros(total, dtype=float)
    for n in range(total):
        x0 = u[n]
        x1 = u[n - 1] if n >= 1 else 0.0
        x2 = u[n - 2] if n >= 2 else 0.0
        y1 = y[n - 1] if n >= 1 else 0.0
        y2 = y[n - 2] if n >= 2 else 0.0
        y[n] = B[0] * x0 + B[1] * x1 + B[2] * x2 - A[1] * y1 - A[2] * y2
    return y


def graficar_captura_unica(cap, ruta_salida: Path):
    """Vista completa de una sola captura (escalon_0.csv) en tamano grande."""
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    t = cap["t"]
    x = cap["x"]
    y = cap["y"]
    ax.plot(t, x, color="#94a3b8", linewidth=1.2, alpha=0.9, label="Entrada $x(t)$")
    ax.plot(t, y, color="#1d4ed8", linewidth=2.2, label="Salida $y(t)$")
    ax.set_title(
        "Respuesta al escalón del filtro digital IIR ($f_s = 1\\,\\mathrm{kHz}$, onda cuadrada $0{,}5\\,\\mathrm{Hz}$)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Tiempo $t$ [s]", fontsize=10.5)
    ax.set_ylabel("Tensión [V]", fontsize=10.5)
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(0.35, 3.30)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=9.5, framealpha=0.94)
    fig.tight_layout()
    fig.savefig(ruta_salida, dpi=300)
    plt.close(fig)


def graficar_capturas_completas(capturas, ruta_salida: Path):
    """Figura 1: Vista completa (2x2) de los 4 archivos CSV."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True, sharey=True)
    for ax, cap in zip(axes.flat, capturas):
        t = cap["t"]
        x = cap["x"]
        y = cap["y"]
        ax.plot(t, x, color="#94a3b8", linewidth=1.0, alpha=0.85, label="Entrada $x(t)$")
        ax.plot(t, y, color="#1d4ed8", linewidth=1.8, label="Salida $y(t)$")
        ax.set_title(cap["nombre"], fontsize=11, fontweight="bold")
        ax.grid(True, which="both", linestyle="--", alpha=0.35)
        ax.set_xlim(t[0], t[-1])
        ax.set_ylim(0.35, 3.30)
        ax.legend(loc="upper right", fontsize=8.5, framealpha=0.9)

    axes[1, 0].set_xlabel("Tiempo $t$ [s]", fontsize=10.5)
    axes[1, 1].set_xlabel("Tiempo $t$ [s]", fontsize=10.5)
    axes[0, 0].set_ylabel("Tensión [V]", fontsize=10.5)
    axes[1, 0].set_ylabel("Tensión [V]", fontsize=10.5)

    fig.suptitle(
        "Respuesta al escalón del filtro digital IIR ($f_s = 1\\,\\mathrm{kHz}$, onda cuadrada $0{,}5\\,\\mathrm{Hz}$)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(ruta_salida, dpi=300)
    plt.close(fig)


def graficar_detalle_flanco(capturas, tipo: str, ruta_salida: Path):
    """
    Figura 2 y 3: Detalle alineado de los 4 flancos (subida o bajada), promedio y
    anotaciones de sobrepico/subpico, tiempo de pico y tiempo de establecimiento.
    """
    n_pre = 25
    n_post = 180
    dt_ms = 1.0
    t_ms = np.arange(-n_pre, n_post) * dt_ms

    x_mat, y_mat = [], []
    es_subida = tipo == "subida"

    fig, ax = plt.subplots(figsize=(10.5, 6.0))

    for cap in capturas:
        i0 = cap["idx_up"] if es_subida else cap["idx_down"]
        x_mat.append(cap["x"][i0 - n_pre : i0 + n_post])
        y_mat.append(cap["y"][i0 - n_pre : i0 + n_post])

    x_mean = np.mean(x_mat, axis=0)
    y_mean = np.mean(y_mat, axis=0)

    # Metricas sobre la curva promediada
    y_full_fake = y_mean
    # Calculo directo con y0 y yss tomados de las capturas completas alrededor del flanco
    y0_list, yss_list = [], []
    for cap in capturas:
        i0 = cap["idx_up"] if es_subida else cap["idx_down"]
        y = cap["y"]
        y0_list.append(np.mean(y[max(0, i0 - 150) : i0 - 2]))
        yss_list.append(np.mean(y[min(len(y) - 1, i0 + 300) : min(len(y), i0 + 700)]))
    y0 = float(np.mean(y0_list))
    yss = float(np.mean(yss_list))
    salto = yss - y0

    y_post = y_mean[n_pre:]
    t_post = t_ms[n_pre:]
    y_norm = (y_post - y0) / salto

    pk_i = int(np.argmax(y_norm))
    tp_ms = float(t_post[pk_i])
    y_pk = float(y_post[pk_i])
    mp_pct = float((y_norm[pk_i] - 1.0) * 100.0)

    err = np.abs(y_norm - 1.0)
    fuera_2 = np.where(err > 0.02)[0]
    ts2_ms = float(t_post[fuera_2[-1]] + dt_ms) if len(fuera_2) else 0.0

    # Curva teorica bilineal escalada a [y0, yss]
    y_teo_norm = respuesta_butterworth_bilineal(n_pre, n_post, fc=10.0, fs=1000.0)
    y_teo = y0 + salto * y_teo_norm

    ax.step(t_ms, x_mean, where="post", color="#94a3b8", linestyle="--", linewidth=1.3, label="Entrada $x(t)$")
    ax.plot(t_ms, y_mean, color="#1d4ed8", linewidth=2.5, label="Salida medida $y(t)$")
    ax.plot(t_ms, y_teo, color="#dc2626", linestyle=":", linewidth=2.0, label="Modelo Butterworth 2° orden ($f_c=10\\,\\mathrm{Hz}$)")

    # Banda +-2% alrededor de yss
    banda = 0.02 * abs(salto)
    ax.axhspan(yss - banda, yss + banda, color="#16a34a", alpha=0.12, label="Banda $\\pm 2\\%$ ($y_\\infty$)")
    ax.axhline(yss, color="#16a34a", linestyle="-.", linewidth=1.0, alpha=0.7)

    # Puntos notables: pico y establecimiento
    ax.scatter([tp_ms], [y_pk], color="#b91c1c", zorder=6, s=55)
    ax.axvline(tp_ms, color="#b91c1c", linestyle="--", linewidth=0.9, alpha=0.6)
    ax.axvline(ts2_ms, color="#15803d", linestyle="--", linewidth=0.9, alpha=0.7)

    # Parametros identificados
    mp_frac = mp_pct / 100.0
    ln_mp = math.log(mp_frac)
    zeta = -ln_mp / math.sqrt(math.pi ** 2 + ln_mp ** 2)
    wn = (math.pi / (tp_ms * 1e-3)) / math.sqrt(1.0 - zeta ** 2)
    fn = wn / (2.0 * math.pi)

    if es_subida:
        ax.annotate(
            f"Pico: $y_{{\\max}} = {y_pk:.3f}\\,\\mathrm{{V}}$\n$M_p = {mp_pct:.2f}\\%$, $t_p = {tp_ms:.0f}\\,\\mathrm{{ms}}$",
            xy=(tp_ms, y_pk),
            xytext=(tp_ms + 16, y_pk + 0.08),
            fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#b91c1c", alpha=0.95),
            arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.2),
        )
        ax.annotate(
            f"$t_s(2\\%) = {ts2_ms:.0f}\\,\\mathrm{{ms}}$",
            xy=(ts2_ms, yss - banda),
            xytext=(ts2_ms + 14, yss - 0.55),
            fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#15803d", alpha=0.95),
            arrowprops=dict(arrowstyle="->", color="#15803d", lw=1.2),
        )
        titulo = "Detalle del flanco ascendente (escalón $0{,}62\\,\\mathrm{V} \\rightarrow 3{,}00\\,\\mathrm{V}$)"
        ax.set_ylim(0.45, 3.35)
        loc_leg = "lower right"
        caja_y = 0.42
    else:
        ax.annotate(
            f"Subpico: $y_{{\\min}} = {y_pk:.3f}\\,\\mathrm{{V}}$\n$M_p = {mp_pct:.2f}\\%$, $t_p = {tp_ms:.0f}\\,\\mathrm{{ms}}$",
            xy=(tp_ms, y_pk),
            xytext=(tp_ms + 14, y_pk - 0.17),
            fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#b91c1c", alpha=0.95),
            arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.2),
        )
        ax.annotate(
            f"$t_s(2\\%) = {ts2_ms:.0f}\\,\\mathrm{{ms}}$",
            xy=(ts2_ms, yss + banda),
            xytext=(ts2_ms + 14, yss + 0.48),
            fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#15803d", alpha=0.95),
            arrowprops=dict(arrowstyle="->", color="#15803d", lw=1.2),
        )
        titulo = "Detalle del flanco descendente (escalón $3{,}00\\,\\mathrm{V} \\rightarrow 0{,}62\\,\\mathrm{V}$)"
        ax.set_ylim(0.26, 3.25)
        loc_leg = "upper right"
        caja_y = 0.55

    texto_id = (
        f"Parámetros identificados (promedio):\n"
        f"$y_0 = {y0:.3f}\\,\\mathrm{{V}},\\; y_\\infty = {yss:.3f}\\,\\mathrm{{V}}$\n"
        f"$\\zeta = {zeta:.4f},\\; \\omega_n = {wn:.2f}\\,\\mathrm{{rad/s}}$ ($f_n = {fn:.2f}\\,\\mathrm{{Hz}}$)"
    )
    ax.text(
        0.98,
        caja_y,
        texto_id,
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8fafc", edgecolor="#64748b", alpha=0.95),
    )

    ax.set_title(titulo, fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Tiempo relativo al escalón $t - t_0$ [ms]", fontsize=10.5)
    ax.set_ylabel("Tensión [V]", fontsize=10.5)
    ax.set_xlim(-n_pre, n_post - 1)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc=loc_leg, fontsize=8.8, framealpha=0.92, ncol=1)

    fig.tight_layout()
    fig.savefig(ruta_salida, dpi=300)
    plt.close(fig)


def graficar_comparativa_teorica(capturas, ruta_salida: Path):
    """
    Figura 4: Respuesta normalizada (0 -> 1) comparando promedio de subida y bajada
    contra Butterworth 2do orden continuo H(s) y discreto bilineal H(z), mas error residual.
    """
    n_pre = 20
    n_post = 180
    dt_ms = 1.0
    t_ms = np.arange(-n_pre, n_post) * dt_ms
    t_s = t_ms * 1e-3

    sub_norm, baj_norm = [], []
    for cap in capturas:
        y = cap["y"]
        # Subida
        i_up = cap["idx_up"]
        y0_u = float(np.mean(y[max(0, i_up - 150) : i_up - 2]))
        yss_u = float(np.mean(y[i_up + 300 : i_up + 700]))
        sub_norm.append((y[i_up - n_pre : i_up + n_post] - y0_u) / (yss_u - y0_u))
        # Bajada
        i_dn = cap["idx_down"]
        y0_d = float(np.mean(y[i_dn - 150 : i_dn - 2]))
        yss_d = float(np.mean(y[min(len(y) - 1, i_dn + 200) : min(len(y), i_dn + 600)]))
        baj_norm.append((y[i_dn - n_pre : i_dn + n_post] - y0_d) / (yss_d - y0_d))

    sub_mean = np.mean(sub_norm, axis=0)
    baj_mean = np.mean(baj_norm, axis=0)
    y_bilineal = respuesta_butterworth_bilineal(n_pre, n_post, fc=10.0, fs=1000.0)
    y_cont = respuesta_butterworth_continua(t_s, fc=10.0)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10.5, 6.8), sharex=True, gridspec_kw={"height_ratios": [2.4, 1.0]}
    )

    ax1.plot(t_ms, sub_mean, color="#1d4ed8", linewidth=2.2, label="Medido promedio (flanco subida)")
    ax1.plot(t_ms, baj_mean, color="#0d9488", linewidth=1.8, linestyle="--", label="Medido promedio (flanco bajada)")
    ax1.plot(t_ms, y_bilineal, color="#dc2626", linewidth=1.8, linestyle=":", label="Teórico discreto $H(z)$ bilineal ($f_c=10\\,\\mathrm{Hz}$)")
    ax1.plot(t_ms, y_cont, color="#f59e0b", linewidth=1.3, alpha=0.8, label="Teórico continuo $H(s)$ Butterworth ($\\zeta=1/\\sqrt{2}$)")

    ax1.axhline(1.0, color="#64748b", linestyle="-.", linewidth=0.9, alpha=0.6)
    ax1.axhspan(0.98, 1.02, color="#16a34a", alpha=0.1, label="Banda $\\pm 2\\%$")
    ax1.set_ylabel("Respuesta normalizada", fontsize=10.5)
    ax1.set_title(
        "Comparación normalizada vs. modelo teórico Butterworth 2° orden ($f_c = 10\\,\\mathrm{Hz}$, $f_s = 1\\,\\mathrm{kHz}$)",
        fontsize=12,
        fontweight="bold",
    )
    ax1.set_ylim(-0.08, 1.12)
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.8, framealpha=0.92)

    err_sub = (sub_mean - y_bilineal) * 100.0
    err_baj = (baj_mean - y_bilineal) * 100.0
    ax2.plot(t_ms, err_sub, color="#1d4ed8", linewidth=1.5, label="Error subida vs. $H(z)$")
    ax2.plot(t_ms, err_baj, color="#0d9488", linewidth=1.3, linestyle="--", label="Error bajada vs. $H(z)$")
    ax2.axhline(0.0, color="#64748b", linewidth=0.9)
    ax2.set_xlabel("Tiempo relativo al escalón $t - t_0$ [ms]", fontsize=10.5)
    ax2.set_ylabel("Error [%]", fontsize=10.5)
    ax2.set_xlim(-n_pre, n_post - 1)
    ax2.grid(True, which="both", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(ruta_salida, dpi=300)
    plt.close(fig)


def main():
    archivos = sorted(DATA_DIR.glob("*.csv"))
    if not archivos:
        raise FileNotFoundError(f"No se encontraron archivos CSV en {DATA_DIR}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    capturas = []

    print(f"Archivos encontrados en {DATA_DIR}: {len(archivos)}")
    print("-" * 92)
    print(f"{'Archivo':<14} {'Flanco':<7} {'y0 [V]':>7} {'yss [V]':>8} {'Mp [%]':>7} {'tp [ms]':>8} {'ts2% [ms]':>10} {'tr [ms]':>8} {'zeta':>7} {'fn [Hz]':>8}")
    print("-" * 92)

    for ruta in archivos:
        t, x, y, fs, info = cargar_csv(ruta)
        subidas, bajadas = detectar_flancos(x)
        idx_up = int(subidas[0])
        idx_down = int(bajadas[0])

        m_up = analizar_flanco(t, y, idx_up, subida=True)
        m_dn = analizar_flanco(t, y, idx_down, subida=False)

        for etiqueta, m in [("Subida", m_up), ("Bajada", m_dn)]:
            print(
                f"{ruta.name:<14} {etiqueta:<7} {m['y0']:7.4f} {m['yss']:8.4f} "
                f"{m['mp_pct']:7.2f} {m['tp_ms']:8.1f} {m['ts2_ms']:10.1f} {m['tr_ms']:8.2f} "
                f"{m['zeta']:7.4f} {m['fn']:8.2f}"
            )

        capturas.append(
            {
                "nombre": ruta.name,
                "t": t,
                "x": x,
                "y": y,
                "fs": fs,
                "info": info,
                "idx_up": idx_up,
                "idx_down": idx_down,
                "m_up": m_up,
                "m_dn": m_dn,
            }
        )

    print("-" * 92)

    salidas = [
        OUT_DIR / "escalon_captura_unica.png",
        OUT_DIR / "escalon_capturas_completas.png",
        OUT_DIR / "escalon_subida_detalle.png",
        OUT_DIR / "escalon_bajada_detalle.png",
        OUT_DIR / "escalon_comparativa_teorica.png",
    ]

    graficar_captura_unica(capturas[0], salidas[0])
    graficar_capturas_completas(capturas, salidas[1])
    graficar_detalle_flanco(capturas, "subida", salidas[2])
    graficar_detalle_flanco(capturas, "bajada", salidas[3])
    graficar_comparativa_teorica(capturas, salidas[4])

    print("\nGraficas generadas:")
    for s in salidas:
        print(f"  - {s}")


if __name__ == "__main__":
    main()
