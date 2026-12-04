#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generar_graficas_informe.py - Genera todas las graficas del TP3 (Ejercicios 1 y 2)

Emplea unicamente numpy y matplotlib (sin dependencia de scipy), replicando
exactamente la logica de ej2_filtro_digital.py y superponiendo las mediciones
experimentales del TP3 (Bluepill) y del TP2 (Sallen-Key analogico).
"""
import csv
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO_DIR = Path(__file__).resolve().parent.parent.parent
TP3_DIR = REPO_DIR / "tp3"
TP2_DIR = REPO_DIR / "tp2"
OUT_DIR = TP3_DIR / "images"


# ---------------------------------------------------------------------------
# Utilidades comunes de procesamiento
# ---------------------------------------------------------------------------
def seccion_pb(K, f0, Q):
    w0 = 2.0 * math.pi * f0
    return [0.0, 0.0, K * w0 ** 2], [1.0, w0 / Q, w0 ** 2]


def seccion_pa(K, f0, Q):
    w0 = 2.0 * math.pi * f0
    return [K, 0.0, 0.0], [1.0, w0 / Q, w0 ** 2]


def bilineal_prewarp(num_s, den_s, fs, f0):
    b2, b1, b0 = (float(v) for v in num_s)
    a2, a1, a0 = (float(v) for v in den_s)
    K = 2.0 * math.pi * f0 / math.tan(math.pi * f0 / fs)
    d = a2 * K ** 2 + a1 * K + a0
    B0 = (b2 * K ** 2 + b1 * K + b0) / d
    B1 = (2.0 * b0 - 2.0 * b2 * K ** 2) / d
    B2 = (b2 * K ** 2 - b1 * K + b0) / d
    A1 = (2.0 * a0 - 2.0 * a2 * K ** 2) / d
    A2 = (a2 * K ** 2 - a1 * K + a0) / d
    return [B0, B1, B2], [1.0, A1, A2]


def eval_s(secciones, f):
    s = 1j * 2.0 * math.pi * f
    h = np.ones_like(f, dtype=complex)
    for num, den in secciones:
        h *= np.polyval(num, s) / np.polyval(den, s)
    return h


def freqz_sos(sos, f, fs):
    w = 2.0 * math.pi * f / fs
    z1 = np.exp(-1j * w)
    z2 = z1 ** 2
    h = np.ones_like(f, dtype=complex)
    for sec in sos:
        num = sec[0] + sec[1] * z1 + sec[2] * z2
        den = sec[3] + sec[4] * z1 + sec[5] * z2
        h *= num / den
    return h


def sosfilt_np(sos, x):
    """Filtrado IIR en cascada de secciones de 2do orden (forma directa I)."""
    y = np.asarray(x, dtype=float).copy()
    for sec in sos:
        b0, b1, b2, a0, a1, a2 = sec / sec[3]
        out = np.zeros_like(y)
        x1 = x2 = y1 = y2 = 0.0
        for n in range(len(y)):
            xn = y[n]
            yn = b0 * xn + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
            out[n] = yn
            x2, x1 = x1, xn
            y2, y1 = y1, yn
        y = out
    return y


def cuantizar(sos, bits):
    ent = int(math.ceil(math.log2(np.max(np.abs(sos)) + 1e-12))) + 1
    q = bits - ent
    return np.round(sos * 2 ** q) / 2 ** q, q


def espectro(v, fs):
    w = np.hanning(len(v))
    V = np.abs(np.fft.rfft((v - v.mean()) * w)) * 2.0 / w.sum()
    return np.fft.rfftfreq(len(v), 1.0 / fs), 20.0 * np.log10(V + 1e-9)


# ---------------------------------------------------------------------------
# Ejercicio 1: Bode digital medido vs H(z) y Sallen-Key TP2
# ---------------------------------------------------------------------------
def generar_ej1_bode():
    # Medicion TP3 Bluepill
    bode_csv = TP3_DIR / "sources" / "rta_frecuencia" / "bode_20261127_210644.csv"
    d = np.loadtxt(bode_csv, delimiter=",", comments="#")
    f_bp, mag_bp_db, fase_bp = d[:, 0], d[:, 4], d[:, 5]

    # Modelo H(z) Butterworth 2do orden fc=10 Hz, fs=1000 Hz
    fs_ej1 = 1000.0
    fc_ej1 = 10.0
    num_s, den_s = seccion_pb(1.0, fc_ej1, 1.0 / math.sqrt(2.0))
    b_z, a_z = bilineal_prewarp(num_s, den_s, fs_ej1, fc_ej1)
    sos_ej1 = np.array([b_z + a_z])

    f_grid = np.logspace(np.log10(0.8), np.log10(200.0), 1000)
    hz = freqz_sos(sos_ej1, f_grid, fs_ej1)
    hz_db = 20.0 * np.log10(np.abs(hz) + 1e-15)
    hz_ph = np.degrees(np.unwrap(np.angle(hz)))

    # Simulacion TP2 (normalizada a ganancia en DC para comparar forma de filtro)
    tp2_sim_csv = TP2_DIR / "sources" / "sim_out" / "ampli-instrumentacion-ac.csv"
    f_sim, ph_sim, db_sim = [], [], []
    with tp2_sim_csv.open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter=";")
        next(reader)
        for row in reader:
            if row and row[0].strip():
                f_sim.append(float(row[0].replace(",", ".")))
                ph_sim.append(float(row[1].replace(",", ".")))
                db_sim.append(float(row[2].replace(",", ".")))
    f_sim = np.array(f_sim)
    ph_sim = np.array(ph_sim)
    db_sim = np.array(db_sim) - db_sim[0]  # normalizado a 0 dB en baja frecuencia
    m_sim = (f_sim >= 0.8) & (f_sim <= 200.0)

    # Medicion TP2 (Tabla tab.ej1:dinamica de 2-acondicionamiento.tex)
    f_tp2_med = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 14.5, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0])
    db_tp2_med = np.array([0.00, 0.00, -0.15, -0.39, -0.64, -0.89, -1.24, -1.79, -2.27, -2.89, -6.09, -10.03, -15.60, -19.48, -23.56, -27.08, -29.58])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 6.8), sharex=True, gridspec_kw={"height_ratios": [1.35, 1.0]})

    ax1.semilogx(f_grid, hz_db, color="#1d4ed8", linewidth=2.0, label="Modelo $H(z)$ bilineal ($f_c=10\\,\\mathrm{Hz}, f_s=1\\,\\mathrm{kHz}$)")
    ax1.semilogx(f_bp, mag_bp_db, "o", color="#0ea5e9", markersize=4.5, markeredgecolor="#0369a1", label="Medición Bluepill (50 puntos)")
    ax1.semilogx(f_sim[m_sim], db_sim[m_sim], "--", color="#dc2626", linewidth=1.7, label="Sallen-Key TP2 simulado (normalizado)")
    ax1.semilogx(f_tp2_med, db_tp2_med, "s", color="#f59e0b", markersize=4.8, markeredgecolor="#b45309", label="Sallen-Key TP2 medido")

    ax1.axhline(-3.0, color="#64748b", linestyle=":", linewidth=1.0)
    ax1.axvline(10.0, color="#64748b", linestyle=":", linewidth=1.0)
    ax1.axvline(50.0, color="#16a34a", linestyle="--", linewidth=1.1, alpha=0.8)

    ax1.annotate(
        "50 Hz:\nBluepill: $-27{,}99\\,\\mathrm{dB}$\nTP2 med.: $-23{,}56\\,\\mathrm{dB}$",
        xy=(49.74, -27.99),
        xytext=(62, -20.5),
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#16a34a", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#16a34a", lw=1.1),
    )

    ax1.set_ylabel("Ganancia $|H|$ [dB]", fontsize=10.5)
    ax1.set_ylim(-52, 3)
    ax1.set_title("Ejercicio 1: Bode medido en Bluepill vs. $H(z)$ teórico y filtro Sallen-Key (TP2)", fontsize=11.8, fontweight="bold")
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower left", fontsize=8.5, framealpha=0.94)

    ax2.semilogx(f_grid, hz_ph, color="#1d4ed8", linewidth=2.0, label="Fase $H(z)$ teórica")
    ax2.semilogx(f_bp, fase_bp, "o", color="#0ea5e9", markersize=4.5, markeredgecolor="#0369a1", label="Fase medida Bluepill")
    ax2.semilogx(f_sim[m_sim], ph_sim[m_sim], "--", color="#dc2626", linewidth=1.7, label="Fase Sallen-Key TP2 simulado")
    ax2.axvline(10.0, color="#64748b", linestyle=":", linewidth=1.0)
    ax2.axvline(50.0, color="#16a34a", linestyle="--", linewidth=1.1, alpha=0.8)
    ax2.set_ylabel("Fase [°]", fontsize=10.5)
    ax2.set_xlabel("Frecuencia [Hz]", fontsize=10.5)
    ax2.set_xlim(0.8, 180.0)
    ax2.set_ylim(-185, 5)
    ax2.grid(True, which="both", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower left", fontsize=8.5, framealpha=0.94)

    fig.tight_layout()
    ruta = OUT_DIR / "ej1_bode_comparativa.png"
    fig.savefig(ruta, dpi=300)
    plt.close(fig)

    print("=== EJERCICIO 1 ===")
    print("Bilineal H(z) fc=10 Hz, fs=1000 Hz:")
    print(f"  B = {np.array2string(np.array(b_z), precision=8)}")
    print(f"  A = {np.array2string(np.array(a_z), precision=8)}")
    print(f"  Atenuacion teorica H(z) a 50 Hz: {20*np.log10(abs(freqz_sos(sos_ej1, np.array([50.0]), fs_ej1)[0])):.2f} dB")


def generar_ej1_aliasing():
    """Simula muestreo a fs=1 kHz y filtrado con H(z) para f_in = 950, 990 y 1010 Hz."""
    fs = 1000.0
    fc = 10.0
    num_s, den_s = seccion_pb(1.0, fc, 1.0 / math.sqrt(2.0))
    b_z, a_z = bilineal_prewarp(num_s, den_s, fs, fc)
    sos = np.array([b_z + a_z])

    n_total = 4096
    t_full = np.arange(n_total) / fs
    dc = 1.8
    amp = 0.5  # 1.0 Vpp sobre 1.8 V de continua

    f_inputs = [950.0, 990.0, 1010.0]
    fig, axes = plt.subplots(3, 2, figsize=(11.5, 7.6), sharex="col")

    print("\n=== EJERCICIO 1: ALIASING (simulado con H(z) a fs=1 kHz, Vin=1.0 Vpp) ===")
    for row, fin in enumerate(f_inputs):
        x = dc + amp * np.sin(2.0 * math.pi * fin * t_full)
        # Inicia el filtro en equilibrio DC para observar regimen permanente
        y_ac = sosfilt_np(sos, x - dc)
        y = dc + y_ac

        # Bloque estacionario de 2048 muestras (como en graficador.py)
        xb = x[1024 : 1024 + 2048]
        yb = y[1024 : 1024 + 2048]
        tb_ms = np.arange(2048)  # 1 ms/muestra

        vout_pp = float(np.max(yb) - np.min(yb))
        f_alias = abs(fin - fs)
        hz_val = freqz_sos(sos, np.array([f_alias]), fs)[0]
        hz_db = 20.0 * math.log10(abs(hz_val))

        fx, Ex = espectro(xb, fs)
        fy, Ey = espectro(yb, fs)
        px = float(Ex[np.argmax(Ex)])
        py = float(Ey[np.argmax(Ey)])
        f_pk = float(fx[np.argmax(Ex)])

        print(
            f"  fin={fin:6.1f} Hz -> f_alias={f_alias:4.1f} Hz (FFT={f_pk:5.2f} Hz) | "
            f"|H(z)|={hz_db:6.2f} dB | Ex={px:6.2f} dBV, Ey={py:6.2f} dBV | Vout_pp={vout_pp:.4f} V"
        )

        ax_t, ax_f = axes[row, 0], axes[row, 1]
        win = 200  # 200 ms -> 2 ciclos de 10 Hz / 10 ciclos de 50 Hz
        ax_t.plot(tb_ms[:win], xb[:win], "o-", color="#94a3b8", lw=0.8, ms=2.2, label="Muestras ADC $x[n]$")
        ax_t.plot(tb_ms[:win], yb[:win], color="#dc2626", lw=2.0, label="Salida $y[n]$")
        ax_t.set_ylabel("Tensión [V]", fontsize=9.8)
        ax_t.set_ylim(1.15, 2.62)
        ax_t.set_xlim(0, win)
        ax_t.set_title(
            f"$f_{{\\mathrm{{in}}}} = {fin:.0f}\\,\\mathrm{{Hz}} \\rightarrow f_{{\\mathrm{{alias}}}} = {f_alias:.0f}\\,\\mathrm{{Hz}}$ "
            f"($V_{{\\mathrm{{out,pp}}}} = {vout_pp:.3f}\\,\\mathrm{{V}}$)",
            fontsize=10.5,
            fontweight="bold",
        )
        ax_t.grid(True, linestyle="--", alpha=0.35)
        ax_t.legend(loc="upper right", fontsize=8.2, framealpha=0.92, ncol=2)

        ax_f.plot(fx, Ex, color="#1d4ed8", lw=1.4, label="Espectro entrada $x[n]$")
        ax_f.plot(fy, Ey, color="#dc2626", lw=1.6, label="Espectro salida $y[n]$")
        ax_f.axvline(10.0, color="#64748b", ls=":", lw=0.9)
        ax_f.axvline(50.0, color="#16a34a", ls="--", lw=0.9)
        ax_f.annotate(
            f"{f_alias:.0f} Hz\n({py:.1f} dBV)",
            xy=(f_alias, py),
            xytext=(f_alias + 18, max(py - 8, -42)),
            fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#dc2626", alpha=0.92),
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.0),
        )
        ax_f.set_ylabel("dBV pico", fontsize=9.8)
        ax_f.set_xlim(0, 120)
        ax_f.set_ylim(-65, 5)
        ax_f.set_title(f"Espectro FFT ($|H({f_alias:.0f}\\,\\mathrm{{Hz}})| = {hz_db:.2f}\\,\\mathrm{{dB}}$)", fontsize=10.5, fontweight="bold")
        ax_f.grid(True, linestyle="--", alpha=0.35)
        ax_f.legend(loc="upper right", fontsize=8.2, framealpha=0.92)

    axes[2, 0].set_xlabel("Tiempo [ms]", fontsize=10.2)
    axes[2, 1].set_xlabel("Frecuencia [Hz]", fontsize=10.2)
    fig.suptitle("Simulación de aliasing con $H(z)$ identificado ($f_s = 1\\,\\mathrm{kHz}$, $V_{\\mathrm{in}} = 1{,}0\\,\\mathrm{V_{pp}}$)", fontsize=12.2, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_DIR / "ej1_aliasing.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Ejercicio 2: Diseno digital del pasa banda (TP2 no implementado)
# ---------------------------------------------------------------------------
def generar_ej2_graficas():
    fo_hz = 25000.0
    bw_hz = 2000.0
    amax_db = 0.1
    g_nom = 4.0
    fs_hz = 250000.0

    secciones_s = [
        seccion_pa(K=2.0, f0=9387.13, Q=1.0 / math.sqrt(2.0)),
        seccion_pb(K=2.0, f0=66473.93, Q=1.0 / math.sqrt(2.0)),
    ]
    sos = np.array([np.concatenate(bilineal_prewarp(n, d, fs_hz, fo_hz)) for n, d in secciones_s])

    # Tambien version con ganancia corregida (+0.17 dB -> K_pa = K_pb = 2.020)
    secciones_corr = [
        seccion_pa(K=2.020, f0=9387.13, Q=1.0 / math.sqrt(2.0)),
        seccion_pb(K=2.020, f0=66473.93, Q=1.0 / math.sqrt(2.0)),
    ]
    sos_corr = np.array([np.concatenate(bilineal_prewarp(n, d, fs_hz, fo_hz)) for n, d in secciones_corr])

    fp1 = (-bw_hz + math.sqrt(bw_hz ** 2 + 4.0 * fo_hz ** 2)) / 2.0
    fp2 = fp1 + bw_hz

    sos_16, q16 = cuantizar(sos, 16)
    sos_12, q12 = cuantizar(sos, 12)
    sos_8, q8 = cuantizar(sos, 8)

    # Imprimir resumen numerico completo
    print("\n=== EJERCICIO 2 ===")
    print(f"fs = {fs_hz/1e3:g} kHz, f_prewarp = {fo_hz/1e3:g} kHz, fp1 = {fp1:.2f} Hz, fp2 = {fp2:.2f} Hz")
    for idx, sec in enumerate(sos, 1):
        print(f"  Seccion {idx}: b={np.array2string(sec[:3], precision=8)}, a={np.array2string(sec[3:], precision=8)}")

    f_eval = np.linspace(fs_hz / 1e5, fs_hz / 2 * 0.9999, 50000)
    for nombre, s_mat in [("float64", sos), (f"16 bits (Q{16-q16}.{q16})", sos_16), (f"12 bits (Q{12-q12}.{q12})", sos_12), (f"8 bits (Q{8-q8}.{q8})", sos_8), ("float64 (K corr=2.02)", sos_corr)]:
        polos = np.concatenate([np.roots(s[3:]) for s in s_mat])
        ceros = np.concatenate([np.roots(s[:3]) for s in s_mat])
        h = freqz_sos(s_mat, f_eval, fs_hz)
        db = 20.0 * np.log10(np.abs(h) + 1e-15)
        v1 = db[np.argmin(np.abs(f_eval - fp1))]
        v2 = db[np.argmin(np.abs(f_eval - fp2))]
        cruces = f_eval[np.where(np.diff(np.sign(db - (db.max() - 3.0))))[0]]
        print(f"  [{nombre}] max={db.max():.2f} dB @ {f_eval[db.argmax()]/1e3:.2f} kHz | fp1={v1:.2f} dB | fp2={v2:.2f} dB | |p|={np.round(np.abs(polos),5)} | fc(-3dB)={np.round(cruces/1e3,2)} kHz")

    # ---- Fig 1: Bode H(s) vs H(z) y cuantizacion ----
    f = np.logspace(np.log10(1500.0), np.log10(fs_hz / 2.0 * 0.9995), 3000)
    hs = eval_s(secciones_s, f)
    hz = freqz_sos(sos, f, fs_hz)
    h12 = freqz_sos(sos_12, f, fs_hz)
    h8 = freqz_sos(sos_8, f, fs_hz)

    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(10.5, 6.8), gridspec_kw={"height_ratios": [1.35, 1.0]})
    ax1.semilogx(f / 1e3, 20 * np.log10(np.abs(hs) + 1e-15), color="#64748b", linewidth=2.0, label="$H(s)$ analógico (TP2)")
    ax1.semilogx(f / 1e3, 20 * np.log10(np.abs(hz) + 1e-15), color="#1d4ed8", linewidth=2.0, linestyle="--", label="$H(z)$ bilineal ($f_s=250\\,\\mathrm{kHz}$)")
    ax1.semilogx(f / 1e3, 20 * np.log10(np.abs(h12) + 1e-15), color="#0d9488", linewidth=1.4, linestyle="-.", label="$H(z)$ cuantizado 12 bits")
    ax1.semilogx(f / 1e3, 20 * np.log10(np.abs(h8) + 1e-15), color="#dc2626", linewidth=1.4, linestyle=":", label="$H(z)$ cuantizado 8 bits")

    ax1.axvline(fp1 / 1e3, color="#94a3b8", linewidth=0.9, linestyle="--")
    ax1.axvline(fp2 / 1e3, color="#94a3b8", linewidth=0.9, linestyle="--")
    ax1.axvline(fs_hz / 2e3, color="#111827", linewidth=1.1)
    ax1.axhline(20 * math.log10(g_nom) - amax_db, color="#94a3b8", linewidth=0.9, linestyle=":")
    ax1.text(fs_hz / 2e3 * 0.96, 12.6, "$f_s/2 = 125\\,\\mathrm{kHz}$", ha="right", fontsize=8.5)
    ax1.set_ylim(-40, 16)
    ax1.set_ylabel("$|H|$ [dB]", fontsize=10.5)
    ax1.set_title("Ejercicio 2: Bode de $H(s)$ vs. $H(z)$ y efecto de cuantización ($f_s = 250\\,\\mathrm{kHz}$)", fontsize=11.8, fontweight="bold")
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower left", fontsize=8.5, framealpha=0.94)

    ax2.semilogx(f / 1e3, np.degrees(np.unwrap(np.angle(hs))), color="#64748b", linewidth=2.0, label="$H(s)$")
    ax2.semilogx(f / 1e3, np.degrees(np.unwrap(np.angle(hz))), color="#1d4ed8", linewidth=2.0, linestyle="--", label="$H(z)$")
    ax2.semilogx(f / 1e3, np.degrees(np.unwrap(np.angle(h8))), color="#dc2626", linewidth=1.3, linestyle=":", label="$H(z)$ 8 bits")
    ax2.axvline(fs_hz / 2e3, color="#111827", linewidth=1.1)
    ax2.set_ylabel("Fase [°]", fontsize=10.5)
    ax2.set_xlabel("Frecuencia [kHz]", fontsize=10.5)
    ax2.set_xlim(1.5, 130.0)
    ax2.grid(True, which="both", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower left", fontsize=8.5, framealpha=0.94)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "ej2_bode_comparativa.png", dpi=300)
    plt.close(fig)

    # ---- Fig 2: Polos y ceros en plano z ----
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    theta = np.linspace(0, 2 * math.pi, 400)
    ax.plot(np.cos(theta), np.sin(theta), color="#64748b", linewidth=1.2, label="Círculo unitario")
    ax.axhline(0, color="#cbd5e1", linewidth=0.8)
    ax.axvline(0, color="#cbd5e1", linewidth=0.8)

    z = np.concatenate([np.roots(s[:3]) for s in sos])
    p = np.concatenate([np.roots(s[3:]) for s in sos])
    p8 = np.concatenate([np.roots(s[3:]) for s in sos_8])

    ax.plot(z.real, z.imag, "o", mfc="none", mec="#1d4ed8", mew=1.8, ms=10, label="Ceros ($z = \\pm 1$)")
    ax.plot(p.real, p.imag, "x", color="#dc2626", mew=2.0, ms=9, label="Polos $H(z)$ exacto")
    ax.plot(p8.real, p8.imag, "+", color="#0d9488", mew=1.8, ms=9, label="Polos $H(z)$ 8 bits")

    ax.set_aspect("equal")
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.set_xlabel("$\\mathrm{Re}(z)$", fontsize=10.5)
    ax.set_ylabel("$\\mathrm{Im}(z)$", fontsize=10.5)
    ax.set_title("Plano $z$ ($f_s = 250\\,\\mathrm{kHz}$)", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.94)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "ej2_polos_ceros.png", dpi=300)
    plt.close(fig)

    # ---- Fig 3: Impulso y escalon ----
    n = np.arange(140)
    imp = sosfilt_np(sos, (n == 0).astype(float))
    esc = sosfilt_np(sos, np.ones(len(n)))

    fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(10.0, 5.8))
    a1.plot(n, imp, ".-", color="#1d4ed8", ms=4, lw=1.2)
    a1.axhline(0, color="#94a3b8", lw=0.8)
    a1.set_ylabel("$h[n]$", fontsize=10.5)
    a1.set_title("Respuesta al impulso $h[n]$ y al escalón $s[n]$ ($f_s = 250\\,\\mathrm{kHz}$)", fontsize=11.8, fontweight="bold")
    a1.grid(True, linestyle="--", alpha=0.35)

    a2.plot(n, esc, ".-", color="#0d9488", ms=4, lw=1.2)
    a2.axhline(0, color="#94a3b8", lw=0.8)
    a2.set_ylabel("Respuesta al escalón", fontsize=10.5)
    a2.set_xlabel("Muestra $n$ ($T_s = 4\\,\\mu\\mathrm{s}$)", fontsize=10.5)
    a2.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "ej2_impulso_escalon.png", dpi=300)
    plt.close(fig)

    # ---- Fig 4: Senal de prueba ----
    n_pts = 4096
    t = np.arange(n_pts) / fs_hz
    tonos = [fo_hz / 2.0, fo_hz, min(2.0 * fo_hz, 0.45 * fs_hz)]  # 12.5 kHz, 25 kHz, 50 kHz
    x = sum(0.3 * np.sin(2.0 * math.pi * ft * t) for ft in tonos)
    x += 0.02 * np.random.default_rng(1).standard_normal(n_pts)
    y = sosfilt_np(sos, x)

    fx, Ex = espectro(x, fs_hz)
    fy, Ey = espectro(y, fs_hz)

    print("  Tonos de prueba y atenuacion medida vs |H(e^jw)|:")
    hz_tonos = 20.0 * np.log10(np.abs(freqz_sos(sos, np.array(tonos), fs_hz)))
    for ft, hdb in zip(tonos, hz_tonos):
        ix = np.argmin(np.abs(fx - ft))
        iy = np.argmin(np.abs(fy - ft))
        # pico en vecindad +-2 bins por fuga espectral
        px = np.max(Ex[max(0, ix - 2) : ix + 3])
        py = np.max(Ey[max(0, iy - 2) : iy + 3])
        print(f"    f={ft/1e3:5.1f} kHz: Entrada={px:6.2f} dBV, Salida={py:6.2f} dBV, Dif={py-px:+6.2f} dB, |H(z)|={hdb:+6.2f} dB")

    fig, ((t1, f1), (t2, f2)) = plt.subplots(2, 2, figsize=(11.5, 6.4))
    t_lim_ms = 20.0 / min(tonos) * 1e3
    t1.plot(t * 1e3, x, lw=0.9, color="#1d4ed8")
    t1.set_xlim(0, t_lim_ms)
    t1.set_ylabel("Entrada [V]", fontsize=10)
    t1.set_title("Dominio temporal", fontsize=11, fontweight="bold")

    t2.plot(t * 1e3, y, lw=0.9, color="#dc2626")
    t2.set_xlim(0, t_lim_ms)
    t2.set_ylabel("Salida [V]", fontsize=10)
    t2.set_xlabel("Tiempo $t$ [ms]", fontsize=10)

    f1.plot(fx / 1e3, Ex, lw=0.9, color="#1d4ed8")
    f1.set_title("Espectro (FFT)", fontsize=11, fontweight="bold")
    f2.plot(fy / 1e3, Ey, lw=0.9, color="#dc2626")
    f2.set_xlabel("Frecuencia [kHz]", fontsize=10)

    for ax in (f1, f2):
        ax.set_ylabel("dBV pico", fontsize=10)
        ax.set_ylim(-95, 10)
        ax.set_xlim(0, fs_hz / 2e3)
        for ft in tonos:
            ax.axvline(ft / 1e3, color="#64748b", lw=0.8, ls=":")

    for ax in (t1, t2, f1, f2):
        ax.grid(True, linestyle="--", alpha=0.35)

    fig.suptitle("Filtrado de señal de prueba (12,5 kHz + 25 kHz + 50 kHz + ruido)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_DIR / "ej2_senal_prueba.png", dpi=300)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generar_ej1_bode()
    generar_ej1_aliasing()
    generar_ej2_graficas()


if __name__ == "__main__":
    main()
