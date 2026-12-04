#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
graficador.py - TP Filtros Digitales en Bluepill (Teoria de Circuitos II, UTN-FRC)

Recibe por USB los bloques de muestras (entrada y salida del filtro) que envia la
Bluepill y los grafica en el tiempo o en frecuencia.

Uso:
  python graficador.py                       # detecta el puerto de la Bluepill
  python graficador.py --puerto COM5 --ej 1  # Ejercicio 1: filtro pasa bajos de la placa
  python graficador.py --ej 0 --fs 48000     # captura sin filtro a 48 kHz (entrada para el Ej. 2)

Teclas en la ventana:
  espacio  pausa / continua (para medir sobre un bloque quieto)
  t        alterna vista temporal / espectro (FFT)
  s        superpone la entrada sobre la salida (para ver desfasaje)
  a        activa/desactiva Auto-Bode (sincroniza con barrido del generador)
  g        guarda el punto actual (f, |H|, fase) en el barrido Bode
  b        abre/actualiza el grafico de Bode de los puntos guardados
  c        guarda el bloque actual en un archivo CSV (t, entrada, salida)
  1 / 0    Ejercicio 1 / modo captura sin filtro
La barra inferior de matplotlib permite hacer zoom y muestra las coordenadas del cursor.

Requiere: pip install pyserial matplotlib numpy
"""
import argparse
from collections import deque
import math
import queue
import sys
import threading
import time
from datetime import datetime

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.widgets import Button

try:
    import serial
    import serial.tools.list_ports
except ImportError:
    sys.exit("Falta pyserial:  pip install pyserial")

for k in ('keymap.save', 'keymap.fullscreen', 'keymap.quit', 'keymap.grid', 'keymap.xscale',
          'keymap.yscale', 'keymap.pan', 'keymap.back', 'keymap.forward', 'keymap.all_axes'):
    if k in matplotlib.rcParams:
        matplotlib.rcParams[k] = [x for x in matplotlib.rcParams[k]
                                  if x not in ('t', 'c', 's', 'a', 'g', 'b', '1', '0', ' ')]


def buscar_puerto():
    puertos = list(serial.tools.list_ports.comports())
    for p in puertos:
        if p.vid == 0x0483:                      # STMicroelectronics
            return p.device
    if len(puertos) == 1:
        return puertos[0].device
    print("Puertos disponibles:", ", ".join(p.device for p in puertos) or "ninguno")
    sys.exit("No se encontro la Bluepill. Indicar el puerto con --puerto")


def parsear_encabezado(linea):
    info = {}
    for campo in linea.split()[1:]:
        if '=' in campo:
            k, v = campo.split('=', 1)
            info[k] = v
    return info


def analizar_bloque(x, y, fs):
    """Estima DC, Vpp, frecuencia fundamental, ganancia y desfasaje del bloque."""
    n = len(x)
    x_dc = float(np.mean(x))
    y_dc = float(np.mean(y))
    x_vpp = float(np.max(x) - np.min(x))
    y_vpp = float(np.max(y) - np.min(y))
    res = {
        'x_dc': x_dc, 'y_dc': y_dc,
        'x_vpp': x_vpp, 'y_vpp': y_vpp,
        'f0': None, 'ax': 0.0, 'ay': 0.0,
        'gan_vv': None, 'gan_db': None,
        'fase_deg': None, 'dt_ms': None,
    }
    xc = x - x_dc
    if n < 8 or float(np.std(xc)) < 0.01:
        return res

    w = np.hanning(n)
    mag = np.abs(np.fft.rfft(xc * w))
    mag[0] = 0.0
    k = int(np.argmax(mag))
    if k <= 0:
        return res
    delta = 0.0
    if 0 < k < len(mag) - 1:
        denom = float(mag[k - 1] - 2.0 * mag[k] + mag[k + 1])
        if denom != 0.0:
            delta = float(np.clip(0.5 * (mag[k - 1] - mag[k + 1]) / denom, -0.5, 0.5))
    f_est = (k + delta) * fs / n

    t = np.arange(n, dtype=float) / fs
    df = fs / n
    f_lo = max(0.05, f_est - df)
    f_hi = min(0.499 * fs, f_est + df)

    def energia_seno(f):
        wt = 2.0 * math.pi * f * t
        A = np.column_stack((np.cos(wt), np.sin(wt), np.ones(n)))
        c, _, _, _ = np.linalg.lstsq(A, xc, rcond=None)
        return float(c[0] * c[0] + c[1] * c[1])

    gr = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = f_lo, f_hi
    c1 = b - gr * (b - a)
    c2 = a + gr * (b - a)
    e1, e2 = energia_seno(c1), energia_seno(c2)
    for _ in range(14):
        if e1 < e2:
            a, c1, e1 = c1, c2, e2
            c2 = a + gr * (b - a)
            e2 = energia_seno(c2)
        else:
            b, c2, e2 = c2, c1, e1
            c1 = b - gr * (b - a)
            e1 = energia_seno(c1)
    f0 = 0.5 * (a + b)

    wt = 2.0 * math.pi * f0 * t
    A = np.column_stack((np.cos(wt), np.sin(wt), np.ones(n)))
    coef, _, _, _ = np.linalg.lstsq(A, np.column_stack((x, y)), rcond=None)
    ax_p = float(math.hypot(coef[0, 0], coef[1, 0]))
    ay_p = float(math.hypot(coef[0, 1], coef[1, 1]))
    res['f0'] = f0
    res['ax'] = ax_p
    res['ay'] = ay_p
    if ax_p > 1e-4:
        gan_vv = ay_p / ax_p
        gan_db = 20.0 * math.log10(max(gan_vv, 1e-9))
        phi_x = math.atan2(coef[1, 0], coef[0, 0])
        phi_y = math.atan2(coef[1, 1], coef[0, 1])
        fase_deg = math.degrees(phi_x - phi_y)
        fase_deg = (fase_deg + 180.0) % 360.0 - 180.0
        if fase_deg > 15.0:
            fase_deg -= 360.0
        dt_ms = (-fase_deg / 360.0) / f0 * 1e3
        res['gan_vv'] = gan_vv
        res['gan_db'] = gan_db
        res['fase_deg'] = fase_deg
        res['dt_ms'] = dt_ms
    return res


def construir_bode_espectral(f, S_xx, S_xy):
    """Calcula |H| y fase desde el estimador cruzado H1 = S_xy / S_xx agrupado en escala log."""
    active = np.where((f >= 0.8) & (S_xx > 0))[0]
    if len(active) == 0:
        return []
    f_min = float(f[active[0]])
    f_max = float(f[active[-1]])
    if len(active) <= 60 or f_max <= f_min * 1.05:
        H = S_xy[active] / S_xx[active]
        fv = f[active]
        sxx_v = S_xx[active]
        ang = np.angle(H)
        items = list(zip(fv, np.abs(H), ang, sxx_v))
    else:
        edges = np.geomspace(f_min * 0.99, f_max * 1.01, 61)
        items = []
        for i in range(len(edges) - 1):
            m = (f >= edges[i]) & (f < edges[i + 1]) & (S_xx > 0)
            if not np.any(m):
                continue
            sxx = float(S_xx[m].sum())
            sxy = complex(S_xy[m].sum())
            fw = float((f[m] * S_xx[m]).sum() / sxx)
            H = sxy / sxx
            items.append((fw, abs(H), math.atan2(H.imag, H.real), sxx))
    if not items:
        return []
    fas = np.unwrap([it[2] for it in items]) * 180.0 / math.pi
    if fas[0] > 20.0:
        fas -= 360.0
    puntos = []
    for (fw, mag, _, sxx), ph in zip(items, fas):
        gan_db = 20.0 * math.log10(max(mag, 1e-9))
        dt_ms = (-float(ph) / 360.0) / fw * 1e3
        puntos.append({
            'f0': fw,
            'vin_pp': 0.0,
            'vout_pp': 0.0,
            'gan_vv': mag,
            'gan_db': gan_db,
            'fase_deg': float(ph),
            'dt_ms': dt_ms,
            'r2': 1.0,
            'peso': sxx,
        })
    return puntos


class Lector(threading.Thread):
    """Lee el puerto serie y arma bloques {'info':..., 'x': array, 'y': array} (en V)."""

    def __init__(self, ser, cola):
        super().__init__(daemon=True)
        self.ser, self.cola = ser, cola
        self.mensajes = queue.Queue()

    def run(self):
        info, xs, ys, buf = None, [], [], b''
        while True:
            try:
                n_wait = self.ser.in_waiting
                chunk = self.ser.read(n_wait if n_wait > 0 else 1)
            except (serial.SerialException, OSError, TypeError):
                if getattr(self.ser, 'is_open', False):
                    self.mensajes.put("Se perdio la conexion con la placa")
                return
            if not chunk:
                continue
            buf += chunk
            while b'\n' in buf:
                raw, buf = buf.split(b'\n', 1)
                linea = raw.decode('ascii', errors='ignore').strip()
                if not linea:
                    continue
                if linea.startswith('#BLOQUE'):
                    info, xs, ys = parsear_encabezado(linea), [], []
                elif linea.startswith('#FIN'):
                    n_esp = int(info['N']) if info is not None and info.get('N', '').isdigit() else 0
                    if info is not None and xs and len(xs) == len(ys) and (n_esp == 0 or len(xs) == n_esp):
                        self.cola.put({'info': info, 'x': np.array(xs) / 1000.0, 'y': np.array(ys) / 1000.0})
                    info = None
                elif linea.startswith('#'):
                    self.mensajes.put(linea)
                elif info is not None and linea.startswith('entrada:'):
                    try:
                        a, b = linea.split()
                        if a.startswith('entrada:') and b.startswith('salida:'):
                            vx = float(a.split(':', 1)[1])
                            vy = float(b.split(':', 1)[1])
                            xs.append(vx)
                            ys.append(vy)
                    except (ValueError, IndexError):
                        pass


def main():
    ap = argparse.ArgumentParser(description="Graficador del TP de filtros digitales")
    ap.add_argument('--puerto')
    ap.add_argument('--ej', type=int, choices=(0, 1), help="1 = Ejercicio 1, 0 = captura sin filtro")
    ap.add_argument('--fs', type=int, help="fs del modo captura [Hz], 100 a 500000")
    a = ap.parse_args()

    puerto = a.puerto or buscar_puerto()
    ser = serial.Serial(puerto, 115200, timeout=0.5)
    time.sleep(0.3)

    def enviar(cmd):
        ser.write((cmd + '\n').encode())
        time.sleep(0.05)

    if a.fs:
        enviar(f'f{a.fs}')
    if a.ej is not None:
        enviar(f'e{a.ej}')
    enviar('?')

    cola = queue.Queue()
    lector = Lector(ser, cola)
    lector.start()

    estado = {
        'pausa': False,
        'fft': False,
        'persistencia': False,
        'superponer': False,
        'auto_bode': False,
        'bloque': None,
        'med': None,
        'clave_dom': None,
        'bg': None,
        'necesita_fondo': True,
        'fig_bode': None,
    }
    MAX_PERSISTENCIA = 25
    historial = deque(maxlen=MAX_PERSISTENCIA)
    puntos_bode = []
    puntos_manuales = []
    espectro_bode = {'clave': None, 'f': None, 'w': None, 'S_xx': None, 'S_xy': None, 'bloques': 0}
    cache_dom = {}

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True)
    fig.canvas.manager.set_window_title(f"TP Filtros Digitales - {puerto}")
    soporta_blit = hasattr(fig.canvas, 'copy_from_bbox') and hasattr(fig.canvas, 'restore_region')

    hist1 = [ax1.plot([], [], color='tab:blue', lw=0.8, visible=False, animated=soporta_blit)[0]
             for _ in range(MAX_PERSISTENCIA)]
    hist2 = [ax2.plot([], [], color='tab:red', lw=0.8, visible=False, animated=soporta_blit)[0]
             for _ in range(MAX_PERSISTENCIA)]
    l_ref, = ax2.plot([], [], color='tab:blue', lw=1.0, ls='--', alpha=0.45,
                      visible=False, animated=soporta_blit, label='Entrada (ref)')
    l1, = ax1.plot([], [], color='tab:blue', lw=1.2, animated=soporta_blit)
    l2, = ax2.plot([], [], color='tab:red', lw=1.2, animated=soporta_blit)
    tit_txt = fig.suptitle("Esperando datos de la Bluepill...", y=0.985, fontsize=10, animated=soporta_blit)
    med_txt = fig.text(0.5, 0.945, "", ha='center', va='top', fontsize=9,
                       color='#1f2937', animated=soporta_blit)
    ax1.grid(True, which='both', alpha=0.4)
    ax2.grid(True, which='both', alpha=0.4)
    pie = fig.text(
        0.01, 0.052,
        "espacio: pausa | t: tiempo/FFT | s: superponer | a: auto-Bode | g: +punto | b: ver Bode | c: CSV bloque | 1/0: Ej.1/captura",
        fontsize=8, color='gray'
    )

    plt.tight_layout(rect=(0, 0.088, 1, 0.925))
    ax_pers = fig.add_axes([0.01, 0.008, 0.14, 0.035])
    ax_limp = fig.add_axes([0.155, 0.008, 0.075, 0.035])
    ax_sup = fig.add_axes([0.235, 0.008, 0.14, 0.035])
    ax_auto = fig.add_axes([0.395, 0.008, 0.14, 0.035])
    ax_add = fig.add_axes([0.54, 0.008, 0.095, 0.035])
    ax_bode = fig.add_axes([0.64, 0.008, 0.125, 0.035])
    ax_rst = fig.add_axes([0.77, 0.008, 0.105, 0.035])
    ax_csv = fig.add_axes([0.88, 0.008, 0.11, 0.035])
    btn_pers = Button(ax_pers, "Persistencia: OFF", color='#f0f0f0', hovercolor='#e0e0e0')
    btn_limp = Button(ax_limp, "Limpiar", color='#f0f0f0', hovercolor='#e0e0e0')
    btn_sup = Button(ax_sup, "Superponer: OFF", color='#f0f0f0', hovercolor='#e0e0e0')
    btn_auto = Button(ax_auto, "Auto-Bode: OFF", color='#f0f0f0', hovercolor='#e0e0e0')
    btn_add = Button(ax_add, "+ Punto", color='#f0f0f0', hovercolor='#e0e0e0')
    btn_bode = Button(ax_bode, "Ver Bode (0)", color='#f0f0f0', hovercolor='#e0e0e0')
    btn_rst = Button(ax_rst, "Reset Bode", color='#f0f0f0', hovercolor='#e0e0e0')
    btn_csv = Button(ax_csv, "CSV Bode", color='#f0f0f0', hovercolor='#e0e0e0')

    def obtener_eje(n, fs, fft):
        clave = (n, fs, fft)
        if clave not in cache_dom:
            if not fft:
                cache_dom[clave] = (np.arange(n) / fs * 1e3, None)
            else:
                w = np.hanning(n)
                f = np.fft.rfftfreq(n, 1 / fs)
                cache_dom[clave] = (f, (w, 2.0 / w.sum()))
        return cache_dom[clave]

    def calcular_traza(b, fft):
        fs = float(b['info'].get('fs', 1))
        x, y = b['x'], b['y']
        n = len(x)
        absc, win = obtener_eje(n, fs, fft)
        if not fft:
            return absc, x, y
        w, esc = win
        def esp(v):
            V = np.abs(np.fft.rfft((v - v.mean()) * w)) * esc
            return 20.0 * np.log10(V + 1e-9)
        return absc, esp(x), esp(y)

    def limpiar_persistencia():
        historial.clear()
        for ln in hist1:
            ln.set_visible(False)
            ln.set_data([], [])
        for ln in hist2:
            ln.set_visible(False)
            ln.set_data([], [])

    def actualizar_persistencia():
        m = len(historial)
        for i, ln in enumerate(hist1):
            if i < m:
                absc, vx, _ = historial[i]
                alpha = 0.08 + 0.37 * (i + 1) / m
                ln.set_data(absc, vx)
                ln.set_alpha(alpha)
                ln.set_visible(True)
            else:
                ln.set_visible(False)
        for i, ln in enumerate(hist2):
            if i < m:
                absc, _, vy = historial[i]
                alpha = 0.08 + 0.37 * (i + 1) / m
                ln.set_data(absc, vy)
                ln.set_alpha(alpha)
                ln.set_visible(True)
            else:
                ln.set_visible(False)

    def formatear_medicion(m):
        if m is None:
            return ""
        base = (f"DC in/out: {m['x_dc']:.3f} / {m['y_dc']:.3f} V   |   "
                f"Vpp in/out: {m['x_vpp']:.3f} / {m['y_vpp']:.3f} V")
        if m['f0'] is None or m['gan_vv'] is None:
            return base + "   |   (sin senal AC)"
        return (f"f = {m['f0']:.2f} Hz   |   "
                f"Vin = {2*m['ax']:.3f} Vpp (DC {m['x_dc']:.2f} V)   "
                f"Vout = {2*m['ay']:.3f} Vpp (DC {m['y_dc']:.2f} V)   |   "
                f"|H| = {m['gan_vv']:.4f} ({m['gan_db']:+.2f} dB)   |   "
                f"fase = {m['fase_deg']:+.1f} deg (dt = {m['dt_ms']:.2f} ms)")

    def blitear():
        if not soporta_blit or estado['bg'] is None or not hasattr(fig.canvas, 'restore_region'):
            fig.canvas.draw_idle()
            return
        fig.canvas.restore_region(estado['bg'])
        if estado['persistencia']:
            for ln in hist1:
                if ln.get_visible():
                    ax1.draw_artist(ln)
            for ln in hist2:
                if ln.get_visible():
                    ax2.draw_artist(ln)
        if l_ref.get_visible():
            ax2.draw_artist(l_ref)
        ax1.draw_artist(l1)
        ax2.draw_artist(l2)
        fig.draw_artist(tit_txt)
        fig.draw_artist(med_txt)
        fig.canvas.blit(fig.bbox)

    def al_dibujar(_ev):
        if soporta_blit and hasattr(fig.canvas, 'copy_from_bbox'):
            estado['bg'] = fig.canvas.copy_from_bbox(fig.bbox)
            blitear()

    fig.canvas.mpl_connect('draw_event', al_dibujar)

    def dibujar(forzar_fondo=False):
        b = estado['bloque']
        if b is None:
            return
        info = b['info']
        fs = float(info.get('fs', 1))
        n = len(b['x'])
        fft = estado['fft']
        clave_dom = (info.get('ej'), fs, n, fft)
        cambio_dom = clave_dom != estado['clave_dom']
        if cambio_dom:
            estado['clave_dom'] = clave_dom
            limpiar_persistencia()

        absc, vx, vy = calcular_traza(b, fft)
        l1.set_data(absc, vx)
        l2.set_data(absc, vy)
        if estado['superponer']:
            l_ref.set_data(absc, vx)
            l_ref.set_visible(True)
        else:
            l_ref.set_visible(False)
            l_ref.set_data([], [])
        actualizar_persistencia()

        tit = "Ejercicio 1" if info.get('ej') == '1' else "Captura sin filtro"
        tit += f"   |   fs = {fs/1e3:g} kHz   N = {n}   carga CPU = {info.get('carga')}"
        if estado['pausa']:
            tit += "   [PAUSA]"
        tit_txt.set_text(tit)
        if estado['med'] is None:
            estado['med'] = analizar_bloque(b['x'], b['y'], fs)
        med_txt.set_text(formatear_medicion(estado['med']))

        redibujar_fondo = forzar_fondo or cambio_dom or estado['necesita_fondo']
        if cambio_dom or estado['necesita_fondo']:
            if not fft:
                ax1.set_ylabel("Entrada [V]")
                ax2.set_ylabel("Salida [V]" + (" (= entrada)" if info.get('ej') == '0' else ""))
                ax2.set_xlabel("Tiempo [ms]")
                for ax in (ax1, ax2):
                    ax.set_xscale('linear')
            else:
                ax1.set_ylabel("Entrada [dBV pico]")
                ax2.set_ylabel("Salida [dBV pico]")
                ax2.set_xlabel("Frecuencia [Hz]")
            for ax in (ax1, ax2):
                ax.autoscale(enable=True, axis='both')
                ax.relim(visible_only=True)
                ax.autoscale_view()
            if fft:
                for ax in (ax1, ax2):
                    ax.set_ylim(-100, 10)
            estado['necesita_fondo'] = False
            redibujar_fondo = True
        elif not fft:
            vals_ax2 = (vx, vy) if estado['superponer'] else (vy,)
            for ax, tupla in ((ax1, (vx,)), (ax2, vals_ax2)):
                y0, y1 = ax.get_ylim()
                dmin = min(float(v.min()) for v in tupla)
                dmax = max(float(v.max()) for v in tupla)
                if ax.get_autoscaley_on() and (dmin < y0 or dmax > y1):
                    ax.relim(visible_only=True)
                    ax.autoscale_view(scalex=False, scaley=True)
                    redibujar_fondo = True

        if redibujar_fondo or not soporta_blit or estado['bg'] is None:
            fig.canvas.draw_idle()
        else:
            blitear()

    def actualizar():
        while not lector.mensajes.empty():
            print(lector.mensajes.get())
        nuevos = []
        while not cola.empty():
            nuevos.append(cola.get())
        if not nuevos or estado['pausa']:
            return
        if estado['persistencia']:
            if estado['bloque'] is not None:
                info_prev = estado['bloque']['info']
                clave_prev = (info_prev.get('ej'), float(info_prev.get('fs', 1)), len(estado['bloque']['x']), estado['fft'])
                if clave_prev == estado['clave_dom']:
                    historial.append(calcular_traza(estado['bloque'], estado['fft']))
            for blk in nuevos[:-1]:
                info_b = blk['info']
                clave_b = (info_b.get('ej'), float(info_b.get('fs', 1)), len(blk['x']), estado['fft'])
                if clave_b == estado['clave_dom']:
                    historial.append(calcular_traza(blk, estado['fft']))
        ultimo = nuevos[-1]
        estado['bloque'] = ultimo
        fs_ult = float(ultimo['info'].get('fs', 1))
        estado['med'] = analizar_bloque(ultimo['x'], ultimo['y'], fs_ult)
        if estado['auto_bode']:
            for blk in nuevos:
                acumular_bode_espectral(blk)
            pts_auto = []
            if espectro_bode['S_xx'] is not None:
                pts_auto = construir_bode_espectral(espectro_bode['f'], espectro_bode['S_xx'], espectro_bode['S_xy'])
            puntos_bode[:] = list(puntos_manuales)
            for p in pts_auto:
                registrar_punto_bode(p)
            btn_bode.label.set_text(f"Ver Bode ({len(puntos_bode)})")
            actualizar_bode_ventana(abrir=False)
            if puntos_bode:
                print(f"[Auto-Bode] bloque #{espectro_bode['bloques']} -> "
                      f"{len(puntos_bode)} puntos ({puntos_bode[0]['f0']:.2f}..{puntos_bode[-1]['f0']:.2f} Hz)")
        dibujar()

    def acumular_bode_espectral(blk):
        info_b = blk['info']
        x_b, y_b = blk['x'], blk['y']
        n_b = len(x_b)
        fs_b = float(info_b.get('fs', 1))
        if n_b < 32 or float(np.std(x_b)) < 0.02:
            return
        clave = (info_b.get('ej'), fs_b, n_b)
        if espectro_bode['clave'] != clave:
            espectro_bode['clave'] = clave
            espectro_bode['w'] = np.hanning(n_b)
            espectro_bode['f'] = np.fft.rfftfreq(n_b, 1.0 / fs_b)
            espectro_bode['S_xx'] = np.zeros_like(espectro_bode['f'])
            espectro_bode['S_xy'] = np.zeros_like(espectro_bode['f'], dtype=complex)
            espectro_bode['bloques'] = 0
        w_b = espectro_bode['w']
        xc_b = x_b - float(np.mean(x_b))
        yc_b = y_b - float(np.mean(y_b))
        X_b = np.fft.rfft(xc_b * w_b)
        Y_b = np.fft.rfft(yc_b * w_b)
        px = np.abs(X_b) ** 2
        px_max = float(px[1:].max()) if len(px) > 1 else 0.0
        if px_max <= 0.0:
            return
        piso = float(np.median(px[1:]))
        thr = max(25.0 * piso, 0.003 * px_max)
        mask = (np.arange(len(px)) >= 1) & (px > thr)
        espectro_bode['S_xx'][mask] += px[mask]
        espectro_bode['S_xy'][mask] += Y_b[mask] * np.conj(X_b[mask])
        espectro_bode['bloques'] += 1

    def registrar_punto_bode(punto):
        tol_log = 0.012
        for i, prev in enumerate(puntos_bode):
            if abs(math.log10(max(punto['f0'], 1e-6) / max(prev['f0'], 1e-6))) < tol_log:
                if punto.get('r2', 1.0) >= prev.get('r2', 0.0):
                    puntos_bode[i] = punto
                else:
                    puntos_bode[i] = {
                        k: 0.5 * (prev[k] + punto[k]) for k in punto
                    }
                puntos_bode.sort(key=lambda p: p['f0'])
                return
        puntos_bode.append(punto)
        puntos_bode.sort(key=lambda p: p['f0'])

    def actualizar_bode_ventana(abrir=False):
        fb = estado['fig_bode']
        if fb is None or not plt.fignum_exists(fb.number):
            if not abrir:
                return
            fb, (ab1, ab2) = plt.subplots(2, 1, figsize=(8.5, 6), sharex=True)
            fb.canvas.manager.set_window_title("Bode medido - Punto 3")
            estado['fig_bode'] = fb
            estado['axes_bode'] = (ab1, ab2)
            fb.canvas.mpl_connect('close_event', lambda _ev: estado.update({'fig_bode': None}))
        ab1, ab2 = estado['axes_bode']
        ab1.clear(); ab2.clear()
        if puntos_bode:
            fs_arr = np.array([p['f0'] for p in puntos_bode])
            dbs = np.array([p['gan_db'] for p in puntos_bode])
            fas = np.array([p['fase_deg'] for p in puntos_bode])
            ab1.semilogx(fs_arr, dbs, 'o-', color='tab:blue', ms=4)
            ab2.semilogx(fs_arr, fas, 'o-', color='tab:red', ms=4)
            ab1.axhline(-3.0, color='gray', ls='--', lw=0.9, label='-3 dB')
            ab1.axvline(50.0, color='tab:orange', ls=':', lw=0.9, label='50 Hz')
            ab2.axvline(50.0, color='tab:orange', ls=':', lw=0.9)
            ab1.legend(loc='lower left', fontsize=8)
            info_fc = ""
            bajo_3 = np.where(dbs <= -3.0)[0]
            if len(bajo_3) > 0 and bajo_3[0] > 0:
                i1 = bajo_3[0]
                i0 = i1 - 1
                f_c = 10 ** np.interp(-3.0, [dbs[i1], dbs[i0]], [np.log10(fs_arr[i1]), np.log10(fs_arr[i0])])
                info_fc = f"   |   fc(-3 dB) ~ {f_c:.2f} Hz"
            fb.suptitle(f"Respuesta en frecuencia medida ({len(puntos_bode)} puntos){info_fc}", fontsize=10)
        else:
            fb.suptitle("Sin puntos aun: activa 'Auto-Bode' o usa '+ Punto' / tecla 'g'", fontsize=10)
        ab1.set_ylabel("|H| [dB]")
        ab2.set_ylabel("Fase [deg]")
        ab2.set_xlabel("Frecuencia [Hz]")
        ab1.grid(True, which='both', alpha=0.4)
        ab2.grid(True, which='both', alpha=0.4)
        fb.tight_layout(rect=(0, 0, 1, 0.95))
        fb.canvas.draw_idle()
        if abrir:
            fb.show()

    def agregar_punto_bode(_ev=None):
        if estado['bloque'] is None:
            return
        m = estado['med']
        if m is None or m['f0'] is None or m['gan_vv'] is None:
            print("No se detecta senal senoidal AC en este bloque para registrar en Bode.")
            return
        punto = {
            'f0': m['f0'],
            'vin_pp': 2.0 * m['ax'],
            'vout_pp': 2.0 * m['ay'],
            'gan_vv': m['gan_vv'],
            'gan_db': m['gan_db'],
            'fase_deg': m['fase_deg'],
            'dt_ms': m['dt_ms'],
            'r2': 1.0,
        }
        puntos_manuales.append(punto)
        registrar_punto_bode(punto)
        btn_bode.label.set_text(f"Ver Bode ({len(puntos_bode)})")
        print(f"[Bode #{len(puntos_bode)}] f={punto['f0']:.2f} Hz | "
              f"Vin={punto['vin_pp']:.3f} Vpp | Vout={punto['vout_pp']:.3f} Vpp | "
              f"|H|={punto['gan_vv']:.4f} ({punto['gan_db']:+.2f} dB) | "
              f"fase={punto['fase_deg']:+.1f} deg | dt={punto['dt_ms']:.2f} ms")
        fig.canvas.draw_idle()
        actualizar_bode_ventana(abrir=False)

    def reset_bode(_ev=None):
        puntos_bode.clear()
        puntos_manuales.clear()
        espectro_bode['clave'] = None
        espectro_bode['S_xx'] = None
        espectro_bode['S_xy'] = None
        espectro_bode['bloques'] = 0
        btn_bode.label.set_text("Ver Bode (0)")
        fig.canvas.draw_idle()
        actualizar_bode_ventana(abrir=False)
        print("Barrido Bode reiniciado.")

    def toggle_auto_bode(_ev=None):
        estado['auto_bode'] = not estado['auto_bode']
        if estado['auto_bode']:
            btn_auto.label.set_text("Auto-Bode: ON")
            btn_auto.color = '#fff3cd'
            btn_auto.hovercolor = '#ffe69c'
            print("Auto-Bode activado: acumulando respuesta en frecuencia del barrido.")
            if estado['bloque'] is not None:
                acumular_bode_espectral(estado['bloque'])
                if espectro_bode['S_xx'] is not None:
                    pts_auto = construir_bode_espectral(espectro_bode['f'], espectro_bode['S_xx'], espectro_bode['S_xy'])
                    puntos_bode[:] = list(puntos_manuales)
                    for p in pts_auto:
                        registrar_punto_bode(p)
                    btn_bode.label.set_text(f"Ver Bode ({len(puntos_bode)})")
            actualizar_bode_ventana(abrir=True)
        else:
            btn_auto.label.set_text("Auto-Bode: OFF")
            btn_auto.color = '#f0f0f0'
            btn_auto.hovercolor = '#e0e0e0'
            print("Auto-Bode desactivado.")
        ax_auto.set_facecolor(btn_auto.color)
        fig.canvas.draw_idle()

    def exportar_bode(_ev=None):
        if not puntos_bode:
            print("No hay puntos de Bode guardados todavia (usa '+ Punto Bode' o tecla 'g').")
            return
        nombre = datetime.now().strftime("bode_%Y%m%d_%H%M%S.csv")
        arr = np.array([[p['f0'], p['vin_pp'], p['vout_pp'], p['gan_vv'],
                         p['gan_db'], p['fase_deg'], p['dt_ms']] for p in puntos_bode])
        np.savetxt(nombre, arr, delimiter=',',
                   header="f [Hz],Vin_pp [V],Vout_pp [V],|H| [V/V],|H| [dB],fase [deg],dt [ms]",
                   fmt='%.7g')
        print(f"Guardado barrido Bode en {nombre} ({len(puntos_bode)} puntos)")

    def toggle_persistencia(_ev=None):
        estado['persistencia'] = not estado['persistencia']
        if estado['persistencia']:
            btn_pers.label.set_text("Persistencia: ON")
            btn_pers.color = '#cce5ff'
            btn_pers.hovercolor = '#b3d7ff'
        else:
            btn_pers.label.set_text("Persistencia: OFF")
            btn_pers.color = '#f0f0f0'
            btn_pers.hovercolor = '#e0e0e0'
            limpiar_persistencia()
        ax_pers.set_facecolor(btn_pers.color)
        fig.canvas.draw_idle()

    def toggle_superponer(_ev=None):
        estado['superponer'] = not estado['superponer']
        if estado['superponer']:
            btn_sup.label.set_text("Superponer: ON")
            btn_sup.color = '#d4edda'
            btn_sup.hovercolor = '#c3e6cb'
        else:
            btn_sup.label.set_text("Superponer: OFF")
            btn_sup.color = '#f0f0f0'
            btn_sup.hovercolor = '#e0e0e0'
        ax_sup.set_facecolor(btn_sup.color)
        estado['necesita_fondo'] = True
        if estado['bloque'] is not None:
            dibujar(forzar_fondo=True)
        else:
            fig.canvas.draw_idle()

    def on_limpiar(_ev=None):
        limpiar_persistencia()
        if estado['bloque'] is not None:
            blitear()
        else:
            fig.canvas.draw_idle()

    btn_pers.on_clicked(toggle_persistencia)
    btn_limp.on_clicked(on_limpiar)
    btn_sup.on_clicked(toggle_superponer)
    btn_auto.on_clicked(toggle_auto_bode)
    btn_add.on_clicked(agregar_punto_bode)
    btn_bode.on_clicked(lambda _ev: actualizar_bode_ventana(abrir=True))
    btn_rst.on_clicked(reset_bode)
    btn_csv.on_clicked(exportar_bode)

    def tecla(ev):
        k = (ev.key or '').lower()
        if k == ' ':
            estado['pausa'] = not estado['pausa']
            dibujar()
        elif k == 't':
            estado['fft'] = not estado['fft']
            estado['necesita_fondo'] = True
            for ax in (ax1, ax2):
                ax.autoscale(enable=True, axis='both')
            dibujar(forzar_fondo=True)
        elif k == 's':
            toggle_superponer()
        elif k == 'a':
            toggle_auto_bode()
        elif k == 'g':
            agregar_punto_bode()
        elif k == 'b':
            actualizar_bode_ventana(abrir=True)
        elif k == 'c' and estado['bloque'] is not None:
            b = estado['bloque']
            fs = float(b['info'].get('fs', 1))
            nombre = datetime.now().strftime("captura_%Y%m%d_%H%M%S.csv")
            t = np.arange(len(b['x'])) / fs
            cab = " ".join(f"{k_}={v}" for k_, v in b['info'].items())
            np.savetxt(nombre, np.column_stack([t, b['x'], b['y']]), delimiter=',',
                       header=f"{cab}\nt [s],entrada [V],salida [V]", fmt='%.7g')
            print(f"Guardado {nombre}")
        elif k in ('1', '0'):
            enviar(f'e{k}')

    fig.canvas.mpl_connect('key_press_event', tecla)
    timer = fig.canvas.new_timer(interval=16)
    timer.add_callback(actualizar)
    fig.canvas.mpl_connect('close_event', lambda _ev: timer.stop())
    timer.start()
    plt.show()
    timer.stop()
    ser.close()
    return timer, btn_pers, btn_limp, btn_sup, btn_auto, btn_add, btn_bode, btn_rst, btn_csv


if __name__ == '__main__':
    main()
