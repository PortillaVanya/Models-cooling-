#!/usr/bin/env python3
"""Models Cooling & Decay App - CON CÁLCULO AUTOMÁTICO Y ECUACIONES (EDICIÓN PREMIUM)

Una aplicación Python altamente optimizada y con diseño premium oscuro que modela:
- Ley de enfriamiento de Newton (analítico + numérico Euler + ajuste de parámetros por curve_fit)
- Decaimiento radioactivo (analítico + Monte Carlo estocástico)
- Incluye GUI refinada con Tkinter, gráficos en tiempo real con Matplotlib oscuros y ajuste de datos.

Dependencias:
    pip install numpy matplotlib scipy
"""

import sys
import argparse
from typing import Tuple, Optional
import math
import threading
from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from scipy.optimize import curve_fit
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

# Configuración de estilo matplotlib oscuro
plt.style.use('dark_background')

@dataclass
class ModelParams:
    """Clase para almacenar parámetros del modelo"""
    T0: float
    Tenv: float
    k: float
    tmax: float
    noise: float

class PhysicsModels:
    """Clase para cálculos físicos avanzados"""
    
    @staticmethod
    def newton_analytic(T0: float, T_env: float, k: float, t: np.ndarray) -> np.ndarray:
        """Solución analítica de la ley de enfriamiento de Newton"""
        return T_env + (T0 - T_env) * np.exp(-k * t)

    @staticmethod
    def newton_euler(T0: float, T_env: float, k: float, t_grid: np.ndarray) -> np.ndarray:
        """Solución numérica usando método de Euler"""
        T = np.empty_like(t_grid)
        T[0] = T0
        for i in range(1, len(t_grid)):
            dt = t_grid[i] - t_grid[i-1]
            T[i] = T[i-1] - k * (T[i-1] - T_env) * dt
        return T

    @staticmethod
    def radioactive_analytic(N0: int, half_life: float, t: np.ndarray) -> np.ndarray:
        """Solución analítica del decaimiento radioactivo"""
        lam = math.log(2) / half_life
        return N0 * np.exp(-lam * t)

    @staticmethod
    def radioactive_stochastic(N0: int, half_life: float, t_grid: np.ndarray, 
                             rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """Simulación estocástica Monte Carlo del decaimiento"""
        if rng is None:
            rng = np.random.default_rng()
        
        lam = math.log(2) / half_life
        N = int(N0)
        counts = np.empty_like(t_grid, dtype=int)
        counts[0] = N
        
        for i in range(1, len(t_grid)):
            dt = t_grid[i] - t_grid[i-1]
            p_decay = 1.0 - math.exp(-lam * dt)
            decays = rng.binomial(N, p_decay)
            N -= decays
            counts[i] = N
            
        return counts

# --- Utilities ---
def generate_synthetic_cooling_data(T0, T_env, k_true, t_grid, noise_std=0.5, seed=42):
    """Genera datos sintéticos con ruido para ajuste"""
    rng = np.random.default_rng(seed)
    clean = PhysicsModels.newton_analytic(T0, T_env, k_true, t_grid)
    noise = rng.normal(0, noise_std, size=clean.shape)
    noisy = clean + noise
    return noisy

def save_plot_figure(fig, parent):
    """Guarda la figura actual"""
    fname = filedialog.asksaveasfilename(
        parent=parent, 
        defaultextension='.png',
        filetypes=[('Imagen PNG','*.png'), ('PDF','*.pdf'), ('Todos los archivos','*.*')]
    )
    if fname:
        try:
            fig.savefig(fname, dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
            messagebox.showinfo("Guardado", f"Gráfica guardada exitosamente en:\n{fname}", parent=parent)
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo guardar la gráfica:\n{str(e)}", parent=parent)

def fit_newton_to_data(t: np.ndarray, T: np.ndarray, T_env: float, 
                      initial_k: float = 0.01) -> Tuple[float, np.ndarray]:
    """Ajusta la constante k de la ley de enfriamiento de Newton a datos experimentales."""
    def model_for_fit(t, k):
        T0 = T[0]
        return T_env + (T0 - T_env) * np.exp(-k * t)
    
    try:
        popt, pcov = curve_fit(model_for_fit, t, T, p0=[initial_k], bounds=(0, np.inf))
        k_estimated = popt[0]
        return k_estimated, pcov
    except Exception as e:
        raise RuntimeError(f"Error durante el ajuste: {str(e)}")

def calculate_auto_k(T0: float, T_env: float) -> float:
    """Calcula automáticamente la constante k basada en las temperaturas"""
    delta_T = abs(T0 - T_env)
    if delta_T < 0.1:
        delta_T = 0.1
    
    base_k = 0.1
    if delta_T < 10:
        scale_factor = 2.0
    elif delta_T > 50:
        scale_factor = 0.3
    else:
        scale_factor = 1.0
    
    auto_k = base_k * scale_factor * (10.0 / delta_T)
    return max(0.005, min(0.5, auto_k))

def calculate_auto_tmax(T0: float, T_env: float, k: float) -> float:
    """Calcula automáticamente el tiempo máximo de simulación"""
    if k <= 0:
        k = 0.1
    t_95 = -math.log(0.05) / k
    if t_95 < 10:
        return math.ceil(t_95)
    elif t_95 < 100:
        return math.ceil(t_95 / 5) * 5
    else:
        return math.ceil(t_95 / 10) * 10

# --- GUI Application ---
class ModelingApp(tk.Tk):
    # Paleta de colores Premium Oscura
    COLORS = {
        'bg': '#1a1a2e',
        'sidebar': '#16213e',
        'sidebar_header': '#0f3460',
        'accent': '#e94560',
        'accent_hover': '#ff6b81',
        'btn_normal': '#16213e',
        'btn_hover': '#1a3a5c',
        'btn_active': '#e94560',
        'text_primary': '#eaeaea',
        'text_secondary': '#a0a0b0',
        'content_bg': '#0f0f23',
        'input_bg': '#2a2a4a',
        'input_fg': '#eaeaea',
        'success': '#2ecc71',
        'warning': '#f39c12',
        'error': '#e74c3c'
    }

    def __init__(self, params: Optional[ModelParams] = None):
        super().__init__()
        self.title("🔬 Simulación Avanzada: Modelos de Enfriamiento y Decaimiento")
        self.geometry('1350x820')
        self.minsize(1100, 700)
        
        # Centrar ventana
        self.update_idletasks()
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        x = (sw - 1350) // 2
        y = (sh - 820) // 2
        self.geometry(f'1350x820+{x}+{y}')
        
        self.params = params
        self.cooling_fit_data = None
        self.auto_calculate = True
        self._debounce_timer = None
        
        self._setup_styles()
        self._create_widgets()
        self._create_status_bar()
        self._set_default_values()
        
        self._plot_cooling()
        self._plot_decay()

    def _setup_styles(self):
        """Estilos visuales premium"""
        style = ttk.Style()
        try:
            style.theme_use('clam')
        except tk.TclError:
            pass
        
        c = self.COLORS
        self.configure(bg=c['bg'])
        
        style.configure('TFrame', background=c['bg'])
        style.configure('TLabel', background=c['bg'], foreground=c['text_primary'], font=('Segoe UI', 10))
        style.configure('TButton', font=('Segoe UI', 10), padding=6)
        style.configure('TEntry', fieldbackground=c['input_bg'], foreground=c['input_fg'])
        style.configure('TLabelframe', background=c['bg'], foreground=c['text_primary'])
        style.configure('TLabelframe.Label', background=c['bg'], foreground=c['accent'], font=('Segoe UI', 10, 'bold'))
        style.configure('TNotebook', background=c['bg'])
        style.configure('TNotebook.Tab', font=('Segoe UI', 10, 'bold'), padding=[15, 8])

    def _create_status_bar(self):
        """Barra de estado premium"""
        c = self.COLORS
        self.status_bar = tk.Label(self, text="✅ Sistema Inicializado — Listo para simular",
                                  bg=c['sidebar'], fg=c['text_secondary'],
                                  font=('Segoe UI', 9), anchor='w', padx=12, pady=4)
        self.status_bar.pack(side='bottom', fill='x')

    def _update_status(self, message: str, level: str = 'info'):
        """Actualizar barra de estado con iconos y colores"""
        c = self.COLORS
        icons = {'info': '✅', 'warning': '⚠️', 'error': '❌', 'working': '⏳'}
        colors = {'info': c['success'], 'warning': c['warning'], 'error': c['error'], 'working': c['accent']}
        icon = icons.get(level, 'ℹ️')
        self.status_bar.config(text=f"{icon} {message}", fg=colors.get(level, c['text_secondary']))

    def _set_default_values(self):
        """Configura valores por defecto iniciales"""
        if self.params is None:
            self.T0_var.set(95.0)
            self.Tenv_var.set(25.0)
            self._calculate_auto_params()
            self.noise_var.set(0.5)
            
            # Valores para decaimiento
            self.N0_var.set(1000)
            self.half_var.set(10.0)
            self.tmax_d_var.set(50.0)
            self.run_sims_var.set(5)
        else:
            self.T0_var.set(self.params.T0)
            self.Tenv_var.set(self.params.Tenv)
            self.k_var.set(self.params.k)
            self.tmax_c_var.set(self.params.tmax)
            self.noise_var.set(self.params.noise)

    def _calculate_auto_params(self):
        """Calcula automáticamente k y tmax al cambiar las variables"""
        try:
            T0 = float(self.T0_var.get())
            Tenv = float(self.Tenv_var.get())
            
            if not (-273 <= T0 <= 1000) or not (-273 <= Tenv <= 1000):
                return
            
            auto_k = calculate_auto_k(T0, Tenv)
            self.k_var.set(round(auto_k, 5))
            
            auto_tmax = calculate_auto_tmax(T0, Tenv, auto_k)
            self.tmax_c_var.set(round(auto_tmax, 1))
            
            self._update_cooling_equation()
            self._plot_cooling()
            self._update_status(f"Enfriamiento: Parámetros recalculados (k={auto_k:.4f}, t_max={auto_tmax:.1f})")
            
        except (ValueError, tk.TclError):
            pass

    def _update_cooling_equation(self):
        """Muestra la ecuación de enfriamiento actualizada"""
        try:
            T0 = float(self.T0_var.get())
            Tenv = float(self.Tenv_var.get())
            k = float(self.k_var.get())
            equation = f"T(t) = {Tenv:.1f} + ({T0:.1f} - {Tenv:.1f}) × e^(-{k:.4f}×t)"
            self.equation_var.set(equation)
        except (ValueError, tk.TclError):
            self.equation_var.set("T(t) = T_env + (T₀ - T_env) × e^(-k×t)")

    def _update_decay_equation(self):
        """Muestra la ecuación de decaimiento actualizada"""
        try:
            N0 = int(self.N0_var.get())
            half = float(self.half_var.get())
            if half <= 0:
                raise ValueError("La vida media debe ser mayor que cero")
            lam = math.log(2) / half
            equation = f"N(t) = {N0} × e^(-{lam:.4f}×t)   (λ = ln(2)/{half:.1f})"
            self.decay_equation_var.set(equation)
        except (ValueError, tk.TclError, ZeroDivisionError):
            self.decay_equation_var.set("N(t) = N₀ × e^(-λ×t)")

    def _create_widgets(self):
        """Genera el layout premium"""
        nb = ttk.Notebook(self)
        nb.pack(fill='both', expand=True, padx=12, pady=12)

        tab_cooling = ttk.Frame(nb)
        nb.add(tab_cooling, text='🧊 Enfriamiento de Newton')
        self._init_cooling_tab(tab_cooling)

        tab_decay = ttk.Frame(nb)
        nb.add(tab_decay, text='☢️ Desintegración Radiactiva')
        self._init_decay_tab(tab_decay)

    def _init_cooling_tab(self, parent):
        c = self.COLORS
        
        # Frame izquierdo para controles
        frm_left = tk.Frame(parent, bg=c['sidebar'], width=330)
        frm_left.pack(side='left', fill='y', padx=10, pady=10)
        frm_left.pack_propagate(False)
        
        # Frame derecho para gráfica
        frm_right = tk.Frame(parent, bg=c['content_bg'])
        frm_right.pack(side='right', fill='both', expand=True, padx=10, pady=10)

        # Header de sección
        tk.Label(frm_left, text='Ley de Enfriamiento', font=('Segoe UI', 12, 'bold'),
                 bg=c['sidebar'], fg=c['accent']).pack(anchor='w', padx=10, pady=(15, 5))

        # Ecuación en display premium
        self.equation_var = tk.StringVar(value="T(t) = T_env + (T₀ - T_env) × e^(-k×t)")
        equation_label = tk.Label(frm_left, textvariable=self.equation_var, 
                                  font=('Courier New', 10, 'bold'), bg=c['sidebar_header'], 
                                  fg=c['text_primary'], relief='flat', padx=8, pady=8)
        equation_label.pack(fill='x', padx=10, pady=10)

        # Variables de control
        self.T0_var = tk.DoubleVar()
        self.Tenv_var = tk.DoubleVar()
        self.k_var = tk.DoubleVar()
        self.tmax_c_var = tk.DoubleVar()

        # Detección de cambios (Debounce)
        def debounced_callback(*args):
            if hasattr(self, '_debounce_timer') and self._debounce_timer is not None:
                try:
                    self.after_cancel(self._debounce_timer)
                except Exception:
                    pass
            self._debounce_timer = self.after(500, self._calculate_auto_params)
        
        self.T0_var.trace_add('write', debounced_callback)
        self.Tenv_var.trace_add('write', debounced_callback)

        # Campos de entrada interactivos
        fields = [
            ('Temp. Inicial T₀ (°C):', self.T0_var, False),
            ('Temp. Ambiente T_env (°C):', self.Tenv_var, False),
            ('Constante k (1/min):', self.k_var, True),
            ('Tiempo Máximo (min):', self.tmax_c_var, True),
        ]
        
        for label, var, readonly in fields:
            tk.Label(frm_left, text=label, bg=c['sidebar'], fg=c['text_primary'], font=('Segoe UI', 9)).pack(anchor='w', padx=10, pady=(5,0))
            entry = tk.Entry(frm_left, textvariable=var, font=('Segoe UI', 10), bg=c['input_bg'], fg=c['input_fg'], bd=0, insertbackground='white')
            entry.pack(fill='x', padx=10, pady=(2,8))
            if readonly:
                entry.config(state='readonly', readonlybackground=c['sidebar_header'])

        # Indicador auto-cálculo
        self.auto_calc_label = tk.Label(frm_left, text="🔄 Cálculo automático Activo", 
                                        bg=c['sidebar'], fg=c['success'], font=('Segoe UI', 9, 'bold'))
        self.auto_calc_label.pack(anchor='w', padx=10, pady=(2, 10))

        # Panel de Ajuste
        adjust_frame = tk.LabelFrame(frm_left, text=" Ajuste de Parámetros ", bg=c['sidebar'], fg=c['accent'], font=('Segoe UI', 10, 'bold'), bd=1)
        adjust_frame.pack(fill='x', padx=10, pady=10)

        self.noise_var = tk.DoubleVar()
        self.holdfit_result = tk.StringVar(value='--')

        tk.Label(adjust_frame, text='Desv. Ruido Sintético:', bg=c['sidebar'], fg=c['text_secondary']).pack(anchor='w', padx=8, pady=(5,0))
        tk.Entry(adjust_frame, textvariable=self.noise_var, font=('Segoe UI', 9), bg=c['input_bg'], fg=c['input_fg'], bd=0).pack(fill='x', padx=8, pady=(2,8))

        btn_fit = tk.Button(adjust_frame, text='Generar Datos y Ajustar k', font=('Segoe UI', 9, 'bold'),
                            bg=c['accent'], fg='white', relief='flat', cursor='hand2', command=self._run_cooling_fit)
        btn_fit.pack(fill='x', padx=8, pady=5)
        btn_fit.bind('<Enter>', lambda e: btn_fit.config(bg=c['accent_hover']))
        btn_fit.bind('<Leave>', lambda e: btn_fit.config(bg=c['accent']))

        tk.Label(adjust_frame, text='k Estimado:', bg=c['sidebar'], fg=c['text_secondary']).pack(anchor='w', padx=8, pady=(5,0))
        tk.Label(adjust_frame, textvariable=self.holdfit_result, bg=c['sidebar'], fg=c['success'], font=('Segoe UI', 10, 'bold')).pack(anchor='w', padx=8, pady=(0,5))

        # Botón guardar
        btn_save = tk.Button(frm_left, text='💾 Guardar Gráfica', font=('Segoe UI', 10, 'bold'),
                             bg='#34495e', fg='white', relief='flat', cursor='hand2', 
                             command=lambda: save_plot_figure(self.fig_cooling, self))
        btn_save.pack(fill='x', padx=10, pady=(15, 5))
        btn_save.bind('<Enter>', lambda e: btn_save.config(bg='#2c3e50'))
        btn_save.bind('<Leave>', lambda e: btn_save.config(bg='#34495e'))

        # Matplotlib setup oscuro
        self.fig_cooling = plt.figure(facecolor='#1a1a2e')
        self.ax_cooling = self.fig_cooling.add_subplot(111, facecolor='#0f0f23')
        self.canvas_cooling = FigureCanvasTkAgg(self.fig_cooling, master=frm_right)
        self.canvas_cooling.get_tk_widget().pack(fill='both', expand=True)

    def _plot_cooling(self):
        """Grafica cooling con tema oscuro de alta calidad"""
        try:
            T0 = float(self.T0_var.get())
            Tenv = float(self.Tenv_var.get())
            k = float(self.k_var.get())
            tmax = float(self.tmax_c_var.get())
            
            if not (-273 <= T0 <= 1000) or not (-273 <= Tenv <= 1000):
                raise ValueError("Temperatura incorrecta (-273°C a 1000°C)")
            if tmax <= 0:
                raise ValueError("t_max debe ser > 0")
            if k <= 0:
                raise ValueError("Constante k debe ser > 0")
                
        except (ValueError, tk.TclError) as e:
            self.ax_cooling.clear()
            self.ax_cooling.text(0.5, 0.5, f"Error: {str(e)}", 
                               ha='center', va='center', color='#e74c3c', fontsize=12)
            self.canvas_cooling.draw()
            return

        t = np.linspace(0, tmax, 400)
        T_analytic = PhysicsModels.newton_analytic(T0, Tenv, k, t)
        T_euler = PhysicsModels.newton_euler(T0, Tenv, k, t)

        self.ax_cooling.clear()
        self.ax_cooling.plot(t, T_analytic, label='Solución Analítica', linewidth=2.5, color='#e94560')
        self.ax_cooling.plot(t, T_euler, '--', label='Método de Euler', linewidth=1.5, color='#00d2ff', alpha=0.8)
        self.ax_cooling.axhline(y=Tenv, color='#f39c12', linestyle=':', label=f'T_env = {Tenv}°C')
        
        if self.cooling_fit_data is not None:
            td, Td = self.cooling_fit_data
            self.ax_cooling.scatter(td, Td, s=30, label='Datos Experimentales (Ruido)', color='#f1c40f', zorder=5)
            
            # Curva ajustada actual
            k_current = float(self.k_var.get())
            T_fit = PhysicsModels.newton_analytic(T0, Tenv, k_current, t)
            self.ax_cooling.plot(t, T_fit, ':', label=f'Curva Ajuste (k={k_current:.4f})', linewidth=2, color='#2ecc71')
        
        self.ax_cooling.set_xlabel('Tiempo (minutos)', color='#eaeaea')
        self.ax_cooling.set_ylabel('Temperatura (°C)', color='#eaeaea')
        self.ax_cooling.set_title(f'Ley de Enfriamiento (T₀={T0}°C, T_env={Tenv}°C)', color='#eaeaea', fontweight='bold')
        self.ax_cooling.legend(facecolor='#16213e', edgecolor='#3a3a5a', labelcolor='#eaeaea')
        self.ax_cooling.grid(True, alpha=0.15, color='#4a4a6a')
        self.ax_cooling.tick_params(colors='#a0a0b0')
        for spine in self.ax_cooling.spines.values():
            spine.set_color('#3a3a5a')
            
        self.fig_cooling.tight_layout()
        self.canvas_cooling.draw()

    def _run_cooling_fit(self):
        """Ejecuta el ajuste por curve_fit"""
        try:
            T0 = float(self.T0_var.get())
            Tenv = float(self.Tenv_var.get())
            k_true = float(self.k_var.get())
            tmax = float(self.tmax_c_var.get())
            noise = float(self.noise_var.get())
            
            if noise < 0:
                raise ValueError("El ruido no puede ser negativo")
            self._update_status("Ejecutando ajuste de parámetros experimental...", 'working')
                
        except Exception as e:
            self._update_status(f"Error de entrada: {e}", 'error')
            messagebox.showerror('Entrada inválida', str(e), parent=self)
            return

        t_data = np.linspace(0, tmax, 30)
        Td = generate_synthetic_cooling_data(T0, Tenv, k_true, t_data, noise_std=noise)
        self.cooling_fit_data = (t_data, Td)

        def fit_thread():
            try:
                k_est, pcov = fit_newton_to_data(t_data, Td, Tenv, initial_k=0.01)
                error = abs(k_est - k_true) / k_true * 100
                self.after(0, lambda: self._update_fit_result(k_est, error))
            except Exception as e:
                self.after(0, lambda: self.holdfit_result.set(f"Error: {e}"))

        threading.Thread(target=fit_thread, daemon=True).start()
        self.holdfit_result.set("Optimizando...")

    def _update_fit_result(self, k_est, error):
        self.holdfit_result.set(f"k = {k_est:.5f} (Error: {error:.2f}%)")
        self._plot_cooling()
        self._update_status(f"Ajuste completado exitosamente: k_est = {k_est:.5f}")

    def _init_decay_tab(self, parent):
        c = self.COLORS
        
        # Frame izquierdo para controles
        frm_left = tk.Frame(parent, bg=c['sidebar'], width=330)
        frm_left.pack(side='left', fill='y', padx=10, pady=10)
        frm_left.pack_propagate(False)
        
        # Frame derecho para gráfica
        frm_right = tk.Frame(parent, bg=c['content_bg'])
        frm_right.pack(side='right', fill='both', expand=True, padx=10, pady=10)

        # Header de sección
        tk.Label(frm_left, text='Desintegración Radiactiva', font=('Segoe UI', 12, 'bold'),
                 bg=c['sidebar'], fg=c['accent']).pack(anchor='w', padx=10, pady=(15, 5))

        # Ecuación en display premium
        self.decay_equation_var = tk.StringVar(value="N(t) = N₀ × e^(-λ×t)")
        equation_label = tk.Label(frm_left, textvariable=self.decay_equation_var,
                                  font=('Courier New', 9, 'bold'), bg=c['sidebar_header'], 
                                  fg=c['text_primary'], relief='flat', padx=8, pady=8)
        equation_label.pack(fill='x', padx=10, pady=10)

        # Variables
        self.N0_var = tk.IntVar()
        self.half_var = tk.DoubleVar()
        self.tmax_d_var = tk.DoubleVar()
        self.run_sims_var = tk.IntVar()

        # Detección de cambios
        def update_decay_equation(*args):
            self._update_decay_equation()
        self.N0_var.trace_add('write', update_decay_equation)
        self.half_var.trace_add('write', update_decay_equation)

        # Campos de entrada
        fields = [
            ('Núcleos Iniciales N₀:', self.N0_var),
            ('Vida Media (t½):', self.half_var),
            ('Tiempo Máximo:', self.tmax_d_var),
            ('Cantidad Simulaciones (1-20):', self.run_sims_var),
        ]
        
        for label, var in fields:
            tk.Label(frm_left, text=label, bg=c['sidebar'], fg=c['text_primary'], font=('Segoe UI', 9)).pack(anchor='w', padx=10, pady=(5,0))
            tk.Entry(frm_left, textvariable=var, font=('Segoe UI', 10), bg=c['input_bg'], fg=c['input_fg'], bd=0, insertbackground='white').pack(fill='x', padx=10, pady=(2,8))

        # Botones de control
        btn_sim = tk.Button(frm_left, text='⚡ Ejecutar Simulación', font=('Segoe UI', 10, 'bold'),
                            bg=c['accent'], fg='white', relief='flat', cursor='hand2', command=self._plot_decay)
        btn_sim.pack(fill='x', padx=10, pady=(15, 5))
        btn_sim.bind('<Enter>', lambda e: btn_sim.config(bg=c['accent_hover']))
        btn_sim.bind('<Leave>', lambda e: btn_sim.config(bg=c['accent']))

        btn_save = tk.Button(frm_left, text='💾 Guardar Gráfica', font=('Segoe UI', 10, 'bold'),
                             bg='#34495e', fg='white', relief='flat', cursor='hand2', 
                             command=lambda: save_plot_figure(self.fig_decay, self))
        btn_save.pack(fill='x', padx=10, pady=5)
        btn_save.bind('<Enter>', lambda e: btn_save.config(bg='#2c3e50'))
        btn_save.bind('<Leave>', lambda e: btn_save.config(bg='#34495e'))

        # Matplotlib setup oscuro
        self.fig_decay = plt.figure(facecolor='#1a1a2e')
        self.ax_decay = self.fig_decay.add_subplot(111, facecolor='#0f0f23')
        self.canvas_decay = FigureCanvasTkAgg(self.fig_decay, master=frm_right)
        self.canvas_decay.get_tk_widget().pack(fill='both', expand=True)

    def _plot_decay(self):
        """Grafica decaimiento radioactivo estocástico Monte Carlo"""
        try:
            N0 = int(self.N0_var.get())
            half = float(self.half_var.get())
            tmax = float(self.tmax_d_var.get())
            sims = max(1, min(20, int(self.run_sims_var.get())))
            
            if N0 <= 0:
                raise ValueError("N₀ debe ser positivo")
            if half <= 0:
                raise ValueError("Vida media debe ser positiva")
            if tmax <= 0:
                raise ValueError("Tiempo máximo debe ser positivo")
            self._update_status(f"Simulando decaimiento: analítico vs {sims} corridas estocásticas Monte Carlo...", 'working')
                
        except Exception as e:
            self._update_status(f"Error de simulación: {e}", 'error')
            messagebox.showerror('Entrada inválida', str(e), parent=self)
            return

        t = np.linspace(0, tmax, 201)
        N_analytic = PhysicsModels.radioactive_analytic(N0, half, t)

        self.ax_decay.clear()
        self.ax_decay.plot(t, N_analytic, label='Solución Analítica (Determinista)', linewidth=3, color='#e94560')

        # Simulaciones Monte Carlo
        rng = np.random.default_rng()
        colors = plt.cm.rainbow(np.linspace(0, 1, sims))
        
        for i in range(sims):
            counts = PhysicsModels.radioactive_stochastic(N0, half, t, rng=rng)
            self.ax_decay.step(t, counts, where='post', alpha=0.5, 
                             label=f'Sim #{i+1}', linewidth=1.2, color=colors[i])

        self.ax_decay.set_xlabel('Tiempo', color='#eaeaea')
        self.ax_decay.set_ylabel('Núcleos Restantes', color='#eaeaea')
        self.ax_decay.set_title(f'Decaimiento Radioactivo (N₀={N0}, t½={half})', color='#eaeaea', fontweight='bold')
        self.ax_decay.legend(facecolor='#16213e', edgecolor='#3a3a5a', labelcolor='#eaeaea')
        self.ax_decay.grid(True, alpha=0.15, color='#4a4a6a')
        self.ax_decay.tick_params(colors='#a0a0b0')
        self.ax_decay.set_ylim(bottom=0)
        for spine in self.ax_decay.spines.values():
            spine.set_color('#3a3a5a')
            
        self.fig_decay.tight_layout()
        self.canvas_decay.draw()
        self._update_status(f"Simulación decaimiento: {sims} corridas estocásticas completadas")

# Entry point
def main():
    parser = argparse.ArgumentParser(description='App de modelos de enfriamiento y decaimiento')
    parser.add_argument('--T0', type=float, help='Temperatura inicial T0')
    parser.add_argument('--Tenv', type=float, help='Temperatura ambiente T_env')
    parser.add_argument('--k', type=float, help='Constante de enfriamiento k')
    parser.add_argument('--tmax', type=float, help='Tiempo máximo para simulación')
    parser.add_argument('--noise', type=float, help='Desviación estándar del ruido sintético')

    args = parser.parse_args()

    params = None
    if any([args.T0, args.Tenv, args.k, args.tmax, args.noise]):
        T0 = args.T0 if args.T0 is not None else 95.0
        Tenv = args.Tenv if args.Tenv is not None else 25.0
        
        if args.k is None:
            k = calculate_auto_k(T0, Tenv)
        else:
            k = args.k
            
        if args.tmax is None:
            tmax = calculate_auto_tmax(T0, Tenv, k)
        else:
            tmax = args.tmax

        params = ModelParams(
            T0=T0,
            Tenv=Tenv,
            k=k,
            tmax=tmax,
            noise=args.noise if args.noise is not None else 0.5,
        )

    try:
        app = ModelingApp(params=params)
        app.mainloop()
    except Exception as e:
        print('Error al ejecutar la aplicación:', e, file=sys.stderr)
        messagebox.showerror("Error Fatal", f"No se pudo iniciar la aplicación:\n{str(e)}")

if __name__ == '__main__':
    main()