#!/usr/bin/env python3
"""Models Cooling & Decay App - CON CÁLCULO AUTOMÁTICO Y ECUACIONES

Una aplicación Python que modela:
- Ley de enfriamiento de Newton (analítico + numérico Euler + ajuste de parámetros)
- Decaimiento radioactivo (analítico + Monte Carlo estocástico)
- Incluye GUI con Tkinter, gráficos y ajuste de datos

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

# Configuración de estilo matplotlib
try:
    plt.style.use('seaborn-v0_8')
except:
    plt.style.use('seaborn')

@dataclass
class ModelParams:
    """Clase para almacenar parámetros del modelo"""
    T0: float
    Tenv: float
    k: float
    tmax: float
    noise: float

class PhysicsModels:
    """Clase para cálculos físicos"""
    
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
        filetypes=[('PNG image','*.png'), ('PDF','*.pdf'), ('All files','*.*')]
    )
    if fname:
        try:
            fig.savefig(fname, dpi=300, bbox_inches='tight')
            messagebox.showinfo("Guardado", f"Gráfica guardada en:\n{fname}", parent=parent)
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo guardar:\n{str(e)}", parent=parent)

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
        
    except RuntimeError as e:
        raise RuntimeError(f"Error en el ajuste: {str(e)}")
    except Exception as e:
        raise RuntimeError(f"Error inesperado en ajuste: {str(e)}")

def calculate_auto_k(T0: float, T_env: float) -> float:
    """Calcula automáticamente la constante k basada en las temperaturas"""
    delta_T = abs(T0 - T_env)
    
    if delta_T < 0.1:
        delta_T = 0.1
    
    # Fórmula mejorada para k automática
    base_k = 0.1
    
    # Escalar k según la diferencia de temperatura
    if delta_T < 10:
        scale_factor = 2.0
    elif delta_T > 50:
        scale_factor = 0.3
    else:
        scale_factor = 1.0
    
    auto_k = base_k * scale_factor * (10.0 / delta_T)
    
    return max(0.005, min(0.5, auto_k))

def calculate_auto_tmax(T0: float, T_env: float, k: float) -> float:
    """Calcula automáticamente el tiempo máximo"""
    if k <= 0:
        k = 0.1
    
    # Tiempo para alcanzar el 95% del enfriamiento
    t_95 = -math.log(0.05) / k
    
    # Ajustar a valores redondos según la magnitud
    if t_95 < 10:
        return math.ceil(t_95)
    elif t_95 < 100:
        return math.ceil(t_95 / 5) * 5
    else:
        return math.ceil(t_95 / 10) * 10

# --- GUI Application ---
class ModelingApp(tk.Tk):
    def __init__(self, params: Optional[ModelParams] = None):
        super().__init__()
        self.title("Modelado: Enfriamiento de Newton y Decaimiento Radiactivo - CÁLCULO AUTOMÁTICO")
        self.geometry('1100x750')
        
        self.params = params
        self.cooling_fit_data = None
        self.auto_calculate = True
        self._debounce_timer = None
        
        self._create_widgets()
        self._set_default_values()
        self._plot_cooling()
        self._plot_decay()

    def _set_default_values(self):
        """Configura valores automáticos para los parámetros"""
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

    def _calculate_auto_params(self):
        """Calcula k y tmax automáticamente basado en T0 y Tenv"""
        try:
            T0 = float(self.T0_var.get())
            Tenv = float(self.Tenv_var.get())
            
            if not (-273 <= T0 <= 1000) or not (-273 <= Tenv <= 1000):
                return
            
            # Calcular k automáticamente
            auto_k = calculate_auto_k(T0, Tenv)
            self.k_var.set(round(auto_k, 6))
            
            # Calcular tmax automáticamente
            auto_tmax = calculate_auto_tmax(T0, Tenv, auto_k)
            self.tmax_c_var.set(round(auto_tmax, 1))
            
            # Actualizar ecuaciones
            self._update_cooling_equation()
            
            # Actualizar gráfica automáticamente
            self._plot_cooling()
            
        except (ValueError, tk.TclError):
            pass

    def _update_cooling_equation(self):
        """Actualiza la visualización de la ecuación de enfriamiento"""
        try:
            T0 = float(self.T0_var.get())
            Tenv = float(self.Tenv_var.get())
            k = float(self.k_var.get())
            
            equation = f"T(t) = {Tenv:.1f} + ({T0:.1f} - {Tenv:.1f}) × e^(-{k:.4f}×t)"
            self.equation_var.set(equation)
            
        except (ValueError, tk.TclError):
            self.equation_var.set("T(t) = T_env + (T₀ - T_env) × e^(-k×t)")

    def _update_decay_equation(self):
        """Actualiza la visualización de la ecuación de decaimiento"""
        try:
            N0 = int(self.N0_var.get())
            half = float(self.half_var.get())
            lam = math.log(2) / half
            
            equation = f"N(t) = {N0} × e^(-{lam:.4f}×t)   (λ = ln(2)/{half:.1f})"
            self.decay_equation_var.set(equation)
            
        except (ValueError, tk.TclError):
            self.decay_equation_var.set("N(t) = N₀ × e^(-λ×t)")

    def _create_widgets(self):
        nb = ttk.Notebook(self)
        nb.pack(fill='both', expand=True, padx=8, pady=8)

        tab_cooling = ttk.Frame(nb)
        nb.add(tab_cooling, text='Enfriamiento (Newton)')
        self._init_cooling_tab(tab_cooling)

        tab_decay = ttk.Frame(nb)
        nb.add(tab_decay, text='Desintegración Radiactiva')
        self._init_decay_tab(tab_decay)

    def _init_cooling_tab(self, parent):
        # Frame izquierdo para controles
        frm_left = ttk.Frame(parent)
        frm_left.pack(side='left', fill='y', padx=8, pady=8)
        
        # Frame derecho para gráfica
        frm_right = ttk.Frame(parent)
        frm_right.pack(side='right', fill='both', expand=True, padx=8, pady=8)

        # Título
        ttk.Label(frm_left, text='Ley de Enfriamiento de Newton', 
                 font=('Arial', 11, 'bold')).pack(anchor='w', pady=(0,10))

        # Mostrar ecuación
        self.equation_var = tk.StringVar(value="T(t) = T_env + (T₀ - T_env) × e^(-k×t)")
        equation_label = ttk.Label(frm_left, textvariable=self.equation_var, 
                                  font=('Courier', 9), background='#f0f0f0', 
                                  relief='solid', padding=5)
        equation_label.pack(fill='x', pady=(0,15))

        # Variables
        self.T0_var = tk.DoubleVar()
        self.Tenv_var = tk.DoubleVar()
        self.k_var = tk.DoubleVar()
        self.tmax_c_var = tk.DoubleVar()

        # Configurar detección de cambios con debounce
        def debounced_callback(*args):
            if hasattr(self, '_debounce_timer'):
                self.after_cancel(self._debounce_timer)
            self._debounce_timer = self.after(500, self._calculate_auto_params)
        
        self.T0_var.trace('w', debounced_callback)
        self.Tenv_var.trace('w', debounced_callback)

        # Campos de entrada
        entries = [
            ('Temperatura inicial T₀ (°C):', self.T0_var, False),
            ('Temperatura ambiente T_env (°C):', self.Tenv_var, False),
            ('Constante k (1/minuto):', self.k_var, True),
            ('Tiempo máximo (minutos):', self.tmax_c_var, True),
        ]
        
        for label, var, readonly in entries:
            ttk.Label(frm_left, text=label).pack(anchor='w', pady=(8,0))
            entry = ttk.Entry(frm_left, textvariable=var, width=20)
            entry.pack(fill='x', pady=(0,8))
            if readonly:
                entry.config(state='readonly')

        # Indicador de cálculo automático
        self.auto_calc_label = ttk.Label(frm_left, text="🔄 Cálculo automático ACTIVO", 
                                        foreground='green', font=('Arial', 9, 'bold'))
        self.auto_calc_label.pack(anchor='w', pady=(5, 10))

        ttk.Separator(frm_left).pack(fill='x', pady=10)

        # Botón para recálculo manual
        ttk.Button(frm_left, text='Recalcular Parámetros', 
                  command=self._recalculate_params).pack(fill='x', pady=6)

        # Controles para ajuste de datos sintéticos
        ttk.Label(frm_left, text='Ajuste a datos sintéticos', 
                 font=('Arial', 9, 'bold')).pack(anchor='w', pady=(0,6))
        
        self.noise_var = tk.DoubleVar()
        self.holdfit_result = tk.StringVar(value='--')

        ttk.Label(frm_left, text='Ruido (desv. estándar):').pack(anchor='w')
        ttk.Entry(frm_left, textvariable=self.noise_var, width=20).pack(fill='x', pady=(0,8))

        ttk.Button(frm_left, text='Generar datos y ajustar k', 
                  command=self._run_cooling_fit).pack(fill='x', pady=6)
        
        ttk.Label(frm_left, text='k estimado:').pack(anchor='w', pady=(10,0))
        ttk.Label(frm_left, textvariable=self.holdfit_result, 
                 foreground='blue', font=('Arial', 9, 'bold')).pack(anchor='w')

        ttk.Separator(frm_left).pack(fill='x', pady=10)

        # Controles de gráfica
        ttk.Button(frm_left, text='Actualizar gráfica', 
                  command=self._plot_cooling).pack(fill='x', pady=6)
        ttk.Button(frm_left, text='Guardar gráfica', 
                  command=lambda: save_plot_figure(self.fig_cooling, self)).pack(fill='x', pady=4)

        # Área de gráfica
        self.fig_cooling, self.ax_cooling = plt.subplots(figsize=(7, 5))
        self.canvas_cooling = FigureCanvasTkAgg(self.fig_cooling, master=frm_right)
        self.canvas_cooling.get_tk_widget().pack(fill='both', expand=True)

    def _recalculate_params(self):
        """Recalcula parámetros automáticamente"""
        self._calculate_auto_params()
        messagebox.showinfo("Recálculo", "Parámetros recalculados automáticamente", parent=self)

    def _plot_cooling(self):
        """Actualiza la gráfica de enfriamiento"""
        try:
            T0 = float(self.T0_var.get())
            Tenv = float(self.Tenv_var.get())
            k = float(self.k_var.get())
            tmax = float(self.tmax_c_var.get())
            
            if not (-273 <= T0 <= 1000) or not (-273 <= Tenv <= 1000):
                raise ValueError("Temperatura fuera de rango (-273°C a 1000°C)")
            if tmax <= 0:
                raise ValueError("El tiempo máximo debe ser positivo")
            if k <= 0:
                raise ValueError("La constante k debe ser positiva")
                
        except (ValueError, tk.TclError) as e:
            self.ax_cooling.clear()
            self.ax_cooling.text(0.5, 0.5, f"Error: {str(e)}", 
                               ha='center', va='center', transform=self.ax_cooling.transAxes,
                               color='red', fontsize=12)
            self.ax_cooling.set_title('Error en parámetros de entrada')
            self.canvas_cooling.draw()
            return

        t = np.linspace(0, tmax, 400)
        T_analytic = PhysicsModels.newton_analytic(T0, Tenv, k, t)
        T_euler = PhysicsModels.newton_euler(T0, Tenv, k, t)

        self.ax_cooling.clear()
        self.ax_cooling.plot(t, T_analytic, label='Analítico (Newton)', linewidth=2.5, color='blue')
        self.ax_cooling.plot(t, T_euler, '--', label='Euler (numérico)', linewidth=1.5, color='red', alpha=0.8)
        
        # Mostrar datos de ajuste si existen
        if self.cooling_fit_data is not None:
            td, Td = self.cooling_fit_data
            self.ax_cooling.scatter(td, Td, s=30, label='Datos sintéticos', 
                                  color='orange', alpha=0.7, zorder=5)
            
            # Mostrar curva ajustada
            k_current = float(self.k_var.get())
            T_fit = PhysicsModels.newton_analytic(T0, Tenv, k_current, t)
            self.ax_cooling.plot(t, T_fit, ':', label=f'Ajuste (k={k_current:.4f})', 
                               linewidth=2, color='green')
        
        self.ax_cooling.set_xlabel('Tiempo (minutos)')
        self.ax_cooling.set_ylabel('Temperatura (°C)')
        self.ax_cooling.set_title(f'Ley de Enfriamiento de Newton\nT₀={T0}°C, T_env={Tenv}°C, k={k:.4f} 1/minuto')
        self.ax_cooling.legend()
        self.ax_cooling.grid(True, alpha=0.3)
        self.fig_cooling.tight_layout()
        self.canvas_cooling.draw()

    def _run_cooling_fit(self):
        """Ejecuta el ajuste de parámetros"""
        try:
            T0 = float(self.T0_var.get())
            Tenv = float(self.Tenv_var.get())
            k_true = float(self.k_var.get())
            tmax = float(self.tmax_c_var.get())
            noise = float(self.noise_var.get())
            
            if noise < 0:
                raise ValueError("El ruido no puede ser negativo")
                
        except Exception as e:
            messagebox.showerror('Entrada inválida', str(e), parent=self)
            return

        t_data = np.linspace(0, tmax, 30)
        Td = generate_synthetic_cooling_data(T0, Tenv, k_true, t_data, noise_std=noise)
        self.cooling_fit_data = (t_data, Td)

        def fit_thread():
            try:
                k_est, pcov = fit_newton_to_data(t_data, Td, Tenv, initial_k=0.01)
                error = abs(k_est - k_true) / k_true * 100
                
                self.after(0, lambda: self._update_fit_result(k_est, error, pcov))
                
            except Exception as e:
                self.after(0, lambda: self.holdfit_result.set(f"Error: {e}"))

        threading.Thread(target=fit_thread, daemon=True).start()
        self.holdfit_result.set("Ajustando...")

    def _update_fit_result(self, k_est, error, pcov):
        """Actualiza el resultado del ajuste"""
        self.holdfit_result.set(f"k = {k_est:.6f}\nError: {error:.2f}%")
        self._plot_cooling()

    def _init_decay_tab(self, parent):
        frm_left = ttk.Frame(parent)
        frm_left.pack(side='left', fill='y', padx=8, pady=8)
        
        frm_right = ttk.Frame(parent)
        frm_right.pack(side='right', fill='both', expand=True, padx=8, pady=8)

        ttk.Label(frm_left, text='Ley de Desintegración Radiactiva', 
                 font=('Arial', 11, 'bold')).pack(anchor='w', pady=(0,10))

        # Mostrar ecuación de decaimiento
        self.decay_equation_var = tk.StringVar(value="N(t) = N₀ × e^(-λ×t)")
        equation_label = ttk.Label(frm_left, textvariable=self.decay_equation_var,
                                  font=('Courier', 9), background='#f0f0f0',
                                  relief='solid', padding=5)
        equation_label.pack(fill='x', pady=(0,15))

        # Variables
        self.N0_var = tk.IntVar()
        self.half_var = tk.DoubleVar()
        self.tmax_d_var = tk.DoubleVar()
        self.run_sims_var = tk.IntVar()

        # Configurar detección de cambios para ecuación de decaimiento
        def update_decay_equation(*args):
            self._update_decay_equation()
        
        self.N0_var.trace('w', update_decay_equation)
        self.half_var.trace('w', update_decay_equation)

        fields = [
            ('N₀ (núcleos iniciales):', self.N0_var),
            ('Vida media (t½):', self.half_var),
            ('Tiempo máximo:', self.tmax_d_var),
            ('Número de simulaciones:', self.run_sims_var),
        ]
        
        for label, var in fields:
            ttk.Label(frm_left, text=label).pack(anchor='w', pady=(8,0))
            ttk.Entry(frm_left, textvariable=var, width=20).pack(fill='x', pady=(0,8))

        ttk.Button(frm_left, text='Ejecutar Simulación', 
                  command=self._plot_decay).pack(fill='x', pady=12)
        ttk.Button(frm_left, text='Guardar Gráfica', 
                  command=lambda: save_plot_figure(self.fig_decay, self)).pack(fill='x', pady=4)

        # Área de gráfica
        self.fig_decay, self.ax_decay = plt.subplots(figsize=(7, 5))
        self.canvas_decay = FigureCanvasTkAgg(self.fig_decay, master=frm_right)
        self.canvas_decay.get_tk_widget().pack(fill='both', expand=True)

    def _plot_decay(self):
        """Actualiza la gráfica de decaimiento radioactivo"""
        try:
            N0 = int(self.N0_var.get())
            half = float(self.half_var.get())
            tmax = float(self.tmax_d_var.get())
            sims = max(1, min(20, int(self.run_sims_var.get())))
            
            if N0 <= 0:
                raise ValueError("N₀ debe ser positivo")
            if half <= 0:
                raise ValueError("La vida media debe ser positiva")
            if tmax <= 0:
                raise ValueError("El tiempo máximo debe ser positivo")
                
        except Exception as e:
            messagebox.showerror('Entrada inválida', str(e), parent=self)
            return

        t = np.linspace(0, tmax, 201)
        N_analytic = PhysicsModels.radioactive_analytic(N0, half, t)

        self.ax_decay.clear()
        self.ax_decay.plot(t, N_analytic, label='Solución Analítica', 
                          linewidth=3, color='red', alpha=0.8)

        # Ejecutar simulaciones estocásticas
        rng = np.random.default_rng()
        colors = plt.cm.viridis(np.linspace(0, 1, sims))
        
        for i in range(sims):
            counts = PhysicsModels.radioactive_stochastic(N0, half, t, rng=rng)
            self.ax_decay.step(t, counts, where='post', alpha=0.6, 
                             label=f'Sim #{i+1}', linewidth=1.2, color=colors[i])

        self.ax_decay.set_xlabel('Tiempo')
        self.ax_decay.set_ylabel('Núcleos Restantes')
        self.ax_decay.set_title('Decaimiento Radioactivo - Analítico vs Monte Carlo')
        self.ax_decay.legend()
        self.ax_decay.grid(True, alpha=0.3)
        self.ax_decay.set_ylim(bottom=0)
        self.fig_decay.tight_layout()
        self.canvas_decay.draw()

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