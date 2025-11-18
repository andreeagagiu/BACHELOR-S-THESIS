
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp 
# Parametrii sistemului Chua
alfa = 15.6
#alfa = 9.4
beta = 28
#beta = 16
m0 = -8/7
m1 = -5/7
# Definirea sistemului Chua 
def f_nonlinear(x):
    return m1 * x + (m0 - m1) * (np.abs(x + 1) - np.abs(x - 1)) / 2
def chua_system(t, vector):
    x, y, z = vector
    dx = alfa * (y - x - f_nonlinear(x))
    dy = x - y + z
    dz = -beta * y
    d_vector = [dx, dy, dz]
    return d_vector
# Condiții inițiale și interval de timp
# initial_condition = np.random.randn(3)*0.1 # np.random.rand(3)*0.5
initial_condition = [0.0, 0.1, 0.0]  
t_start = 0
t_end = 500
Fs = 100 
time_span = np.linspace(t_start, t_end, int((t_end - t_start) * Fs))
# Integrarea sistemului Chua
sol = solve_ivp(chua_system, [t_start, t_end], initial_condition, t_eval=time_span, method='DOP853',rtol=1e-6,atol=1e-9)
# Extragere soluțiile x, y și z
x_sol = sol.y[0]  # x(t)
y_sol = sol.y[1]  # y(t)
z_sol = sol.y[2]  # z(t)
# Plotare atractor
fig1, ax = plt.subplots(subplot_kw={'projection': '3d'})
chua_plt, = ax.plot(x_sol, y_sol, z_sol, lw=0.5, color='blue')
ax.set_title("Atractorul Chua")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
plt.show()
