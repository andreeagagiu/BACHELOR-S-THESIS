import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp 

# Parametrii sistemului Lorenz
sigma = 10
beta = 8/3
rho = 28
# Definirea sistemului Lorenz
def lorenz_system(t, vector):
    x, y, z = vector  
    dx = sigma*(y-x)
    dy = x*(rho-z) - y
    dz = x*y - beta*z
    d_vector = [dx, dy, dz]
    return d_vector
#Condiții inițiale și interval de timp
initial_condition= [0.0, 1.0, 1.0] 
# initial_condition = np.random.randn(3)
t_start = 0 
t_end = 100
Fs = 100 #frecvența de eșantionare
time_span = np.linspace(t_start, t_end, int((t_end - t_start) * Fs))
# Integrarea sistemului Lorenz
sol = solve_ivp(lorenz_system,[t_start, t_end], initial_condition,t_eval=time_span, method='DOP853',rtol=1e-6,atol=1e-9)    
# Extragere soluții
x_sol, y_sol, z_sol = sol.y
#Plotare atractor 
fig, ax = plt.subplots(subplot_kw={'projection':'3d'})
lorenz_plt, = ax.plot(x_sol, y_sol, z_sol, lw=0.5, color='blue')
ax.set_title("Atractorul Lorenz")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("z")
plt.show()