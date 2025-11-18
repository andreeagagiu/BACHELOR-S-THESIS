import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# Parametrii sistemului Chua
alpha = 15.6
beta = 28
m0 = -8 / 7
m1 = -5 / 7

# Funcția neliniară f(x)
def f(x):
    return m1 * x + 0.5 * (m0 - m1) * (np.abs(x + 1) - np.abs(x - 1))

# Derivata funcției f(x) pe porțiuni
def df_piecewise(x):
    return np.where(np.abs(x) < 1, m1, m0)

# Sistemul Chua
def chua(t, v):
    x, y, z = v
    dx = alpha * (y - x - f(x))
    dy = x - y + z
    dz = -beta * y
    return [dx, dy, dz]

# Simulare
t_span = (0, 300)
t_eval = np.linspace(*t_span, 30000)
#initial_state= np.random.randn(3)*0.1
initial_state= [0, 0.1, 0]
sol = solve_ivp(chua, t_span, initial_state, t_eval=t_eval, method='DOP853',rtol=1e-6,atol=1e-9)
x, y, z = sol.y

# Detectăm zonele de singularitate f'(x) = -1 = singularitatea apare exact la x ≈ ±1
epsilon = 0.05
zone_singular = (np.abs(x - 1) < epsilon) | (np.abs(x + 1) < epsilon)

# Calcul procent
num_total = len(x)
num_singular = np.sum(zone_singular)
procent = 100 * num_singular / num_total

print(f"Procentul de puncte în zona de singularitate (x ≈ ±1): {procent:.4f}%")

# Vizualizare traiectorie și zone de singularitate
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
ax.plot(x, y, z, lw=0.3, color='blue', label='Traiectorie Chua')
ax.scatter(x[zone_singular], y[zone_singular], z[zone_singular], c='orange', s=1, label='Zone de singularitate')

# Planuri verticale la x = ±1
y_plane, z_plane = np.meshgrid(np.linspace(np.min(y), np.max(y), 30),
                               np.linspace(np.min(z), np.max(z), 30))
for x_val in [-1, 1]:
    x_plane = np.full_like(y_plane, x_val)
    ax.plot_surface(x_plane, y_plane, z_plane, color='orange', alpha=0.1)

# Etichete
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
ax.legend()
plt.tight_layout()
plt.show() 

