
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.integrate import solve_ivp 


alpha = 15.6
beta = 28
m0 = -8/7
m1 = -5/7

def chua_nonlinearity(x):
    return m1 * x + 0.5 * (m0 - m1) * (np.abs(x + 1) - np.abs(x - 1))

def chua_system(t,state):
    x, y, z = state
    dxdt = alpha * (y - x - chua_nonlinearity(x))
    dydt = x - y + z
    dzdt = -beta * y
    return [dxdt, dydt, dzdt]

Fs = 100  
t_start = 0
t_end = 100
t = np.linspace(t_start, t_end, (t_end - t_start) * Fs)

init1 = [0, 0.1, 0]
#init2 = [0.1, 0.1, 0.1]
init2 = [init1[i] + 1e-15 for i in range(len(init1))]

sol1 = solve_ivp(chua_system, [t_start, t_end], init1, t_eval=t, method='DOP853',rtol=1e-6,atol=1e-9)
sol2 = solve_ivp(chua_system, [t_start, t_end], init2, t_eval=t, method='DOP853',rtol=1e-6,atol=1e-9)
x1, y1, z1 = sol1.y
x2, y2, z2 = sol2.y

fig = plt.figure()
ax = fig.add_subplot(projection='3d')
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
# ax.set_xlim([-50, 50])
# ax.set_ylim([-50, 50])
# ax.set_zlim([-50, 50])
ax.set_xlim([-2, 2])
ax.set_ylim([-1.5, 1.5])
ax.set_zlim([-10, 5])

line1, = ax.plot([], [], [], color='r', linewidth=0.8, label=f'Traiectorie 1: {init1}')
line2, = ax.plot([], [], [], color='b', linewidth=0.8, label=f'Traiectorie 2: {init2}')
point1, = ax.plot([], [], [], 'ro', markersize=4)
point2, = ax.plot([], [], [], 'bo', markersize=4)

time_text = ax.text2D(0.02, 0.95, '', transform=ax.transAxes)
ax.legend()

def update(frame):
    line1.set_data(x1[:frame], y1[:frame])
    line1.set_3d_properties(z1[:frame])

    line2.set_data(x2[:frame], y2[:frame])
    line2.set_3d_properties(z2[:frame])

    point1.set_data([x1[frame]], [y1[frame]])
    point1.set_3d_properties([z1[frame]])

    point2.set_data([x2[frame]], [y2[frame]])
    point2.set_3d_properties([z2[frame]])

    current_time = t[frame]
    time_text.set_text(f"Timp: {current_time:.2f} s")

    return line1, line2, point1, point2, time_text

a= FuncAnimation(
    fig,
    update,
    frames=range(0, len(t), 30),  
    interval=10,                   
    blit=False
)

plt.show()

