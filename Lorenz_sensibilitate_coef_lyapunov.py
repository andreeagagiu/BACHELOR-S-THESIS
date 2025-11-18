import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.spatial.distance import euclidean

# Parametrii sistemului Lorenz
sigma = 10
beta = 8/3
rho = 28
# Intervalul de timp pentru rezolvare
Fs = 100 # frecvența de eșantionare
t_start = 0
t_end = 100
time_span = np.linspace(t_start, t_end, (t_end - t_start) * Fs) 
# Condițiile inițiale
# initial_condition1 = np.random.randn(3)
# initial_condition2 = initial_condition1 + 10**-15
initial_condition1 =[-2.32561194 ,-1.69521218 , 0.64411377]
#initial_condition1 =[0.0, 1.0, 1.0]
initial_condition2 = [initial_condition1[i] + 1e-15 for i in range(len(initial_condition1))]
# Definirea sistemului Lorenz
def lorenz(t,vector):
    x, y, z = vector
    dx = sigma*(y-x)
    dy = x*(rho-z) - y
    dz = x*y - beta*z
    d_vector = [dx, dy, dz]
    return d_vector
print("Condiția inițială 1:", initial_condition1)
print("Condiția inițială 2:", initial_condition2)
# Rezolvarea ecuațiilor diferențiale 
sol1 = solve_ivp(lorenz, [t_start, t_end], initial_condition1, t_eval=time_span, method='DOP853',rtol=1e-6,atol=1e-9)
sol2 = solve_ivp(lorenz, [t_start, t_end], initial_condition2, t_eval=time_span, method='DOP853',rtol=1e-6,atol=1e-9)
x1, y1, z1 = sol1.y
x2, y2, z2 = sol2.y
# Plotarea atractorului Lorenz
fig = plt.figure() # creaza o noua figura pentru grafic
ax = fig.add_subplot(projection='3d') # adauga un subgrafic 3D in figura existenta
ax.plot(x1, y1, z1,'o', color ='blue', label='Traiectoria 1', markersize=0.5)  
ax.plot(x2, y2, z2, 'o', color='red', label='Traiectorie 2', markersize=0.5)
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
ax.set_title("Atractorul Lorenz - condiții inițiale diferite")
ax.legend()

# Plotarea diferenței pe axe
plt.figure()
plt.subplot(3, 1, 1)
plt.xlim(0, 100)
plt.plot(time_span, x1 - x2)
plt.xlabel("Timp (s)")
plt.ylabel("X1-X2")
plt.grid(True)

plt.subplot(3, 1, 2)
plt.xlim(0, 100)
plt.plot(time_span, y1 - y2)
plt.xlabel("Timp (s)")
plt.ylabel("Y1-Y2")
plt.grid(True)

plt.subplot(3, 1, 3)
plt.xlim(0, 100)
plt.plot(time_span, z1 - z2)
plt.xlabel("Timp (s)")
plt.ylabel("Z1-Z2")
plt.grid(True)
plt.tight_layout()

# Calculul distanței între traiectorii pentru exponentul Lyapunov
delta = np.array([euclidean(sol1.y[:, i], sol2.y[:, i]) for i in range(len(time_span))])
print(delta.shape)
print("delta", delta)

# Vectorul de timp
time_points = np.arange(len(delta)) * 0.01 
print(time_points.shape)
print("time_points", time_points)

#Regresia lineară pentru aflarea exponentului Lyapunov
lyapunov_exponent, log_offset = np.polyfit(time_points[1000:4000], np.log(delta)[1000:4000], 1)
print(f'Lyapunov Exponent: {lyapunov_exponent:.4f}')

plt.figure()
plt.semilogy(time_points, delta)
plt.xlim(0, 100)
plt.xlabel("Timp[s]")
plt.ylabel("Distanța Log")
plt.title("Lyapunov Exponent")
plt.grid()

plt.figure()
plt.semilogy(time_points[:5000], delta[:5000])
plt.plot(time_points[1000:5000], np.exp(log_offset + lyapunov_exponent * time_points[1000:5000]), label = f'Lyapunov Exponent: {lyapunov_exponent:.4f}' )
plt.xlim(0, 50)
plt.xlabel("Timp[s]")
plt.ylabel("Distanța Log")
plt.legend()
plt.grid()
plt.show()

