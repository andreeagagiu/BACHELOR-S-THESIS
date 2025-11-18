import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.spatial.distance import euclidean

# Parametrii sistemului Chua
alpha = 15.6
beta = 28
m0 = -8/7
m1 = -5/7

# Definirea sistemului Chua
def sistem_chua(t, vector):
    x, y, z = vector 

    # Functia neliniara f(x)
    f = m1 * x +  (m0 - m1) * (abs(x + 1) - abs(x - 1))/2

    # Ecuațiile diferențiale
    dx = alpha * (y - x - f)
    dy = x - y + z
    dz = -beta * y

    d_vector = [dx, dy, dz]
    return d_vector 

# Intervalul de timp pentru simulare
Fs = 100 # Frecvența de eșantionare
t_start = 0
t_end = 100
time_span = np.linspace(t_start, t_end, (t_end - t_start) * Fs)

# Definirea conditiilor initiale 
# Am ales ca diferenta dintre cele doua conditii sa fie foarte mica
# initial_condition1 = np.random.randn(3)
# initial_condition2 = initial_condition1 + 1e-15
# initial_condition1 = [0.7, 0, 0]
initial_condition1 = [0.0, 0.1, 0.0]
initial_condition2 = [initial_condition1[i] + 1e-15 for i in range(len(initial_condition1))]


print("Condiția inițială 1:", initial_condition1)
print("Condiția inițială 2:", initial_condition2)

#Rezolvarea sistemului cu metoda Runge-Kutta 
# sol1 = solve_ivp(sistem_chua, (t_start, t_end), initial_condition1, t_eval=time_span, method='RK45')
# sol2 = solve_ivp(sistem_chua, (t_start, t_end), initial_condition2, t_eval=time_span, method='RK45')

sol1 = solve_ivp(sistem_chua, [t_start, t_end], initial_condition1, t_eval=time_span, method='DOP853',rtol=1e-6,atol=1e-9)
sol2 = solve_ivp(sistem_chua, [t_start, t_end], initial_condition2, t_eval=time_span, method='DOP853',rtol=1e-6,atol=1e-9)

#Extragere soluțiile din obiectul returnat de functia solve_ivp
x1, y1, z1 = sol1.y
x2, y2, z2 = sol2.y

# # Plotarea atractorului Chua
# fig = plt.figure() 
# ax = fig.add_subplot(projection='3d') # adauga un subgrafic 3D in figura existenta
# ax.plot(x1, y1, z1,'o', color ='blue', label='Traiectoria 1', markersize=0.5)  
# ax.plot(x2, y2, z2, 'o', color='red', label='Traiectorie 2', markersize=0.5)
# #Denumirea axelor XYZ
# ax.set_xlabel("X")
# ax.set_ylabel("Y")
# ax.set_zlabel("Z")
# ax.legend()

# # Plotarea diferenței pe fiecare axă 
# plt.figure()
# plt.subplot(3, 1, 1)
# plt.xlim(0, 100)
# plt.plot(time_span, x1 - x2)
# plt.xlabel("Timp (s)")
# plt.ylabel("X1 - X2")
# plt.grid(True)

# plt.subplot(3, 1, 2)
# plt.xlim(0, 100)
# plt.plot(time_span, y1 - y2)
# plt.xlabel("Timp (s)")
# plt.ylabel("Y1 - Y2")
# plt.grid(True)

# plt.subplot(3, 1, 3)
# plt.xlim(0, 100)
# plt.plot(time_span, z1 - z2)
# plt.xlabel("Timp (s)")
# plt.ylabel("Z1 - Z2")
# plt.grid(True)
# plt.tight_layout()


# Calculul distanței dintre traiectorii pentru exponentul Lyapunov
delta = np.array([euclidean(sol1.y[:, i], sol2.y[:, i]) for i in range(len(time_span))])
print(delta.shape)
print(delta)

# Vectorul de timp
time_points = np.arange(len(delta)) * 0.01
print(time_points.shape)
print(time_points)

# # Plotarea rezultatelor
# plt.figure()
# plt.semilogy(time_points, delta)
# plt.xlim(0,100)
# plt.xlabel("Timp[s]")
# plt.ylabel("Distanța Log")
# plt.grid()
# plt.title("Exponentul Lyapunov")

# Regresia liniară pentru aflarea coeficientului Lyapunov
lyapunov_exponent, log_offset = np.polyfit(time_points[:4000], np.log(delta)[:4000], 1)
print(f'Lyapunov Exponent: {lyapunov_exponent:.4f}')

# plt.figure()
# plt.semilogy(time_points[:4000], delta[:4000])
# plt.plot(time_points[:4000],np.exp(log_offset + lyapunov_exponent * time_points[:4000]),label = f'Exponentul Lyapunov:{lyapunov_exponent:.4f}' )
# plt.xlim(0,40)
# plt.xlabel("Timp[s]")
# plt.ylabel("Distanța Log")
# plt.legend()
# plt.grid()

# # plt.show()

#########Plotare într-o singură fereastră
fig, axes = plt.subplots(2, 2, figsize=(12, 10))  # 2x2 grilă de subplot-uri

# Subplot 1: Atractorul Chua (3D)
ax3d = fig.add_subplot(2, 2, 1, projection='3d')
ax3d.plot(x1, y1, z1, 'o', color='blue', label=f'Traiectoria1:{initial_condition1})', markersize=0.5)
ax3d.legend(fontsize=6)


ax3d.plot(x2, y2, z2, 'o', color='red', label='Traiectoria2', markersize=0.5)
ax3d.set_xlabel("X")
ax3d.set_ylabel("Y")
ax3d.set_zlabel("Z")
ax3d.set_title("Atractorul Chua - condiții inițiale diferite")
ax3d.legend()

# Subplot 2: Diferențele pe axe
axes[0, 1].plot(time_span, x1 - x2, label="X1 - X2")
axes[0, 1].plot(time_span, y1 - y2, label="Y1 - Y2")
axes[0, 1].plot(time_span, z1 - z2, label="Z1 - Z2")
axes[0, 1].set_xlim(0, 100)
axes[0, 1].set_xlabel("Timp (s)")
axes[0, 1].set_ylabel("Diferențe")
axes[0, 1].set_title("Diferențele între traiectorii")
axes[0, 1].legend()
axes[0, 1].grid(True)

# Subplot 3: Distanța logaritmică (Lyapunov)
axes[1, 0].semilogy(time_points, delta)
axes[1, 0].set_xlim(0, 100)
axes[1, 0].set_xlabel("Timp[s]")
axes[1, 0].set_ylabel("Distanța Log")
axes[1, 0].set_title("Coeficientul Lyapunov")
axes[1, 0].grid()

# Subplot 4: Exponențialul ajustat (Lyapunov Fit)
axes[1, 1].semilogy(time_points[:4000], delta[:4000])
axes[1, 1].plot(time_points[:4000], np.exp(log_offset + lyapunov_exponent * time_points[:4000]), label = f' Coeficientul Lyapunov {lyapunov_exponent:.4f}' )
axes[1, 1].set_xlim(0, 40)
axes[1, 1].set_xlabel("Timp[s]")
axes[1, 1].set_ylabel("Distanța Log")
axes[1, 1].legend()
axes[1, 1].grid()

plt.tight_layout()
plt.show()