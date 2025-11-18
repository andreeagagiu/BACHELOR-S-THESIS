import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.stats import norm
from test_independenta_2016 import test_2016
from scipy.io import loadmat
import h5py

# Inițializare parametri sistem Chua
alpha = 15.6
beta = 28
m0 = -8/7
m1 = -5/7

# Fs = 100
Fs=1
T_start = 0
T_end = 100
# T_end = 5000
time_span = np.linspace(T_start, T_end, int((T_end - T_start) * Fs))

# # Monte Carlo - condiții inițiale
# N = 10000
# # initial_conditions = np.random.randn(N, 3) #Nu
# # initial_conditions = np.random.randn(N, 3) * 0.1 #Da
# # initial_conditions = np.random.randn(N, 3) * 0.2 #Nu
# # initial_conditions = np.random.rand(N, 3) #Nu
# # initial_conditions = np.random.rand(N, 3)*0.1 #Da
# # initial_conditions = np.random.rand(N, 3)*0.2 #Da
# # initial_conditions = np.random.rand(N, 3)*0.3 #Da
# # initial_conditions = np.random.rand(N, 3)*0.4 #Da
# # initial_conditions = np.random.rand(N, 3)*0.5 #Da
# # initial_conditions = np.random.rand(N, 3)*0.6 #Nu

# #Sistem Chua
# def f_nonlinear(x):
#     return m1 * x + (m0 - m1) * (np.abs(x + 1) - np.abs(x - 1)) / 2

# def chua_system(t, a):
#     x, y, z = a
#     dx = alpha * (y - x - f_nonlinear(x))
#     dy = x - y + z
#     dz = -beta * y
#     return [dx, dy, dz]

# results = np.zeros((len(time_span), 3, N))

# for i in range(N):
#     print(f'Progresul este de {i / N * 100:.2f}% din condițiile inițiale')
#     sol = solve_ivp(chua_system, [T_start, T_end], initial_conditions[i], t_eval=time_span, method='DOP853',rtol=1e-6,atol=1e-9)
#     results[:, :, i] = sol.y.T
   
##Salvare date
# np.savez_compressed("Chua_t_0_100s_Fs_1Hz_10000_conditii_randn.npz", results=results, Fs=Fs, time_span=time_span) #NU
# np.savez_compressed("Chua_t_0_100s_Fs_1Hz_10000_conditii_randn0.1.npz", results=results, Fs=Fs, time_span=time_span) #42s
# np.savez_compressed("Chua_t_0_100s_Fs_1Hz_10000_conditii_randn0.2.npz", results=results, Fs=Fs, time_span=time_span) #NU
# np.savez_compressed("Chua_t_0_100s_Fs_1Hz_10000_conditii_rand.npz", results=results, Fs=Fs, time_span=time_span) #NU
# np.savez_compressed("Chua_t_0_100s_Fs_1Hz_10000_conditii_rand0.1.npz", results=results, Fs=Fs, time_span=time_span) #48s
# np.savez_compressed("Chua_t_0_100s_Fs_1Hz_10000_conditii_rand0.2.npz", results=results, Fs=Fs, time_span=time_span)##43s
# np.savez_compressed("Chua_t_0_100s_Fs_1Hz_10000_conditii_rand0.3.npz", results=results, Fs=Fs, time_span=time_span)#44s
#np.savez_compressed("Chua_t_0_100s_Fs_1Hz_10000_conditii_rand0.4.npz", results=results, Fs=Fs, time_span=time_span)#49s
#np.savez_compressed("Chua_t_0_100s_Fs_1Hz_10000_conditii_rand0.5.npz", results=results, Fs=Fs, time_span=time_span)#43s
# np.savez_compressed("Chua_t_0_100s_Fs_1Hz_10000_conditii_rand0.6.npz", results=results, Fs=Fs, time_span=time_span)#NU

# Încărcare date
data = np.load("Chua_t_0_100s_Fs_1Hz_10000_conditii_rand0.1.npz")

results = data['results']
Fs = int(data['Fs'])
time_span = data['time_span']

# # ####################################
# # # # Încarcă fișierul .mat salvat din Matlab
# with h5py.File('Chua_t_0_5000s_Fs_1Hz_10000_conditii.mat', 'r') as f: #randn
# # # with h5py.File('Chua_t_0_5000s_Fs_1Hz_10000_conditii_1.mat', 'r') as f: #randn*0.1
# # # with h5py.File('Chua_t_0_5000s_Fs_1Hz_10000_conditii_1_2.mat', 'r') as f: randn*0.2
# # # with h5py.File('Chua_t_0_5000s_Fs_1Hz_10000_conditii_3.mat', 'r') as f: #rand
# # # with h5py.File('Chua_t_0_5000s_Fs_1Hz_10000_conditii_4.mat', 'r') as f: #rand*0.1
# # # with h5py.File('Chua_t_0_5000s_Fs_1Hz_10000_conditii_5.mat', 'r') as f: #rand*0.2
# # # with h5py.File('Chua_t_0_5000s_Fs_1Hz_10000_conditii_6.mat', 'r') as f: #rand*0.3
# # # with h5py.File('Chua_t_0_5000s_Fs_1Hz_10000_conditii_7.mat', 'r') as f: #rand*0.4
# # # with h5py.File('Chua_t_0_5000s_Fs_1Hz_10000_conditii_8.mat', 'r') as f: #rand*0.5
# # # with h5py.File('Chua_t_0_5000s_Fs_1Hz_10000_conditii_9.mat', 'r') as f: #rand*0.6
# #     # Lista variabilelor
# #     # print("Variabile în fișierul .mat:", list(f.keys()))
    
#     # Extrage datele
#     a_matlab = np.array(f['a'])
#     a_matlab = np.transpose(a_matlab, (2, 1, 0))  # (timp, variabilă, condiție inițială)

# # Selectează datele
# results = a_matlab
# plot_condition = 100
# time_plot = np.arange(int(len(time_span) / 10), len(time_span))
# ######################################################


# Afișare traiectorie 3D pentru o condiție aleasă
plot_condition = 100
time_plot = np.arange(int(len(time_span) / 10), len(time_span))
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.plot(
    results[time_plot, 0, plot_condition],
    results[time_plot, 1, plot_condition],
    results[time_plot, 2, plot_condition],
    '.b', markersize=1
)
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('Traiectorie în spațiul 3D')
plt.grid(True)
# plt.show()

# Evaluare timp tranzitoriu
#Fs=100
# n = [1, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400]
# n = [1500, 1600, 1700, 1800, 1900, 2000, 2100, 2200, 2300, 2400, 2500, 2600, 2700, 2800, 2900]
# n = [3000, 3100, 3200, 3300, 3400, 3500, 3600, 3700, 3800, 3900, 4000, 4100, 4200, 4300, 4400]
# n = [4500, 4600, 4700, 4800, 4900, 5000, 5100, 5200, 5300, 5400, 5500, 5600, 5700, 5800, 5900]
#Fs=1
# n = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
# n = [15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29]
# n = [30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44]

# n = [31, 41, 51, 61, 71, 81, 91, 1001, 2001]
n = [0, 2, 5, 10, 15, 20, 30, 35, 40]


plt.figure(figsize=(12, 10))
for i in range(len(n)):
    x_vals = results[n[i], 0, :] # toate valorile x la timpul n[i]
    # y_vals = results[n[i], 1, :] # toate valorile y la timpul n[i]
    # z_vals = results[n[i], 2, :] # toate valorile z la timpul n[i]
    
    #Normalizare manuală
    f, c = np.histogram(x_vals, bins=100, density=False)  # scoatem normalizarea
    # f, c = np.histogram(y_vals, bins=100, density=False)
    # f, c = np.histogram(z_vals, bins=100, density=False)
    f = f / np.sum(f)
    c_centers = [(c[i] + c[i+1]) / 2 for i in range(len(c)-1)] 

    plt.subplot(3, 3, i + 1)
    plt.bar(c_centers, f, width=(c[1] - c[0]), edgecolor='black', zorder=3)
    # plt.grid(True, linestyle=':', linewidth=0.5, alpha=0.5,  zorder=1)
    plt.grid(True, linestyle=':', zorder=1)
    plt.xlim(c[0], c[-1])
    plt.xlabel('X', fontsize=12)
    # plt.xlabel('Y', fontsize=12)    
    # plt.xlabel('Z', fontsize=12)
    plt.ylabel(f'{int((n[i])/Fs)} s', fontsize=12)
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)

plt.tight_layout()

# Testul de independență
k1 = round(50 * Fs)
d = round(50* Fs)

X1 = results[k1, 0, :].flatten()
X2 = results[k1, 1, :].flatten()
X3 = results[k1, 2, :].flatten()
X = np.concatenate([X1, X2, X3])

Y1 = results[k1 + d, 0, :].flatten()
Y2 = results[k1 + d, 1, :].flatten()
Y3 = results[k1 + d, 2, :].flatten()
Y = np.concatenate([Y1, Y2, Y3])

print(f'Dispersie X1: {np.std(X1):.4f}')
print(f'Dispersie X2: {np.std(X2):.4f}')
print(f'Dispersie X3: {np.std(X3):.4f}')
print(f'Dispersie Y1: {np.std(Y1):.4f}')
print(f'Dispersie Y2: {np.std(Y2):.4f}')
print(f'Dispersie Y3: {np.std(Y3):.4f}')

# Apelare funcții
U1, V1, rez_2006_1, t1, t_alpha_1, rez_2016_1, z1, z_alpha1 = test_2016(X1, Y1)
U2, V2, rez_2006_2, t2, t_alpha_2, rez_2016_2, z2, z_alpha2 = test_2016(X2, Y2)
U3, V3, rez_2006_3, t3, t_alpha_3, rez_2016_3, z3, z_alpha3 = test_2016(X3, Y3)

if rez_2006_1 and rez_2006_2 and rez_2006_3:
    print("The simple 2006 independence test could pass for X, Y and Z and U-V plots need to be evaluated")
    if rez_2016_1 and rez_2016_2 and rez_2016_3:
        print("The complex 2016 Chi-square independence test passes for X, Y and Z")
else:
    print("The simple 2006 independence test fails for X, Y and Z")

plt.show()
