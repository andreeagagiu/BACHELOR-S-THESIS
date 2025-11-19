import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, chi2
# from test_independenta_2006 import test_2006

def test_2016(X, Y):
    N = len(X)
    
    #Testul Spearman
    #Funcțiaiile de distribuție cumulative CDF
    X_sorted = np.sort(X) # se sortează vectorii X și Y în ordine crescătoare
    Y_sorted = np.sort(Y)
    ix = np.argsort(X)
    iy = np.argsort(Y)
    # Creează o secvență de N numere uniform distribuite între 1/N și 1 (valorile de pe axa verticală pentru CDF)
    Fex = np.linspace(1 / N, 1, N)
    Fey = np.linspace(1 / N, 1, N)
    #Plotare CDF pentru X și Y
    plt.figure()
    plt.step(X_sorted, Fex, label='F_X', where='post', marker='o',zorder=3,linewidth=0.6)
    plt.step(Y_sorted, Fey, label='F_Y', where='post', marker='s',zorder=3,linewidth=0.6)
    plt.xlim(min(X_sorted.min(), Y_sorted.min()), max(X_sorted.max(), Y_sorted.max()))
    plt.ylim(0, 1)
    plt.xlabel('X,Y')
    plt.ylabel('CDF')
    plt.grid(True, linestyle=':',zorder=1)
    plt.legend()

    # X' și Y' sunt versiuni normalizate ale X și Y, fiecare mapată la o probabilitate uniformă pentru a evita valori de margine
    # X_prime = np.zeros_like(X)
    # Y_prime = np.zeros_like(Y)
    # X_prime[np.argsort(X)] = Fex - 1 / (2 * N)
    # Y_prime[np.argsort(Y)] = Fey - 1 / (2 * N)
    X_prime = np.empty_like(X)
    Y_prime = np.empty_like(Y)
    X_prime[ix] = Fex - 1 / (2 * N)
    Y_prime[iy] = Fey - 1 / (2 * N)
    # Tratamente pentru margini în transformarea Gauss
    X_prime = np.clip(X_prime, 1e-10, 1 - 1e-10)
    Y_prime = np.clip(Y_prime, 1e-10, 1 - 1e-10)
    # Se transformă în valori standard normale pentru calculul corelației Spearman
    U = norm.ppf(X_prime)
    V = norm.ppf(Y_prime)

    rho = np.sum((U - np.mean(U)) * (V - np.mean(V))) / np.sqrt(np.sum((U - np.mean(U))**2) * np.sum((V - np.mean(V))**2))
    t = np.sqrt(rho**2 / (1 - rho**2) * (N - 2))
    # t = rho * np.sqrt((N - 2) / (1 - rho**2))

    print(f"Coeficientul de corelație Spearman este: {rho:.4f}")
    print(f"Statistica t asociată testului Spearman este: {t:.4f}")

    t_alpha_2 = 1.96 #prag critic pentru testul t la 95% 
    if abs(t) < t_alpha_2:
        print("The simple 2006 independence test could pass and we need to evaluate visually the U-V plot")
        plt.figure()
        plt.scatter(U, V, s=8, marker='o', zorder=3)
        plt.xlabel('U')
        plt.ylabel('V')
        plt.grid(True, linestyle=':', zorder=1)
        # plt.title('Scatter U-V')
        rezultat_test_2006 = 1
    else:
        print("The simple 2006 independence test fails and X and Y are dependent")
        plt.figure()
        plt.scatter(U, V, s=8, marker='o', zorder=3)
        plt.xlabel('U')
        plt.ylabel('V')
        plt.grid(True, linestyle=':', linewidth=0.5, alpha=0.5,  zorder=1)
        # plt.title('Scatter U-V')
        return U, V, 0, t, t_alpha_2, np.nan, np.nan, np.nan

    # Testul Chi-patrat spațial
    nr_circles = 6 # numărul de cercuri concentrice
    nr_sectors = 8 # numărul de sectoare radiale
    M = nr_circles * nr_sectors # numărul total de celule
    # Calculul razelor cercurilor astfel încât fiecare să aibă aceeași probabilitate într-o distribuție normală
    prob_disks = np.linspace(0, 1, nr_circles + 1)# limitele dintre cercuri de probabilitate egală
    prob_disks[-1] = 1 - 1e-10  # evită exact 1
    Rk = np.sqrt(-2 * np.log(1 - prob_disks)) # transformare din probabilitate în rază
    Rk[-1] = 5 # forțăm raza maximă să fie 5 (limita)
    # Conversia coordonatelor (U, V) în coordonate polare: unghi (theta) și distanță radială (r)
    theta_sectors = np.linspace(-np.pi, np.pi, nr_sectors + 1)# granițele sectoarelor unghiulare
    theta= np.arctan2(V, U)# unghiul fiecărui punct
    r = np.sqrt(U**2 + V**2)# distanța fiecărui punct față de origine

    # Construirea histogramei spațiale: se numără punctele din fiecare celulă
    Mk = np.zeros((nr_circles, nr_sectors))
    for i in range(len(theta)):
        for j in range(nr_circles):
            for k in range(nr_sectors):
                if theta_sectors[k] <= theta[i] < theta_sectors[k + 1] and Rk[j] <= r[i] < Rk[j + 1]:
                    Mk[j, k] += 1

    Mk = Mk.flatten() # matricea 2D în vector 1D
    # Setarea probabilităților teoretice (toate egale dacă datele sunt distribuite normal)
    Pk = np.ones(M) / M

    #Se calculează statistica Chi-pătrat – cât de mult diferă distribuția observată de cea teoretică
    z = np.sum((Mk - N * Pk)**2 / (N * Pk))
    # Calculul pragului critic z_alpha pentru distribuția Chi-pătrat (nivel de semnificație alpha = 0.05)
    alpha = 0.05
    degrees_chi_square = M - 1
    z_alpha = chi2.ppf(1 - alpha, degrees_chi_square)# cuantila superioară pentru 95% în distribuția Chi-pătrat

    rezultat_test_2016 = int(z < z_alpha)
    if rezultat_test_2016:
        print("The Chi-square 2016 complex independence test passes")
    else:
        print("The Chi-square 2016 complex independence test fails")
    
    # # Afișare grafică a zonelor spațiale
    # plt.figure()
    # plt.scatter(U, V, s=8, marker='o', zorder=3)
    # plt.title('Împărțirea spațiului în clase')
    # plt.xlabel('U')
    # plt.ylabel('V')
    # plt.axis('equal')
    # plt.grid(True, linestyle=':', linewidth=0.5, alpha=0.5, zorder=1)
    # # Desenare cercuri concentrice
    # radii = Rk[:-1] # toate razele în afară de ultima (care e 5)
    # angles = np.linspace(0, 2 * np.pi, 300)# un cerc complet
    # for r in radii:
    #     plt.plot(r * np.cos(angles), r * np.sin(angles), 'r--', linewidth=1, zorder=3)

    # # Desenare sectoare radiale
    # for ang in theta_sectors:
    #     plt.plot([0, 5 * np.cos(ang)], [0, 5 * np.sin(ang)], 'k--', linewidth=1, zorder=3)


    return U, V, rezultat_test_2006, t, t_alpha_2, rezultat_test_2016, z, z_alpha




