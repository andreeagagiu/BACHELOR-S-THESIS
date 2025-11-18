import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

def test_2006(X, Y):
    N = len(X)

    # Sortare si obtinere CDF
    X_sorted = np.sort(X)
    Y_sorted = np.sort(Y)
    Fex = np.linspace(1/N, 1, N)
    Fey = np.linspace(1/N, 1, N)

    plt.figure()
    plt.step(X_sorted, Fex, where='post', label='F_X')
    plt.step(Y_sorted, Fey, where='post', label='F_Y')
    plt.title('CDF 2006')
    plt.xlabel('x/y')
    plt.ylabel('CDF')
    plt.grid(True)
    plt.legend()

    # X', Y' fara valori extreme
    X_prime = np.empty(N)
    Y_prime = np.empty(N)
    X_prime[np.argsort(X)] = Fex - 1 / (2 * N)
    Y_prime[np.argsort(Y)] = Fey - 1 / (2 * N)

    # Transformare in U, V
    U = norm.ppf(X_prime)
    V = norm.ppf(Y_prime)

    # Coeficient Spearman
    rho = np.corrcoef(U, V)[0, 1]
    t = np.sqrt((rho ** 2) / (1 - rho ** 2) * (N - 2))

    print(f"Coeficientul de corelație Spearman 2006 este: {rho:.4f}")
    print(f"Statistica t 2006 este: {t:.4f}")

    t_alpha_2 = 1.96
    plt.figure()
    plt.scatter(U, V, s=5)
    plt.xlabel('U')
    plt.ylabel('V')
    plt.title('Scatter U-V 2006')
    plt.grid(True)

    if abs(t) < t_alpha_2:
        print("The test could pass and we need to evaluate visually the U-V plot")
    else:
        print("The test fails and X and Y are dependent")

    return U, V, rho, t