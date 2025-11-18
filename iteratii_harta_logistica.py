import numpy as np
from matplotlib import pyplot as plt

# Definirea funcției hărții logistice
def logistic_map(x, r):
    return r * x * (1 - x)

# Initializare-condiții 
x_0 = 0.5
r=0.5
#r = 2
#r = 3.5
#r = 3.58
a = 0
b = 1
x = np.linspace(a, b)
# Numărul de iterații
iterations = 50
print(f"Începerea rezolvării ecuației logistice începând de la x_0 = {x_0}")
# Inițializăm valoarea curentă x_k
x_k = x_0
# Crearea graficului
plt.figure()
plt.title(f"Iterația pentru harta logistică cu r = {r} și x0 = {x_0}")

# Trasează funcția logistică (harta logistică) și bisectoarea
plt.plot(x, x, 'g', label='y = x')
plt.plot(x, logistic_map(x, r), 'r', label= 'x = r x (1 - x)' )

# Realizăm iterațiile și le afișăm pe grafic
for k in range(iterations):
    g_x_k = logistic_map(x_k,r)
    if k == 0:
        plt.plot([x_k, x_k], [0, g_x_k], 'b')     
    else :    
        plt.plot([x_k, x_k], [x_k, g_x_k], 'b')
    x_k_nou = logistic_map(x_k,r)
    # Trasare linie orizontală pentru a se conecta cu bisectoarea
    plt.plot([x_k, x_k_nou], [x_k_nou, x_k_nou], 'b')  # Linie orizontală de la f(x_k) la bisectoare
    # Actualizare x_k pentru următoarea iterație
    x_k = x_k_nou
    # Afișare valoarea x_k pentru fiecare iterație
    print(f"x_{k+1} = {x_k_nou}")
plt.xlim(0,1)
plt.ylim(0,1)
plt.legend()
plt.grid()
plt.show()