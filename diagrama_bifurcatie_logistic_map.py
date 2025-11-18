import matplotlib.pyplot as plt
import numpy as np

# Harta logistică: x=rx(1-x)
#Creare vector cu 10000 parametrii de stare alesi random
R = np.linspace(2.6,4,5000000)
X = [] 
Y = [] 
for r in R:
    X.append(r)
    x = np.random.random()
    #Ignorare 100 iterații din cauza timpului tranzitoriu
    for n in range(100): 
        x = r*x*(1-x)
    for n in range(100):
        x = r*x*(1-x)
    Y.append(x)
plt.figure()
plt.xlim(2.6,4)
plt.ylim(0,1)
plt.plot(X,Y, ls = " ", marker=",")
plt.xlabel("r")
plt.ylabel("x")
plt.show()
