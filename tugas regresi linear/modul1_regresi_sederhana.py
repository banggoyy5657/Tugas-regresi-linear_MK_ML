import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Membuat data sembarang
penjualan = np.array([6, 5, 5, 4, 4, 3, 2, 2, 2, 1])
harga = np.array([16000, 18000, 27000, 34000, 50000, 68000, 65000, 81000, 85000, 90000])

# Print data
print("Data Penjualan:", penjualan)
print("Data Harga:", harga)

# Visualisasi data awal
plt.scatter(penjualan, harga)
plt.title("Grafik data penjualan dan harga")
plt.xlabel("Penjualan")
plt.ylabel("Harga")
plt.show()

# Membuat model regresi
penjualan_reshape = penjualan.reshape(-1, 1)
linreg = LinearRegression()
linreg.fit(penjualan_reshape, harga)

# Menampilkan parameter model
print("Koefisien:", linreg.coef_[0])
print("Intercept:", linreg.intercept_)

# Visualisasi hasil regresi
plt.scatter(penjualan, harga, color='red')
plt.plot(penjualan, linreg.predict(penjualan_reshape))
plt.title("Visualisasi model regresi data penjualan dan harga")
plt.xlabel("Penjualan")
plt.ylabel("Harga")
plt.show()