import numpy as np
import matplotlib
matplotlib.use('Agg')  # Sin crashes
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

print("🚀 Día 15: Atenas vs Democracia")

# Dataset súper ligero
X, y = make_classification(n_samples=100, n_features=6, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Democracia (todas votan)
rf_demo = RandomForestClassifier(n_estimators=15, random_state=42)
rf_demo.fit(X_train, y_train)
demo_acc = accuracy_score(y_test, rf_demo.predict(X_test))
print(f"🇬🇷 Democracia (6 features): {demo_acc:.0%}")

# Atenas (top 3 automáticas)
top3 = np.argsort(rf_demo.feature_importances_)[-3:]
rf_atenas = RandomForestClassifier(n_estimators=15, random_state=42)
rf_atenas.fit(X_train[:, top3], y_train)
atenas_acc = accuracy_score(y_test, rf_atenas.predict(X_test[:, top3]))
print(f"🏛️ Atenas (3 features): {atenas_acc:.0%}")

# Gráfico
plt.figure(figsize=(7,4))
plt.bar(['Democracia\n(6 feats)', 'Atenas\n(3 feats)'], [demo_acc, atenas_acc])
plt.ylabel('Accuracy')
plt.title('Día 15: Feature Selection')
plt.savefig('dia15.png', dpi=150)
plt.close()

ganador = "ATENAS 🏛️" if atenas_acc >= demo_acc else "DEMOCRACIA 🇬🇷"
print(f"\n🏆 GANADOR: {ganador}")
print("✅ dia15.png CREADO en carpeta ml-dia15")
print("🎉 DÍA 15 COMPLETADO - ¡GitHub listo!")
