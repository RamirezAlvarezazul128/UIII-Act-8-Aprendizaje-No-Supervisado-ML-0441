import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os
## Ramirez Azul NC 0441
# Creamos la carpeta 'datos' si no existe
os.makedirs("datos", exist_ok=True)

# Datos de 12 asegurados de automóviles (Ejercicio No. 47)
datos_seguros_auto = {
    "Poliza_ID": [f"POL-{i:03d}" for i in range(1, 13)],
    "Edad_Conductor": [19, 21, 20, 22, 45, 50, 48, 52, 32, 35, 30, 34],
    "Siniestros_3_Anos": [3, 4, 3, 2, 0, 0, 0, 0, 1, 1, 1, 1],
    "Perfil_Riesgo": [
        "Alto Riesgo", "Juvenil", "Alto Riesgo", "Juvenil",
        "Conductor Seguro", "Bajo Riesgo", "Conductor Seguro", "Bajo Riesgo",
        "Estándar", "Moderado", "Estándar", "Moderado"
    ]
}

df = pd.DataFrame(datos_seguros_auto)
df.to_csv("datos/datos_seguros_auto.csv", index=False)

print("--- DATOS ORIGINALES DE ASEGURADOS ---")
print(df.head(6))

# Seleccionamos solo las variables numéricas para entrenar el modelo
X = df[["Edad_Conductor", "Siniestros_3_Anos"]]

# Estandarizamos los datos (Media = 0, Desviación estándar = 1)
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# Definimos 3 grupos (clusters) de asegurados
modelo_kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

# Entrenamos el modelo y asignamos cada póliza a un grupo
df["Segmento"] = modelo_kmeans.fit_predict(X_escalado)

print("\n--- ASEGURADOS AGRUPADOS POR EL MODELO ---")
print(df[["Poliza_ID", "Edad_Conductor", "Siniestros_3_Anos", "Segmento"]])

# Diccionario de recomendaciones de pólizas/beneficios por segmento detectado
catalogo_recomendaciones = {
    0: "Póliza Cobertura Amplia Estándar + Asistencia Vial 24/7",
    1: "Póliza con Deducible Ajustable + Telemetría (Monitoreo de Manejo Seguro)",
    2: "Descuento por Renovación sin Siniestros + Cobertura Cero Deducible"
}

# Mapeamos la recomendación según el segmento asignado
df["Plan_Recomendado"] = df["Segmento"].map(catalogo_recomendaciones)

print("\n--- SISTEMA DE RECOMENDACIÓN DE PÓLIZAS ACTIVO ---")
for _, fila in df.iterrows():
    print(f"Póliza {fila['Poliza_ID']} (Grupo {fila['Segmento']}) -> Recomendar: {fila['Plan_Recomendado']}")

# Visualización de los clústeres
plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df,
    x="Edad_Conductor",
    y="Siniestros_3_Anos",
    hue="Segmento",
    palette="viridis",
    s=150
)

# Agregamos el ID de cada póliza junto a su punto en el gráfico
for _, fila in df.iterrows():
    plt.text(
        fila["Edad_Conductor"] + 0.5,
        fila["Siniestros_3_Anos"] + 0.08,
        fila["Poliza_ID"],
        fontsize=9
    )

plt.title("Segmentación de Asegurados de Automóviles", fontsize=14)
plt.xlabel("Edad del Conductor (Años)", fontsize=11)
plt.ylabel("Siniestros en los últimos 3 años", fontsize=11)
plt.legend(title="Clúster Asignado")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()
print("Ramirez Azul NC 0441")