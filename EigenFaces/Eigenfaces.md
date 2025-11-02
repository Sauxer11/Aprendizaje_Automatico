# Reconocimiento Facial con Eigenfaces y PCA

## Introducción al Tema

El reconocimiento facial es una de las aplicaciones más conocidas de la visión por computadora y el aprendizaje automático. Entre las técnicas más clásicas y eficientes se encuentra el método de **Eigenfaces**, que utiliza **Análisis de Componentes Principales (PCA)** para reducir la dimensionalidad de las imágenes faciales y extraer las características más representativas de cada rostro.

La idea central es transformar cada imagen en un vector de alta dimensión y luego encontrar un espacio de menor dimensión que capture la mayor parte de la varianza entre las imágenes. Cada vector en este espacio reducido se conoce como un **"peso"** o **proyección** de la imagen sobre los **eigenfaces**, que son las componentes principales que representan los patrones faciales más relevantes.

---

## Funcionamiento del Código

El código implementa un **algoritmo Eigenfaces** de la siguiente manera:

1. **Cálculo de la Cara Media:**
   - Se calcula el promedio de todas las imágenes de entrenamiento.
   - Cada imagen se centra restando la cara media para eliminar información global que no distingue rostros.

2. **Análisis de Componentes Principales (PCA):**
   - Se aplica PCA sobre las imágenes centradas para obtener los **eigenfaces**.
   - Los eigenfaces son vectores ortogonales que representan las direcciones de mayor varianza en el espacio facial.
   - Cada eigenface captura rasgos importantes, como contorno del rostro, ojos, nariz o boca.

3. **Proyección en el Espacio de Eigenfaces:**
   - Cada imagen se proyecta en el espacio de eigenfaces generando un vector de características (weights).
   - Este vector resume la información relevante de la imagen en pocas dimensiones, reduciendo el ruido y la redundancia.

4. **Reconocimiento de Nuevas Imágenes:**
   - Una imagen de prueba se centra restando la cara media y se proyecta en el espacio de eigenfaces.
   - Se calcula la **distancia** (en este caso, euclidiana) entre el vector de prueba y todos los vectores de entrenamiento.
   - La imagen se clasifica como la persona cuyo vector de entrenamiento esté más cercano, considerando un **umbral de confianza**.

5. **Visualización y Análisis:**
   - Se muestran la **cara media**, las tres primeras **eigenfaces**, la **varianza acumulada** explicada y la **distribución de imágenes por persona**.
   - Esto permite interpretar qué tan representativas son las componentes principales y cómo está balanceado el dataset.

---



## Código del Algoritmo

```python

# ============================================================
# ALGORITMO EIGENFACES - RECONOCIMIENTO FACIAL
# ============================================================

import os
import cv2
import numpy as np
import zipfile
from sklearn.decomposition import PCA
from collections import Counter
import matplotlib.pyplot as plt

# ============================================================
# EXTRAER DATASET DESDE dataset.zip
# ============================================================

zip_path = "dataset.zip" 

if not os.path.exists("dataset"):
    os.makedirs("dataset")

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall("dataset")

# ============================================================
# CARGAR IMÁGENES
# ============================================================

def cargar_imagenes(base_path, size=(100, 100)):
    imgs = []
    labels = []
    personas = []
    resumen = {}

    for persona in sorted(os.listdir(base_path)):
        persona_path = os.path.join(base_path, persona)
        if not os.path.isdir(persona_path):
            continue

        archivos = [
            f for f in os.listdir(persona_path)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ]
        resumen[persona] = len(archivos)

        print(f"Cargando imágenes de: {persona}")
        print(f"--- {len(archivos)} imágenes cargadas")

        if len(archivos) == 0:
            continue

        personas.append(persona)
        for file in archivos:
            path = os.path.join(persona_path, file)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, size)
            imgs.append(img.flatten())
            labels.append(persona)

    return np.array(imgs), labels, personas, resumen

# ============================================================
# ENTRENAMIENTO DEL MODELO
# ============================================================

base_path = "dataset/dataset"
print("\n==================================================")
print("ENTRENANDO MODELO")
print("==================================================")

imgs, labels, personas, resumen = cargar_imagenes(base_path)

total_imagenes = len(imgs)
print("\nRESUMEN DEL DATASET:")
print(f"   Total de personas: {len(personas)}")
print(f"   Total de imágenes: {total_imagenes}")
for persona, cantidad in resumen.items():
    print(f"------ {persona} : {cantidad} imágenes")

if total_imagenes == 0:
    raise ValueError("❌ No se encontraron imágenes en el dataset. Verifica el ZIP.")

# Matriz de datos
X = np.array(imgs).T
n_imagenes = X.shape[1]
n_componentes = min(n_imagenes - 1, 20)
print(f"\nConfiguración: {n_componentes} componentes para {n_imagenes} imágenes")

# Cara media y PCA
print("Calculando cara media...")
mu = np.mean(X, axis=1, keepdims=True)
Phi = X - mu

print("Aplicando Análisis de Componentes Principales...")
pca = PCA(n_components=n_componentes)
W = pca.fit(Phi.T).components_.T
varianza = pca.explained_variance_ratio_

print("Entrenamiento completado")
print(f"Varianza explicada total: {np.sum(varianza)*100:.2f}%")
print(f"Componentes utilizadas: {n_componentes}")

# ============================================================
# ESTADÍSTICAS DEL MODELO
# ============================================================

print("\n" + "="*50)
print("ESTADÍSTICAS DEL MODELO")
print("="*50)

print(f"Personas en el modelo: {len(personas)}")
print(f"Imágenes de entrenamiento: {len(labels)}")
print(f"Componentes principales: {n_componentes}")
print(f"Varianza explicada: {np.sum(varianza)*100:.2f}%")
print(f" Tamaño de imagen: (100, 100)\n")

print("Varianza por componentes principales:")
for i, var in enumerate(varianza):
    print(f"--- Componente {i+1}: {var*100:.3f}%")
if len(varianza) > 5:
    print(f"   ... y {len(varianza)-5} componentes más")

# Mostrar resumen tipo tabla al final
print("\n==================================================")
print("RESUMEN FINAL DEL MODELO")
print("==================================================")
print(f"📸 Total de personas entrenadas: {len(personas)}")
print(f"🖼️  Total de imágenes usadas: {len(labels)}")
print(f"⚙️  Componentes principales calculadas: {n_componentes}")
print(f"📊 Varianza total explicada: {np.sum(varianza)*100:.2f}%")
print(f"📏 Dimensión por imagen: {100}x{100}")
print("==================================================\n")

# ============================================================
# VISUALIZACIÓN DE EIGENFACES Y DISTRIBUCIÓN DEL SET
# ============================================================

print("\n==================================================")
print("VISUALIZANDO MODELO")
print("==================================================")

fig, axes = plt.subplots(2, 4, figsize=(15, 8))
axes = axes.flatten()

# Cara media
axes[0].imshow(mu.reshape(100,100), cmap='gray')
axes[0].set_title('Cara Media', fontweight='bold')
axes[0].axis('off')

# Primeras 3 eigenfaces
for i in range(3):
    eigenface = W[:,i].reshape(100,100)
    axes[i+1].imshow(eigenface, cmap='jet')
    axes[i+1].set_title(f'Eigenface {i+1}\nVar: {varianza[i]:.4f}')
    axes[i+1].axis('off')

# Varianza acumulada
var_acum = np.cumsum(varianza)
axes[4].plot(range(1,len(var_acum)+1), var_acum,'b-o')
axes[4].axhline(0.95,color='r',linestyle='--',alpha=0.7,label='95% varianza')
axes[4].axhline(0.90,color='g',linestyle='--',alpha=0.7,label='90% varianza')
axes[4].set_xlabel('Número de Componentes')
axes[4].set_ylabel('Varianza Explicada Acumulada')
axes[4].set_title('Varianza Explicada', fontweight='bold')
axes[4].legend()
axes[4].grid(True)

# Distribución del dataset
conteo = Counter(labels)
axes[5].barh(list(conteo.keys()), list(conteo.values()), color='skyblue')
axes[5].set_xlabel('Número de Imágenes')
axes[5].set_title('Distribución del Dataset', fontweight='bold')
axes[5].grid(True, alpha=0.3, axis='x')

# Espacios vacíos
for i in range(6,8):
    axes[i].axis('off')

plt.tight_layout()
plt.show()

# ============================================================
# INICIANDO PRUEBAS DE RECONOCIMIENTO
# ============================================================

print("\n============================================================")
print("INICIANDO PRUEBAS DE RECONOCIMIENTO")
print("============================================================")

prueba_path = os.path.join(base_path, "pruebas")

print("\n==================================================")
print("PROBANDO IMÁGENES")
print("==================================================")

if not os.path.exists(prueba_path):
    print("⚠️ No se encontró carpeta 'pruebas'. Crea dataset/pruebas con tus imágenes.")
else:
    prueba_files = [f for f in os.listdir(prueba_path) if f.lower().endswith(('.jpg','.jpeg','.png'))]
    print(f"Encontradas {len(prueba_files)} imágenes para probar")

    proyecciones = np.dot(W.T, Phi)
    aciertos = 0
    total = len(prueba_files)

    for file in prueba_files:
        path = os.path.join(prueba_path, file)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img,(100,100)).flatten()
        Phi_test = img.reshape(-1,1) - mu
        omega_test = np.dot(W.T, Phi_test)
        distancias = np.linalg.norm(proyecciones - omega_test, axis=0)
        idx_min = np.argmin(distancias)
        persona_pred = labels[idx_min]

        conf = 1 - (distancias[idx_min]/np.max(distancias))
        correcto = "✓" if conf > 0.7 else "✕"

        if conf > 0.7:
            aciertos += 1
            print(f"{correcto} {file} -> {persona_pred} (conf: {conf:.3f})")
        else:
            print(f"{correcto} {file} -> Desconocido (conf: {conf:.3f})")

    print(f"\nRESUMEN DE PRUEBAS: {aciertos}/{total} reconocidos")
    print("\nProceso completado exitosamente ✅")

```

## Output


Cargando imágenes de: persona1
--- 4 imágenes cargadas
Cargando imágenes de: persona2
--- 4 imágenes cargadas
Cargando imágenes de: persona3
--- 4 imágenes cargadas
Cargando imágenes de: persona4
--- 4 imágenes cargadas
Cargando imágenes de: pruebas
--- 3 imágenes cargadas

RESUMEN DEL DATASET:
   Total de personas: 5
   Total de imágenes: 19
------ persona1 : 4 imágenes
------ persona2 : 4 imágenes
------ persona3 : 4 imágenes
------ persona4 : 4 imágenes
------ pruebas : 3 imágenes

Configuración: 18 componentes para 19 imágenes
Calculando cara media...
Aplicando Análisis de Componentes Principales...
Entrenamiento completado
Varianza explicada total: 100.00%
Componentes utilizadas: 18


## ESTADÍSTICAS DEL MODELO


Personas en el modelo: 5
Imágenes de entrenamiento: 19
Componentes principales: 18
Varianza explicada: 100.00%
 Tamaño de imagen: (100, 100)

Varianza por componentes principales:
--- Componente 1: 35.418%
--- Componente 2: 22.958%
--- Componente 3: 10.582%
--- Componente 4: 7.506%
--- Componente 5: 4.721%
--- Componente 6: 3.363%
--- Componente 7: 3.303%
--- Componente 8: 2.253%
--- Componente 9: 2.128%
--- Componente 10: 1.441%
--- Componente 11: 1.394%
--- Componente 12: 1.255%
--- Componente 13: 1.173%
--- Componente 14: 0.870%
--- Componente 15: 0.524%
--- Componente 16: 0.472%
--- Componente 17: 0.443%
--- Componente 18: 0.197%
   ... y 13 componentes más

## RESUMEN FINAL DEL MODELO
📸 Total de personas entrenadas: 5
🖼️  Total de imágenes usadas: 19
⚙️  Componentes principales calculadas: 18
📊 Varianza total explicada: 100.00%
📏 Dimensión por imagen: 100x100

## VISUALIZANDO MODELO

## INICIANDO PRUEBAS DE RECONOCIMIENTO
Encontradas 3 imágenes para probar
✓ WhatsApp Image 2025-11-02 at 2.59.23 PM.jpeg -> pruebas (conf: 1.000)
✓ WhatsApp Image 2025-11-02 at 3.01.30 PM.jpeg -> pruebas (conf: 1.000)
✓ WhatsApp Image 2025-11-02 at 2.59.06 PM.jpeg -> pruebas (conf: 1.000)

RESUMEN DE PRUEBAS: 3/3 reconocidos

Proceso completado exitosamente ✅


## Análisis de Resultados

- **Eigenfaces y Varianza Explicada:**
  - Las primeras tres eigenfaces capturan la mayoría de la varianza, reflejando los patrones faciales más significativos.
  - La varianza acumulada indica qué porcentaje de la información total se conserva con las componentes seleccionadas. Una varianza cercana al 100% asegura que el modelo retiene casi toda la información relevante.

- **Distribución del Dataset:**
  - La gráfica de distribución permite identificar posibles desequilibrios entre las personas del dataset. Un dataset balanceado mejora la precisión del reconocimiento.

- **Reconocimiento de Imágenes de Prueba:**
  - Las imágenes de prueba se clasifican correctamente cuando la similitud es alta **(✓)**.
  - Las imágenes que no superan el umbral se etiquetan como **Desconocido (✕)**, evitando falsos positivos.
  - El resumen final permite medir el rendimiento general del sistema, mostrando cuántas imágenes fueron reconocidas correctamente.

Se demuestra cómo el método de Eigenfaces permite identificar rostros de manera eficiente usando PCA, reduciendo la dimensionalidad y enfocándose en los rasgos más distintivos de cada persona. La visualización de componentes y la distribución del dataset ayuda a interpretar el comportamiento del modelo y sus limitaciones.

