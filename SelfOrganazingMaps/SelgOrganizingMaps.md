# Self-Organizing Maps (SOM) - Implementación desde Cero

## ¿Qué son los Self-Organizing Maps?

Los Self-Organizing Maps (SOM), también conocidos como Mapas Autoorganizativos de Kohonen, son un tipo de red neuronal artificial no supervisada utilizada para la reducción de dimensionalidad y visualización de datos. Desarrollados por Teuvo Kohonen en la década de 1980, los SOM transforman datos de alta dimensión en un espacio bidimensional preservando las relaciones topológicas.

### Características Principales

- **Aprendizaje no supervisado**: No requieren etiquetas en los datos
- **Preservación topológica**: Datos similares en el espacio original se mapean cerca en el SOM
- **Reducción dimensional**: Convierten datos multidimensionales en representaciones 2D
- **Agrupamiento visual**: Permiten visualizar clusters y patrones complejos

### Arquitectura del SOM

Un SOM consta de dos capas:
- **Capa de entrada**: Recibe los datos originales
- **Capa de salida (mapa)**: Grid bidimensional de neuronas

Cada neurona en el mapa contiene un vector de pesos con la misma dimensionalidad que los datos de entrada.

## Fundamentos Matemáticos

### 1. Competencia - Encontrar la BMU
Para cada dato de entrada **x**, encontramos la neurona ganadora (BMU) usando distancia euclidiana:
```
distancia = √[Σ(xⱼ - wᵢⱼ)²]
BMU = argminᵢ(distancia)
```

### 2. Cooperación - Función de Vecindad
Las neuronas cercanas a la BMU se actualizan según una gaussiana:
```
influencia = exp(-distancia² / (2 × radio²))
```
donde el radio decrece con el tiempo.

### 3. Adaptación - Actualización de Pesos
Cada neurona actualiza sus pesos:
```
wᵢ(nuevo) = wᵢ(viejo) + tasa × influencia × (x - wᵢ)
```

### 4. Decaimiento Lineal 
```
tasa_aprendizaje = tasa_inicial × (1 - iteración/total_iteraciones)
radio_vecindad = radio_inicial × (1 - iteración/total_iteraciones)
```

### 5. Error de Cuantización
Mide qué tan bien el SOM representa los datos:
```
error = (1/N) × Σ ‖x - w_bmu(x)‖
```

## Implementación Práctica

El código implementa el algoritmo SOM para resolver un problema concreto de negocio: **analizar y segmentar productos** basándose en múltiples características como precio, ventas, rating y margen. En lugar de analizar manualmente tablas complejas, el SOM organiza visualmente los productos en un mapa 2D donde los artículos similares se agrupan automáticamente. Esto permite identificar patrones naturales como "productos económicos de alta rotación" o "productos premium de bajo volumen" sin definir previamente las categorías, facilitando estrategias de precios, gestión de inventario y marketing dirigido.

## Código

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

class SOM:
    """Self-Organizing Map esencial"""
    
    def __init__(self, grid_size, input_dim, learning_rate=0.5):
        self.grid_size = grid_size
        self.input_dim = input_dim
        self.learning_rate = learning_rate
        self.weights = np.random.rand(grid_size[0], grid_size[1], input_dim)
    
    def find_bmu(self, x):
        """Encuentra la neurona más cercana"""
        distances = np.linalg.norm(self.weights - x, axis=2)
        return np.unravel_index(np.argmin(distances), distances.shape)
    
    def train(self, data, epochs=500):
        for epoch in range(epochs):
            # Parámetros que disminuyen con el tiempo
            lr = self.learning_rate * (1 - epoch/epochs)
            sigma = max(self.grid_size)/2 * (1 - epoch/epochs)
            
            for sample in data:
                # Encontrar neurona ganadora
                bmu_x, bmu_y = self.find_bmu(sample)
                
                # Actualizar pesos de neuronas cercanas
                for i in range(self.grid_size[0]):
                    for j in range(self.grid_size[1]):
                        distance = np.sqrt((bmu_x - i)**2 + (bmu_y - j)**2)
                        influence = np.exp(-distance**2 / (2 * sigma**2))
                        self.weights[i,j] += lr * influence * (sample - self.weights[i,j])
    
    def predict(self, data):
        return np.array([self.find_bmu(x) for x in data])

# DATOS: Análisis de productos de tienda
print("🛍️ ANÁLISIS DE PRODUCTOS CON SOM")

# Crear datos de productos: [precio, ventas_mensuales, rating, margen_ganancia]
productos = np.array([
    [10, 150, 4.2, 0.3],   # Producto económico, alta rotación
    [50, 80, 4.5, 0.4],    # Producto medio, buena valoración  
    [100, 30, 4.8, 0.5],   # Producto premium, baja rotación
    [25, 120, 4.1, 0.35],  # Producto popular
    [75, 60, 4.6, 0.45],   # Producto de gama media
    [5, 200, 3.9, 0.2],    # Producto masivo
    [150, 15, 4.9, 0.6]    # Producto exclusivo
])

# Replicar para tener más datos
productos = np.repeat(productos, 20, axis=0) + np.random.normal(0, 0.1, (140, 4))

df_productos = pd.DataFrame(productos, columns=['precio', 'ventas_mensuales', 'rating', 'margen'])

print("📊 Muestra de productos:")
print(df_productos.head())

# Normalizar datos
scaler = MinMaxScaler()
datos_normalizados = scaler.fit_transform(df_productos)

# Crear y entrenar SOM
som = SOM(grid_size=(8, 8), input_dim=4)
som.train(datos_normalizados, epochs=300)

# Asignar productos a neuronas
posiciones = som.predict(datos_normalizados)
df_productos['posicion_x'] = posiciones[:, 0]
df_productos['posicion_y'] = posiciones[:, 1]

# VISUALIZACIÓN ESENCIAL
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Mapa de precios
sc1 = axes[0,0].scatter(df_productos['posicion_x'], df_productos['posicion_y'], 
                       c=df_productos['precio'], cmap='Reds', alpha=0.7, s=50)
plt.colorbar(sc1, ax=axes[0,0])
axes[0,0].set_title('💰 Precio de Productos')
axes[0,0].set_xlabel('Posición X en el mapa')
axes[0,0].set_ylabel('Posición Y en el mapa')

# Mapa de ventas
sc2 = axes[0,1].scatter(df_productos['posicion_x'], df_productos['posicion_y'],
                       c=df_productos['ventas_mensuales'], cmap='Greens', alpha=0.7, s=50)
plt.colorbar(sc2, ax=axes[0,1])
axes[0,1].set_title('📈 Ventas Mensuales')
axes[0,1].set_xlabel('Posición X en el mapa')
axes[0,1].set_ylabel('Posición Y en el mapa')

# Mapa de rating
sc3 = axes[1,0].scatter(df_productos['posicion_x'], df_productos['posicion_y'],
                       c=df_productos['rating'], cmap='Blues', alpha=0.7, s=50)
plt.colorbar(sc3, ax=axes[1,0])
axes[1,0].set_title('⭐ Rating de Productos')
axes[1,0].set_xlabel('Posición X en el mapa')
axes[1,0].set_ylabel('Posición Y en el mapa')

# Mapa de márgenes
sc4 = axes[1,1].scatter(df_productos['posicion_x'], df_productos['posicion_y'],
                       c=df_productos['margen'], cmap='Purples', alpha=0.7, s=50)
plt.colorbar(sc4, ax=axes[1,1])
axes[1,1].set_title('💲 Margen de Ganancia')
axes[1,1].set_xlabel('Posición X en el mapa')
axes[1,1].set_ylabel('Posición Y en el mapa')

plt.tight_layout()
plt.show()

# IDENTIFICAR GRUPOS NATURALES
print("\n🎯 GRUPOS IDENTIFICADOS:")

# Analizar clusters basados en posición
grupos = df_productos.groupby(['posicion_x', 'posicion_y']).mean()

for (x, y), datos_grupo in grupos.head(6).iterrows():
    print(f"\n📍 Grupo en posición ({x}, {y}):")
    print(f"   Precio promedio: ${datos_grupo['precio']:.1f}")
    print(f"   Ventas mensuales: {datos_grupo['ventas_mensuales']:.0f} unidades")
    print(f"   Rating: {datos_grupo['rating']:.1f} estrellas")
    print(f"   Margen: {datos_grupo['margen']:.1%}")
    
    # Recomendación basada en características
    if datos_grupo['precio'] < 20:
        print("   🎯 Estrategia: Producto masivo - maximizar distribución")
    elif datos_grupo['margen'] > 0.45:
        print("   🎯 Estrategia: Producto premium - enfocar en exclusividad")
    elif datos_grupo['ventas_mensuales'] > 100:
        print("   🎯 Estrategia: Producto estrella - mantener stock")
```

## Output

```
 🛍️ ANÁLISIS DE PRODUCTOS CON SOM
📊 Muestra de productos:
      precio  ventas_mensuales    rating    margen
0   9.883349        150.154705  4.298190  0.203480
1  10.038384        150.090150  4.076471  0.304198
2   9.992148        149.935442  4.209236  0.239971
3  10.137431        149.937336  4.279198  0.134461
4   9.983819        150.001231  4.180571  0.260368

🎯 GRUPOS IDENTIFICADOS:

📍 Grupo en posición (0, 0):
   Precio promedio: $150.0
   Ventas mensuales: 15 unidades
   Rating: 4.8 estrellas
   Margen: 59.1%
   🎯 Estrategia: Producto premium - enfocar en exclusividad

📍 Grupo en posición (0, 1):
   Precio promedio: $150.0
   Ventas mensuales: 15 unidades
   Rating: 4.9 estrellas
   Margen: 50.0%
   🎯 Estrategia: Producto premium - enfocar en exclusividad

📍 Grupo en posición (0, 3):
   Precio promedio: $100.1
   Ventas mensuales: 30 unidades
   Rating: 4.9 estrellas
   Margen: 42.4%

📍 Grupo en posición (0, 4):
   Precio promedio: $100.0
   Ventas mensuales: 30 unidades
   Rating: 4.7 estrellas
   Margen: 46.5%
   🎯 Estrategia: Producto premium - enfocar en exclusividad

📍 Grupo en posición (0, 5):
   Precio promedio: $100.0
   Ventas mensuales: 30 unidades
   Rating: 4.6 estrellas
   Margen: 46.3%
   🎯 Estrategia: Producto premium - enfocar en exclusividad

📍 Grupo en posición (0, 6):
   Precio promedio: $100.0
   Ventas mensuales: 30 unidades
   Rating: 4.5 estrellas
   Margen: 31.1%
```

## Funcionamiento 

Toma productos con 4 características (precio, ventas, rating, margen) y los organiza automáticamente en un mapa 2D donde productos similares se agrupan juntos.

1. **Entrenamiento**: El SOM aprende durante 300 iteraciones ajustando sus "neuronas" para que se parezcan a los productos reales

2. **Agrupamiento**: Cada producto se asigna a una posición en el mapa según sus características

3. **Visualización**: Mostramos 4 mapas que revelan patrones:
   - Dónde están los productos caros vs baratos
   - Dónde están los más vendidos
   - Dónde están los mejor calificados  
   - Dónde están los de mayor margen

### Resultado práctico:
Identifica automáticamente grupos como "productos económicos populares" o "productos premium exclusivos" sin que tú definas las categorías.
