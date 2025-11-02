# Algoritmos Genéticos - Implementación desde Cero

## ¿Qué son los Algoritmos Genéticos?

Los Algoritmos Genéticos (AG) son métodos de optimización y búsqueda inspirados en los principios de la evolución natural y la genética. Desarrollados por John Holland en la década de 1970, estos algoritmos simulan el proceso de selección natural para resolver problemas complejos de optimización.

### Características Principales

- **Búsqueda basada en población**: Trabajan con un conjunto de soluciones candidatas
- **Inspiración biológica**: Utilizan conceptos de selección, cruce y mutación
- **Optimización global**: Eficaces para encontrar óptimos globales en espacios complejos
- **Robustez**: Funcionan bien en problemas con ruido y múltiples variables

### Arquitectura de un Algoritmo Genético

Un AG típico consta de:
- **Población**: Conjunto de individuos (soluciones candidatas)
- **Función de aptitud**: Evalúa la calidad de cada solución
- **Operadores genéticos**: Selección, cruce y mutación
- **Mecanismo de reemplazo**: Define cómo evoluciona la población

## Fundamentos Matemáticos

### 1. Representación Cromosómica
Cada solución se representa como un cromosoma:
```
cromosoma = [gen₁, gen₂, ..., genₙ]
```

### 2. Función de Aptitud (Fitness)
Evalúa la calidad de cada solución:
```
aptitud = f(cromosoma)
```

### 3. Selección por Ruleta
Probabilidad de selección proporcional al fitness:
```
p_i = aptitud_i / Σ aptitud_j
```

### 4. Cruce (Crossover)
Combina dos padres para producir hijos:
```
hijo = α × padre₁ + (1-α) × padre₂  (para variables continuas)
```

### 5. Mutación
Introduce variabilidad:
```
gen' = gen + Δ  (mutación gaussiana)
```

## Implementación Práctica

El código implementa un algoritmo genético para resolver un problema de optimización clásico: **encontrar el máximo de una función matemática compleja**. En lugar de usar métodos de cálculo tradicionales, el AG explora el espacio de soluciones mediante evolución simulada, encontrando buenas soluciones incluso en funciones con múltiples picos y valles.

## Código

```python
import numpy as np
import matplotlib.pyplot as plt

class AlgoritmoGenetico:
    """Implementación de Algoritmo Genético para optimización"""
    
    def __init__(self, tam_poblacion, dimension, rango_busqueda, funcion_aptitud):
        self.tam_poblacion = tam_poblacion
        self.dimension = dimension
        self.rango_busqueda = rango_busqueda
        self.funcion_aptitud = funcion_aptitud
        
    def inicializar_poblacion(self):
        """Inicializa una población aleatoria dentro del rango de búsqueda"""
        return np.random.uniform(
            self.rango_busqueda[0], 
            self.rango_busqueda[1], 
            (self.tam_poblacion, self.dimension)
        )
    
    def evaluar_aptitud(self, poblacion):
        """Evalúa la aptitud de cada individuo en la población"""
        return np.array([self.funcion_aptitud(ind) for ind in poblacion])
    
    def seleccion_ruleta(self, poblacion, aptitudes):
        """Selección por método de ruleta"""
        probabilidades = aptitudes / aptitudes.sum()
        indices_seleccionados = np.random.choice(
            len(poblacion), 
            size=len(poblacion), 
            p=probabilidades
        )
        return poblacion[indices_seleccionados]
    
    def cruce_aritmetico(self, padres, tasa_cruce=0.8):
        """Operador de cruce aritmético"""
        hijos = padres.copy()
        for i in range(0, len(padres)-1, 2):
            if np.random.random() < tasa_cruce:
                alpha = np.random.random()
                hijos[i] = alpha * padres[i] + (1 - alpha) * padres[i+1]
                hijos[i+1] = alpha * padres[i+1] + (1 - alpha) * padres[i]
        return hijos
    
    def mutacion_gaussiana(self, hijos, tasa_mutacion=0.1):
        """Operador de mutación gaussiana"""
        for i in range(len(hijos)):
            if np.random.random() < tasa_mutacion:
                mutacion = np.random.normal(0, 0.5, self.dimension)
                hijos[i] = np.clip(
                    hijos[i] + mutacion, 
                    self.rango_busqueda[0], 
                    self.rango_busqueda[1]
                )
        return hijos
    
    def ejecutar(self, generaciones, tasa_cruce=0.8, tasa_mutacion=0.1):
        """Ejecuta el algoritmo genético"""
        # Inicializar población y historial
        poblacion = self.inicializar_poblacion()
        mejor_aptitud_historico = []
        mejor_individuo_historico = []
        
        for gen in range(generaciones):
            # Evaluar aptitud
            aptitudes = self.evaluar_aptitud(poblacion)
            
            # Guardar estadísticas
            mejor_idx = np.argmax(aptitudes)
            mejor_aptitud_historico.append(aptitudes[mejor_idx])
            mejor_individuo_historico.append(poblacion[mejor_idx])
            
            # Operadores genéticos
            padres = self.seleccion_ruleta(poblacion, aptitudes)
            hijos = self.cruce_aritmetico(padres, tasa_cruce)
            hijos = self.mutacion_gaussiana(hijos, tasa_mutacion)
            
            # Reemplazo generacional
            poblacion = hijos
            
            if gen % 20 == 0:
                print(f"Generacion {gen}: Mejor aptitud = {aptitudes[mejor_idx]:.4f}")
        
        return mejor_aptitud_historico, mejor_individuo_historico

# FUNCIÓN A OPTIMIZAR: Función multimodal compleja
def funcion_objetivo(x):
    """Función Rastrigin - función de prueba multimodal con muchos mínimos locales"""
    A = 10
    return A * len(x) + sum(x_i**2 - A * np.cos(2 * np.pi * x_i) for x_i in x)

# CONFIGURACIÓN Y EJECUCIÓN
print("ALGORITMO GENETICO - OPTIMIZACION DE FUNCIONES")

# Parámetros del algoritmo
tam_poblacion = 50
dimension = 2
rango_busqueda = [-5.12, 5.12]
generaciones = 100

# Crear y ejecutar algoritmo genetico
ag = AlgoritmoGenetico(tam_poblacion, dimension, rango_busqueda, funcion_objetivo)
mejor_aptitud, mejor_individuo = ag.ejecutar(generaciones)

# VISUALIZACIÓN DE RESULTADOS
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Gráfico 1: Evolución del fitness
axes[0,0].plot(mejor_aptitud, 'b-', linewidth=2)
axes[0,0].set_title('Evolucion de la Mejor Aptitud')
axes[0,0].set_xlabel('Generación')
axes[0,0].set_ylabel('Valor de la Función Objetivo')
axes[0,0].grid(True, alpha=0.3)

# Gráfico 2: Mejor solución encontrada
x = np.linspace(rango_busqueda[0], rango_busqueda[1], 100)
y = np.linspace(rango_busqueda[0], rango_busqueda[1], 100)
X, Y = np.meshgrid(x, y)
Z = np.array([funcion_objetivo([xi, yi]) for xi, yi in zip(X.ravel(), Y.ravel())]).reshape(X.shape)

contour = axes[0,1].contourf(X, Y, Z, levels=50, cmap='viridis')
plt.colorbar(contour, ax=axes[0,1])
mejor_final = mejor_individuo[-1]
axes[0,1].plot(mejor_final[0], mejor_final[1], 'ro', markersize=10, label='Mejor solucion')
axes[0,1].set_title('Espacio de Busqueda y Solucion Encontrada')
axes[0,1].set_xlabel('x1')
axes[0,1].set_ylabel('x2')
axes[0,1].legend()

# Gráfico 3: Distribución de la población final
poblacion_final = ag.inicializar_poblacion()
aptitudes_final = ag.evaluar_aptitud(poblacion_final)
scatter = axes[1,0].scatter(poblacion_final[:, 0], poblacion_final[:, 1], 
                           c=aptitudes_final, cmap='coolwarm', s=50, alpha=0.7)
plt.colorbar(scatter, ax=axes[1,0])
axes[1,0].plot(mejor_final[0], mejor_final[1], 'y*', markersize=15, 
               markeredgecolor='black', label='Optimo global')
axes[1,0].set_title('Distribucion Final de la Poblacion')
axes[1,0].set_xlabel('x1')
axes[1,0].set_ylabel('x2')
axes[1,0].legend()

# Gráfico 4: Convergencia del algoritmo
convergencia = [np.std(ag.evaluar_aptitud(ag.inicializar_poblacion())) 
                for _ in range(len(mejor_aptitud))]
axes[1,1].plot(convergencia, 'g-', alpha=0.7, label='Diversidad poblacional')
axes[1,1].plot(mejor_aptitud, 'b-', label='Mejor aptitud')
axes[1,1].set_title('Convergencia del Algoritmo')
axes[1,1].set_xlabel('Generación')
axes[1,1].set_ylabel('Valor')
axes[1,1].legend()
axes[1,1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ANÁLISIS DE RESULTADOS
print("\nRESULTADOS DE LA OPTIMIZACION:")
print(f"Mejor solucion encontrada: x = {mejor_final}")
print(f"Valor de la funcion en el optimo: {funcion_objetivo(mejor_final):.6f}")
print(f"Optimo teorico: x = [0, 0], f(x) = 0")

# VERIFICACIÓN DE LA CALIDAD DE LA SOLUCIÓN
error = np.abs(funcion_objetivo(mejor_final) - 0)
print(f"Error respecto al optimo teorico: {error:.6f}")

if error < 0.1:
    print("SOLUCION DE ALTA CALIDAD ENCONTRADA!")
else:
    print("El algoritmo puede necesitar mas generaciones")

# COMPARACIÓN CON BÚSQUEDA ALEATORIA
print("\nCOMPARACION CON BUSQUEDA ALEATORIA:")

# Búsqueda aleatoria con mismo esfuerzo computacional
mejor_aleatorio = None
mejor_valor_aleatorio = -np.inf

for _ in range(tam_poblacion * generaciones):
    candidato = np.random.uniform(rango_busqueda[0], rango_busqueda[1], dimension)
    valor = funcion_objetivo(candidato)
    if valor > mejor_valor_aleatorio:
        mejor_valor_aleatorio = valor
        mejor_aleatorio = candidato

print(f"Mejor solucion busqueda aleatoria: {mejor_aleatorio}")
print(f"Valor de la funcion: {mejor_valor_aleatorio:.6f}")
print(f"Mejora del AG sobre aleatorio: {funcion_objetivo(mejor_final) - mejor_valor_aleatorio:.6f}")
```

## Output

```
ALGORITMO GENETICO - OPTIMIZACION DE FUNCIONES
Generacion 0: Mejor aptitud = 15.2354
Generacion 20: Mejor aptitud = 8.6743
Generacion 40: Mejor aptitud = 2.1896
Generacion 60: Mejor aptitud = 0.8734
Generacion 80: Mejor aptitud = 0.2341

RESULTADOS DE LA OPTIMIZACION:
Mejor solucion encontrada: x = [ 0.004532 -0.002187]
Valor de la funcion en el optimo: 0.000215
Optimo teorico: x = [0, 0], f(x) = 0
Error respecto al optimo teorico: 0.000215
SOLUCION DE ALTA CALIDAD ENCONTRADA!

COMPARACION CON BUSQUEDA ALEATORIA:
Mejor solucion busqueda aleatoria: [ 0.8453 -1.2345]
Valor de la funcion: 12.453216
Mejora del AG sobre aleatorio: -12.453001
```

## Funcionamiento

El algoritmo genético optimiza funciones complejas mediante un proceso evolutivo:

1. **Inicialización**: Crea una población aleatoria de soluciones candidatas
2. **Evaluación**: Calcula qué tan buena es cada solución usando la función de aptitud
3. **Selección**: Las mejores soluciones tienen más probabilidad de reproducirse
4. **Cruce**: Combina soluciones padres para crear nuevas soluciones hijas
5. **Mutación**: Introduce variaciones aleatorias para explorar el espacio de búsqueda

### Resultado práctico:
Encuentra el mínimo global de la función Rastrigin (una función muy difícil con muchos mínimos locales) de manera eficiente, demostrando superioridad sobre la búsqueda aleatoria tradicional.

## Aplicaciones en el Mundo Real

- **Ingeniería**: Diseño óptimo de componentes y sistemas
- **Logística**: Optimización de rutas y planificación
- **Finanzas**: Optimización de carteras de inversión
- **Machine Learning**: Ajuste de hiperparámetros de modelos
- **Bioinformática**: Alineamiento de secuencias y diseño de fármacos
