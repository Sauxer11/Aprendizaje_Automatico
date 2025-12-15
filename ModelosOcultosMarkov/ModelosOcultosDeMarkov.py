"""
MODELOS OCULTOS DE MARKOV - IMPLEMENTACIÓN DESDE CERO
=====================================================
Esta implementación no utiliza librerías especializadas, solo las más básicas.
"""

import random
import math

# ============================================
# CLASE HMM BASE - IMPLEMENTACIÓN DESDE CERO
# ============================================
class HMM:
    def __init__(self, n_states, n_observations):
        """
        Inicializa un Modelo Oculto de Markov desde cero
        
        Args:
            n_states: Número de estados ocultos
            n_observations: Número de símbolos observables
        """
        self.n_states = n_states
        self.n_observations = n_observations
        
        # Inicialización aleatoria de parámetros
        self.A = self._random_matrix(n_states, n_states)  # Matriz de transición
        self.B = self._random_matrix(n_states, n_observations)  # Matriz de emisión
        self.pi = self._random_array(n_states)  # Distribución inicial
        
        # Normalización
        self._normalize_parameters()
    
    def _random_matrix(self, rows, cols):
        """Crea una matriz aleatoria"""
        return [[random.random() for _ in range(cols)] for _ in range(rows)]
    
    def _random_array(self, size):
        """Crea un array aleatorio"""
        return [random.random() for _ in range(size)]
    
    def _normalize_parameters(self):
        """Normaliza las matrices para que sumen 1 en las dimensiones correctas"""
        # Normalizar pi (distribución inicial)
        sum_pi = sum(self.pi)
        self.pi = [p / sum_pi for p in self.pi]
        
        # Normalizar A (matriz de transición)
        for i in range(self.n_states):
            row_sum = sum(self.A[i])
            if row_sum > 0:
                self.A[i] = [a / row_sum for a in self.A[i]]
        
        # Normalizar B (matriz de emisión)
        for i in range(self.n_states):
            row_sum = sum(self.B[i])
            if row_sum > 0:
                self.B[i] = [b / row_sum for b in self.B[i]]
    
    def forward(self, observations):
        """
        Algoritmo Forward (sin usar numpy)
        
        Args:
            observations: Lista de índices de observaciones
            
        Returns:
            log_prob: Log-probabilidad de la secuencia
            alpha: Matriz forward
        """
        T = len(observations)
        
        # Inicializar matriz alpha
        alpha = [[0.0] * self.n_states for _ in range(T)]
        
        # Paso inicial
        obs_idx = observations[0]
        for j in range(self.n_states):
            alpha[0][j] = self.pi[j] * self.B[j][obs_idx]
        
        # Paso de recursión
        for t in range(1, T):
            obs_idx = observations[t]
            for j in range(self.n_states):
                sum_val = 0.0
                for i in range(self.n_states):
                    sum_val += alpha[t-1][i] * self.A[i][j]
                alpha[t][j] = sum_val * self.B[j][obs_idx]
        
        # Paso de terminación (probabilidad total)
        prob = sum(alpha[T-1])
        log_prob = math.log(prob) if prob > 0 else float('-inf')
        
        return log_prob, alpha
    
    def backward(self, observations):
        """
        Algoritmo Backward (sin usar numpy)
        
        Args:
            observations: Lista de índices de observaciones
            
        Returns:
            beta: Matriz backward
        """
        T = len(observations)
        
        # Inicializar matriz beta
        beta = [[0.0] * self.n_states for _ in range(T)]
        
        # Inicialización (último paso)
        for i in range(self.n_states):
            beta[T-1][i] = 1.0
        
        # Recursión hacia atrás
        for t in range(T-2, -1, -1):
            next_obs = observations[t+1]
            for i in range(self.n_states):
                sum_val = 0.0
                for j in range(self.n_states):
                    sum_val += self.A[i][j] * self.B[j][next_obs] * beta[t+1][j]
                beta[t][i] = sum_val
        
        return beta
    
    def viterbi(self, observations):
        """
        Algoritmo de Viterbi (sin usar numpy)
        
        Args:
            observations: Lista de índices de observaciones
            
        Returns:
            best_path: Secuencia de estados más probable
            log_prob: Log-probabilidad del mejor camino
        """
        T = len(observations)
        
        # Inicializar matrices delta y psi
        delta = [[0.0] * self.n_states for _ in range(T)]
        psi = [[0] * self.n_states for _ in range(T)]
        
        # Paso inicial
        obs_idx = observations[0]
        for j in range(self.n_states):
            delta[0][j] = math.log(self.pi[j]) + math.log(self.B[j][obs_idx])
        
        # Recursión
        for t in range(1, T):
            obs_idx = observations[t]
            for j in range(self.n_states):
                # Calcular max y argmax
                max_val = float('-inf')
                max_idx = 0
                
                for i in range(self.n_states):
                    val = delta[t-1][i] + math.log(self.A[i][j])
                    if val > max_val:
                        max_val = val
                        max_idx = i
                
                psi[t][j] = max_idx
                delta[t][j] = max_val + math.log(self.B[j][obs_idx])
        
        # Encontrar el mejor camino (backtracking)
        best_path = [0] * T
        
        # Encontrar el estado final más probable
        max_val = float('-inf')
        for j in range(self.n_states):
            if delta[T-1][j] > max_val:
                max_val = delta[T-1][j]
                best_path[T-1] = j
        
        # Backtracking
        for t in range(T-2, -1, -1):
            best_path[t] = psi[t+1][best_path[t+1]]
        
        return best_path, max_val
    
    def baum_welch(self, observations, max_iter=100, tol=1e-6):
        """
        Algoritmo Baum-Welch para entrenar el HMM (sin usar numpy)
        
        Args:
            observations: Lista de índices de observaciones
            max_iter: Número máximo de iteraciones
            tol: Tolerancia para convergencia
        """
        T = len(observations)
        log_prob_prev = float('-inf')
        
        for iteration in range(max_iter):
            # Paso E: Calcular probabilidades hacia adelante y atrás
            log_prob, alpha = self.forward(observations)
            beta = self.backward(observations)
            
            # Calcular xi (probabilidad de transición en cada tiempo)
            xi = [[[0.0] * self.n_states for _ in range(self.n_states)] for _ in range(T-1)]
            
            for t in range(T-1):
                # Calcular denominador
                denom = 0.0
                for i in range(self.n_states):
                    for j in range(self.n_states):
                        denom += alpha[t][i] * self.A[i][j] * self.B[j][observations[t+1]] * beta[t+1][j]
                
                if denom > 0:
                    for i in range(self.n_states):
                        for j in range(self.n_states):
                            xi[t][i][j] = (alpha[t][i] * self.A[i][j] * 
                                          self.B[j][observations[t+1]] * 
                                          beta[t+1][j]) / denom
            
            # Calcular gamma (probabilidad de estado en cada tiempo)
            gamma = [[0.0] * self.n_states for _ in range(T)]
            
            for t in range(T):
                denom = 0.0
                for i in range(self.n_states):
                    denom += alpha[t][i] * beta[t][i]
                
                if denom > 0:
                    for i in range(self.n_states):
                        gamma[t][i] = (alpha[t][i] * beta[t][i]) / denom
            
            # Paso M: Re-estimar parámetros
            
            # Actualizar pi
            for i in range(self.n_states):
                self.pi[i] = gamma[0][i]
            
            # Actualizar A
            for i in range(self.n_states):
                denom = 0.0
                for t in range(T-1):
                    denom += gamma[t][i]
                
                if denom > 0:
                    for j in range(self.n_states):
                        numer = 0.0
                        for t in range(T-1):
                            numer += xi[t][i][j]
                        self.A[i][j] = numer / denom
            
            # Actualizar B
            for i in range(self.n_states):
                denom = 0.0
                for t in range(T):
                    denom += gamma[t][i]
                
                if denom > 0:
                    for k in range(self.n_observations):
                        numer = 0.0
                        for t in range(T):
                            if observations[t] == k:
                                numer += gamma[t][i]
                        self.B[i][k] = numer / denom
            
            # Verificar convergencia
            if abs(log_prob - log_prob_prev) < tol:
                print(f"Convergencia alcanzada en iteración {iteration + 1}")
                break
            
            log_prob_prev = log_prob
        
        print(f"Entrenamiento completado después de {iteration + 1} iteraciones")
        print(f"Log-probabilidad final: {log_prob:.4f}")
    
    def print_parameters(self):
        """Imprime los parámetros del modelo de forma legible"""
        print("=" * 50)
        print("PARÁMETROS DEL MODELO HMM")
        print("=" * 50)
        
        print("\nDistribución Inicial (π):")
        for i, val in enumerate(self.pi):
            print(f"  Estado {i}: {val:.4f}")
        
        print("\nMatriz de Transición (A):")
        for i in range(self.n_states):
            print(f"  Estado {i} → ", end="")
            for j in range(self.n_states):
                print(f"{self.A[i][j]:.4f} ", end="")
            print()
        
        print("\nMatriz de Emisión (B):")
        for i in range(self.n_states):
            print(f"  Estado {i} emite: ", end="")
            for j in range(self.n_observations):
                print(f"{self.B[i][j]:.4f} ", end="")
            print()

# ============================================
# EJEMPLO 1: MODELO DEL CLIMA
# ============================================
def ejemplo_clima():
    """Ejemplo completo con modelo del clima"""
    
    print("=" * 60)
    print("EJEMPLO 1: MODELO DEL CLIMA")
    print("=" * 60)
    
    # Definir estados y observaciones
    estados = ["Soleado", "Nublado", "Lluvioso"]
    observaciones = ["Seco", "Humedo", "Mojado"]
    
    print(f"Estados ocultos: {estados}")
    print(f"Observaciones: {observaciones}")
    
    # Crear modelo
    modelo = HMM(n_states=3, n_observations=3)
    
    # Establecer parámetros manualmente (basados en conocimiento del dominio)
    modelo.pi = [0.6, 0.3, 0.1]  # Probabilidad inicial
    
    # Matriz de transición (probabilidades entre estados del clima)
    modelo.A = [
        [0.7, 0.2, 0.1],   # De Soleado a [Soleado, Nublado, Lluvioso]
        [0.3, 0.5, 0.2],   # De Nublado a [Soleado, Nublado, Lluvioso]
        [0.2, 0.3, 0.5]    # De Lluvioso a [Soleado, Nublado, Lluvioso]
    ]
    
    # Matriz de emisión (probabilidades de observaciones dado el clima)
    modelo.B = [
        [0.6, 0.3, 0.1],   # Si está Soleado: [Seco, Humedo, Mojado]
        [0.3, 0.4, 0.3],   # Si está Nublado: [Seco, Humedo, Mojado]
        [0.1, 0.3, 0.6]    # Si está Lluvioso: [Seco, Humedo, Mojado]
    ]
    
    # Mostrar parámetros
    modelo.print_parameters()
    
    # Generar una secuencia de observaciones
    print("\n" + "-" * 50)
    print("GENERANDO SECUENCIA DE OBSERVACIONES")
    print("-" * 50)
    
    def generar_secuencia(modelo, longitud=7):
        """Genera una secuencia de estados y observaciones"""
        estados_reales = []
        observaciones_seq = []
        
        # Estado inicial
        estado_actual = random.choices(range(modelo.n_states), weights=modelo.pi)[0]
        
        for _ in range(longitud):
            estados_reales.append(estado_actual)
            
            # Generar observación
            obs = random.choices(
                range(modelo.n_observations), 
                weights=modelo.B[estado_actual]
            )[0]
            observaciones_seq.append(obs)
            
            # Transicionar al siguiente estado
            estado_actual = random.choices(
                range(modelo.n_states), 
                weights=modelo.A[estado_actual]
            )[0]
        
        return estados_reales, observaciones_seq
    
    # Generar secuencia
    estados_reales, observaciones_seq = generar_secuencia(modelo, longitud=7)
    
    print(f"\nEstados reales (índices): {estados_reales}")
    print(f"Estados reales (nombres): {[estados[i] for i in estados_reales]}")
    print(f"\nObservaciones (índices): {observaciones_seq}")
    print(f"Observaciones (nombres): {[observaciones[i] for i in observaciones_seq]}")
    
    # Predecir estados usando Viterbi
    print("\n" + "-" * 50)
    print("PREDICIENDO ESTADOS CON ALGORITMO DE VITERBI")
    print("-" * 50)
    
    estados_predichos, log_prob = modelo.viterbi(observaciones_seq)
    
    print(f"\nEstados predichos (índices): {estados_predichos}")
    print(f"Estados predichos (nombres): {[estados[i] for i in estados_predichos]}")
    print(f"Log-probabilidad del camino: {log_prob:.4f}")
    
    # Calcular precisión
    correctos = sum(1 for r, p in zip(estados_reales, estados_predichos) if r == p)
    precision = correctos / len(estados_reales)
    print(f"\nPrecisión de predicción: {precision:.2%} ({correctos}/{len(estados_reales)})")
    
    # Calcular probabilidad de la secuencia
    print("\n" + "-" * 50)
    print("CALCULANDO PROBABILIDAD DE LA SECUENCIA")
    print("-" * 50)
    
    log_prob_seq, alpha = modelo.forward(observaciones_seq)
    print(f"Log-probabilidad de la secuencia (Forward): {log_prob_seq:.4f}")
    print(f"Probabilidad de la secuencia: {math.exp(log_prob_seq):.8f}")
    
    # Entrenar un nuevo modelo con Baum-Welch
    print("\n" + "-" * 50)
    print("ENTRENANDO NUEVO MODELO CON BAUM-WELCH")
    print("-" * 50)
    
    # Crear un nuevo modelo con parámetros aleatorios
    nuevo_modelo = HMM(n_states=3, n_observations=3)
    
    # Entrenar con la secuencia observada
    nuevo_modelo.baum_welch(observaciones_seq, max_iter=50)
    
    # Mostrar parámetros aprendidos
    print("\nParámetros aprendidos:")
    nuevo_modelo.print_parameters()

# ============================================
# EJEMPLO 2: ANÁLISIS DE SECUENCIAS DE ADN
# ============================================
def ejemplo_adn():
    """Ejemplo de análisis de secuencias de ADN"""
    
    print("\n" + "=" * 60)
    print("EJEMPLO 2: ANÁLISIS DE SECUENCIAS DE ADN")
    print("=" * 60)
    
    # Definir estados y observaciones
    estados = ["Codificante", "No Codificante"]
    nucleotidos = ["A", "C", "G", "T"]
    
    print(f"Estados ocultos: {estados}")
    print(f"Nucleótidos observables: {nucleotidos}")
    
    # Crear modelo
    modelo_adn = HMM(n_states=2, n_observations=4)
    
    # Establecer parámetros biológicamente plausibles
    modelo_adn.pi = [0.5, 0.5]  # Probabilidad inicial
    
    # Matriz de transición
    # Probabilidad de cambiar entre regiones codificantes y no codificantes
    modelo_adn.A = [
        [0.95, 0.05],  # De codificante a [codificante, no codificante]
        [0.10, 0.90]   # De no codificante a [codificante, no codificante]
    ]
    
    # Matriz de emisión (frecuencias de nucleótidos)
    modelo_adn.B = [
        [0.25, 0.25, 0.25, 0.25],  # Región codificante: uniforme
        [0.35, 0.15, 0.15, 0.35]   # Región no codificante: más A/T
    ]
    
    # Mostrar parámetros
    modelo_adn.print_parameters()
    
    # Función para convertir secuencia de ADN a índices
    def adn_a_indices(secuencia):
        """Convierte una secuencia de ADN a índices numéricos"""
        mapeo = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
        return [mapeo[base] for base in secuencia.upper() if base in mapeo]
    
    # Generar una secuencia de ADN sintética
    print("\n" + "-" * 50)
    print("GENERANDO SECUENCIA DE ADN SINTÉTICA")
    print("-" * 50)
    
    def generar_secuencia_adn(modelo, longitud=50):
        """Genera una secuencia de ADN sintética"""
        secuencia = []
        estado_actual = random.choices(range(modelo.n_states), weights=modelo.pi)[0]
        
        for _ in range(longitud):
            # Generar nucleótido
            nucleotido = random.choices(
                range(modelo.n_observations), 
                weights=modelo.B[estado_actual]
            )[0]
            secuencia.append(nucleotidos[nucleotido])
            
            # Transicionar estado
            estado_actual = random.choices(
                range(modelo.n_states), 
                weights=modelo.A[estado_actual]
            )[0]
        
        return ''.join(secuencia)
    
    # Generar secuencia
    secuencia_adn = generar_secuencia_adn(modelo_adn, longitud=50)
    print(f"Secuencia de ADN (50 bases):")
    print(f"{secuencia_adn}")
    
    # Convertir a índices
    indices_adn = adn_a_indices(secuencia_adn)
    print(f"\nÍndices de la secuencia: {indices_adn[:20]}...")
    
    # Encontrar regiones codificantes
    print("\n" + "-" * 50)
    print("IDENTIFICANDO REGIONES CODIFICANTES")
    print("-" * 50)
    
    # Predecir estados con Viterbi
    estados_predichos, log_prob = modelo_adn.viterbi(indices_adn)
    
    # Analizar regiones
    regiones = []
    estado_actual = estados_predichos[0]
    inicio = 0
    
    for i in range(1, len(estados_predichos)):
        if estados_predichos[i] != estado_actual:
            fin = i - 1
            if fin - inicio + 1 >= 5:  # Regiones de al menos 5 bases
                regiones.append((inicio, fin, estado_actual))
            estado_actual = estados_predichos[i]
            inicio = i
    
    # Última región
    if len(estados_predichos) - inicio >= 5:
        regiones.append((inicio, len(estados_predichos)-1, estado_actual))
    
    # Mostrar resultados
    print(f"\nRegiones identificadas:")
    for inicio, fin, estado in regiones:
        tipo = "Codificante" if estado == 0 else "No Codificante"
        longitud = fin - inicio + 1
        subsecuencia = secuencia_adn[inicio:fin+1]
        print(f"  {tipo}: posiciones {inicio}-{fin} (longitud: {longitud})")
        print(f"    Secuencia: {subsecuencia}")
    
    # Calcular estadísticas
    longitud_codificante = sum(fin-inicio+1 for inicio, fin, estado in regiones if estado == 0)
    longitud_no_codificante = sum(fin-inicio+1 for inicio, fin, estado in regiones if estado == 1)
    
    print(f"\nEstadísticas:")
    print(f"  Longitud total codificante: {longitud_codificante} bases")
    print(f"  Longitud total no codificante: {longitud_no_codificante} bases")
    print(f"  Porcentaje codificante: {longitud_codificante/len(secuencia_adn):.1%}")

# ============================================
# EJEMPLO 3: MODELO DE LENGUAJE SIMPLIFICADO
# ============================================
def ejemplo_lenguaje():
    """Ejemplo de modelo de lenguaje simplificado"""
    
    print("\n" + "=" * 60)
    print("EJEMPLO 3: MODELO DE LENGUAJE SIMPLIFICADO")
    print("=" * 60)
    
    # Definir estados y observaciones
    categorias = ["Sustantivo", "Verbo", "Adjetivo"]
    palabras = ["el", "gato", "corre", "rápido"]
    
    print(f"Categorías gramaticales (estados): {categorias}")
    print(f"Palabras observables: {palabras}")
    
    # Crear modelo
    modelo_lenguaje = HMM(n_states=3, n_observations=4)
    
    # Establecer parámetros basados en conocimiento lingüístico
    modelo_lenguaje.pi = [0.5, 0.3, 0.2]  # Probabilidad inicial
    
    # Matriz de transición (probabilidades entre categorías)
    modelo_lenguaje.A = [
        [0.3, 0.5, 0.2],  # De Sustantivo a [Sustantivo, Verbo, Adjetivo]
        [0.7, 0.2, 0.1],  # De Verbo a [Sustantivo, Verbo, Adjetivo]
        [0.4, 0.4, 0.2]   # De Adjetivo a [Sustantivo, Verbo, Adjetivo]
    ]
    
    # Matriz de emisión (probabilidades de palabras dado categoría)
    modelo_lenguaje.B = [
        [0.4, 0.4, 0.1, 0.1],  # Sustantivo: [el, gato, corre, rápido]
        [0.1, 0.1, 0.7, 0.1],  # Verbo: [el, gato, corre, rápido]
        [0.2, 0.1, 0.1, 0.6]   # Adjetivo: [el, gato, corre, rápido]
    ]
    
    # Mostrar parámetros
    modelo_lenguaje.print_parameters()
    
    # Secuencia de ejemplo: "el gato corre rápido"
    secuencia_palabras = ["el", "gato", "corre", "rápido"]
    indices_palabras = [palabras.index(p) for p in secuencia_palabras]
    
    print(f"\nSecuencia de palabras: {' '.join(secuencia_palabras)}")
    print(f"Índices de palabras: {indices_palabras}")
    
    # Predecir categorías gramaticales
    print("\n" + "-" * 50)
    print("PREDICIENDO CATEGORÍAS GRAMATICALES")
    print("-" * 50)
    
    categorias_predichas, log_prob = modelo_lenguaje.viterbi(indices_palabras)
    
    print(f"\nCategorías predichas (índices): {categorias_predichas}")
    print(f"Categorías predichas (nombres): {[categorias[i] for i in categorias_predichas]}")
    print(f"Log-probabilidad: {log_prob:.4f}")
    
    # Análisis de probabilidad
    print("\n" + "-" * 50)
    print("ANÁLISIS DE PROBABILIDAD")
    print("-" * 50)
    
    # Calcular probabilidad de la secuencia
    log_prob_seq, _ = modelo_lenguaje.forward(indices_palabras)
    print(f"Log-probabilidad de la secuencia: {log_prob_seq:.4f}")
    print(f"Probabilidad de la secuencia: {math.exp(log_prob_seq):.8f}")
    
    # Calcular probabilidades individuales
    print("\nProbabilidades de emisión por palabra:")
    for i, palabra in enumerate(secuencia_palabras):
        print(f"\n  Palabra: '{palabra}'")
        for j, categoria in enumerate(categorias):
            prob = modelo_lenguaje.B[j][indices_palabras[i]]
            print(f"    P('{palabra}' | {categoria}) = {prob:.4f}")

# ============================================
# FUNCIONES AUXILIARES Y VISUALIZACIÓN BÁSICA
# ============================================
def imprimir_matriz(matriz, nombre="Matriz", decimales=4):
    """Imprime una matriz de forma legible"""
    print(f"\n{nombre}:")
    for i, fila in enumerate(matriz):
        print(f"  Fila {i}: ", end="")
        for valor in fila:
            print(f"{valor:.{decimales}f} ", end="")
        print()

def calcular_estadisticas(modelo, n_secuencias=100, longitud=10):
    """Calcula estadísticas básicas del modelo"""
    print("\n" + "=" * 60)
    print("ESTADÍSTICAS DEL MODELO")
    print("=" * 60)
    
    probs = []
    precisiones = []
    
    for _ in range(n_secuencias):
        # Generar secuencia
        estados_reales, observaciones = [], []
        estado_actual = random.choices(range(modelo.n_states), weights=modelo.pi)[0]
        
        for _ in range(longitud):
            estados_reales.append(estado_actual)
            
            obs = random.choices(
                range(modelo.n_observations), 
                weights=modelo.B[estado_actual]
            )[0]
            observaciones.append(obs)
            
            estado_actual = random.choices(
                range(modelo.n_states), 
                weights=modelo.A[estado_actual]
            )[0]
        
        # Calcular probabilidad
        log_prob, _ = modelo.forward(observaciones)
        probs.append(math.exp(log_prob))
        
        # Predecir estados
        estados_predichos, _ = modelo.viterbi(observaciones)
        
        # Calcular precisión
        correctos = sum(1 for r, p in zip(estados_reales, estados_predichos) if r == p)
        precision = correctos / longitud
        precisiones.append(precision)
    
    # Calcular estadísticas
    prob_promedio = sum(probs) / len(probs)
    precision_promedio = sum(precisiones) / len(precisiones)
    
    print(f"Número de secuencias analizadas: {n_secuencias}")
    print(f"Longitud de cada secuencia: {longitud}")
    print(f"\nProbabilidad promedio de secuencias: {prob_promedio:.8f}")
    print(f"Precisión promedio de predicción: {precision_promedio:.2%}")
    
    # Distribución de probabilidades
    print(f"\nDistribución de probabilidades:")
    print(f"  Mínima: {min(probs):.8f}")
    print(f"  Máxima: {max(probs):.8f}")
    print(f"  Mediana: {sorted(probs)[len(probs)//2]:.8f}")

# ============================================
# EJECUCIÓN PRINCIPAL
# ============================================
if __name__ == "__main__":
    print("=" * 70)
    print("MODELOS OCULTOS DE MARKOV - IMPLEMENTACIÓN COMPLETA")
    print("=" * 70)
    print("Este código implementa HMM sin librerías especializadas")
    print("=" * 70)
    
    # Ejecutar ejemplos
    ejemplo_clima()
    ejemplo_adn()
    ejemplo_lenguaje()
    
    print("\n" + "=" * 70)
    print("RESUMEN DE LA IMPLEMENTACIÓN")
    print("=" * 70)
    print("""
    Esta implementación incluye:
    
    1. CLASE HMM COMPLETA:
       - Inicialización aleatoria de parámetros
       - Algoritmo Forward (cálculo de probabilidad)
       - Algoritmo Backward
       - Algoritmo de Viterbi (decodificación)
       - Algoritmo Baum-Welch (entrenamiento)
    
    2. EJEMPLOS PRÁCTICOS:
       - Modelo del clima (3 estados, 3 observaciones)
       - Análisis de ADN (2 estados, 4 observaciones)
       - Modelo de lenguaje (3 estados, 4 observaciones)
    
    3. CARACTERÍSTICAS:
       - Implementación 100% desde cero
       - Sin dependencias de librerías especializadas
       - Cálculos en espacio logarítmico para estabilidad
       - Normalización automática de parámetros
       - Funciones para evaluación y análisis
    
    4. ALGORITMOS IMPLEMENTADOS:
       - Forward: P(O|λ) en O(T·N²)
       - Backward: probabilidades hacia atrás
       - Viterbi: secuencia de estados más probable
       - Baum-Welch: entrenamiento EM
    
    """)
    
    # Opcional: Probar estadísticas con el modelo del clima
    print("\n" + "=" * 70)
    print("EVALUACIÓN ADICIONAL")
    print("=" * 70)
    
    # Crear un modelo simple para evaluación
    modelo_eval = HMM(n_states=2, n_observations=3)
    
    # Configurar parámetros simples
    modelo_eval.pi = [0.7, 0.3]
    modelo_eval.A = [[0.8, 0.2], [0.3, 0.7]]
    modelo_eval.B = [[0.6, 0.3, 0.1], [0.1, 0.3, 0.6]]
    
    # Calcular estadísticas
    calcular_estadisticas(modelo_eval, n_secuencias=50, longitud=8)
    
    print("\n" + "=" * 70)
    print("FIN DEL PROGRAMA")
    print("=" * 70)