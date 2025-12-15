

import random
import time

# ============================================
# CLASE ENTORNO: LABERINTO 4x4
# ============================================
class Laberinto:
    """
    Entorno de laberinto 4x4 para el agente.
    Estados: 0-15 (4x4 grid)
    Acciones: 0=Arriba, 1=Derecha, 2=Abajo, 3=Izquierda
    Recompensas: 
      - Meta: +10
      - Obstáculo: -5
      - Movimiento: -1 (para incentivar llegar rápido)
    """
    
    def __init__(self):
        # Definir el laberinto (0: libre, 1: obstáculo, 2: meta)
        self.grid = [
            [0, 0, 0, 1],
            [0, 1, 0, 1],
            [0, 0, 0, 0],
            [1, 0, 1, 2]  # 2 es la meta en (3,3)
        ]
        
        self.filas = 4
        self.columnas = 4
        self.estado_meta = 15  # (3,3) -> 3*4 + 3 = 15
        
        # Posiciones de obstáculos
        self.obstaculos = [3, 5, 7, 12, 14]  # Posiciones con obstáculos
        
        # Estado inicial aleatorio (no en obstáculo ni meta)
        self.reset()
    
    def reset(self):
        """Reinicia el entorno a un estado inicial aleatorio"""
        estados_validos = []
        for i in range(self.filas):
            for j in range(self.columnas):
                estado = i * self.columnas + j
                if estado not in self.obstaculos and estado != self.estado_meta:
                    estados_validos.append(estado)
        
        self.estado_actual = random.choice(estados_validos)
        self.pasos = 0
        self.terminado = False
        
        return self.estado_actual
    
    def paso(self, accion):
        """
        Ejecuta una acción en el entorno.
        
        Args:
            accion: 0=Arriba, 1=Derecha, 2=Abajo, 3=Izquierda
            
        Returns:
            siguiente_estado, recompensa, terminado
        """
        self.pasos += 1
        
        # Obtener posición actual
        fila = self.estado_actual // self.columnas
        columna = self.estado_actual % self.columnas
        
        # Calcular nueva posición basada en la acción
        if accion == 0:  # Arriba
            nueva_fila = max(0, fila - 1)
            nueva_columna = columna
        elif accion == 1:  # Derecha
            nueva_fila = fila
            nueva_columna = min(self.columnas - 1, columna + 1)
        elif accion == 2:  # Abajo
            nueva_fila = min(self.filas - 1, fila + 1)
            nueva_columna = columna
        elif accion == 3:  # Izquierda
            nueva_fila = fila
            nueva_columna = max(0, columna - 1)
        else:
            # Acción inválida
            return self.estado_actual, -10, True
        
        # Calcular nuevo estado
        siguiente_estado = nueva_fila * self.columnas + nueva_columna
        
        # Verificar si es un obstáculo
        if siguiente_estado in self.obstaculos:
            # Penalización por chocar con obstáculo
            recompensa = -5
            siguiente_estado = self.estado_actual  # Se queda en el mismo lugar
            terminado = False
        elif siguiente_estado == self.estado_meta:
            # ¡Meta alcanzada!
            recompensa = 10
            terminado = True
        else:
            # Movimiento normal
            recompensa = -1
            terminado = False
        
        # Actualizar estado
        self.estado_actual = siguiente_estado
        self.terminado = terminado
        
        # Terminar si se superan los pasos máximos
        if self.pasos >= 100:
            terminado = True
            self.terminado = True
        
        return siguiente_estado, recompensa, terminado
    
    def render(self):
        """Muestra visualmente el laberinto"""
        print("\n" + "=" * 30)
        print("LABERINTO ACTUAL:")
        print("=" * 30)
        
        for i in range(self.filas):
            fila_str = "|"
            for j in range(self.columnas):
                estado = i * self.columnas + j
                
                if estado == self.estado_actual:
                    fila_str += " A |"  # Agente
                elif estado in self.obstaculos:
                    fila_str += " X |"  # Obstáculo
                elif estado == self.estado_meta:
                    fila_str += " M |"  # Meta
                else:
                    fila_str += "   |"
            
            print(fila_str)
            print("-" * 17)
        
        print(f"\nEstado actual: {self.estado_actual}")
        print(f"Posición: ({self.estado_actual//self.columnas}, {self.estado_actual%self.columnas})")
        print(f"Pasos: {self.pasos}")
    
    def get_acciones_validas(self, estado):
        """Obtiene las acciones válidas para un estado dado"""
        acciones_validas = []
        fila = estado // self.columnas
        columna = estado % self.columnas
        
        # Verificar cada dirección
        if fila > 0:  # Arriba
            nuevo_estado = (fila - 1) * self.columnas + columna
            if nuevo_estado not in self.obstaculos:
                acciones_validas.append(0)
        
        if columna < self.columnas - 1:  # Derecha
            nuevo_estado = fila * self.columnas + (columna + 1)
            if nuevo_estado not in self.obstaculos:
                acciones_validas.append(1)
        
        if fila < self.filas - 1:  # Abajo
            nuevo_estado = (fila + 1) * self.columnas + columna
            if nuevo_estado not in self.obstaculos:
                acciones_validas.append(2)
        
        if columna > 0:  # Izquierda
            nuevo_estado = fila * self.columnas + (columna - 1)
            if nuevo_estado not in self.obstaculos:
                acciones_validas.append(3)
        
        return acciones_validas

# ============================================
# CLASE AGENTE Q-LEARNING
# ============================================
class AgenteQLearning:
    """
    Agente que implementa el algoritmo Q-Learning.
    """
    
    def __init__(self, n_estados, n_acciones, alpha=0.1, gamma=0.9, epsilon=0.1):
        """
        Inicializa el agente Q-Learning.
        
        Args:
            n_estados: Número de estados posibles
            n_acciones: Número de acciones posibles
            alpha: Tasa de aprendizaje (0 < alpha <= 1)
            gamma: Factor de descuento (0 < gamma <= 1)
            epsilon: Probabilidad de exploración (0 < epsilon <= 1)
        """
        self.n_estados = n_estados
        self.n_acciones = n_acciones
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        
        # Inicializar tabla Q con ceros
        self.q_table = self._inicializar_q_table()
        
        # Estadísticas
        self.episodios_completados = 0
        self.recompensa_total = 0
        self.pasos_totales = 0
        
        # Historial para análisis
        self.historial_recompensas = []
        self.historial_pasos = []
    
    def _inicializar_q_table(self):
        """Inicializa la tabla Q con valores aleatorios pequeños"""
        q_table = []
        for _ in range(self.n_estados):
            fila = [random.uniform(-0.1, 0.1) for _ in range(self.n_acciones)]
            q_table.append(fila)
        return q_table
    
    def seleccionar_accion(self, estado, acciones_validas):
        """
        Selecciona una acción usando política epsilon-greedy.
        
        Args:
            estado: Estado actual
            acciones_validas: Lista de acciones válidas en este estado
            
        Returns:
            acción seleccionada
        """
        # Si no hay acciones válidas, devolver acción aleatoria
        if not acciones_validas:
            return random.randint(0, self.n_acciones - 1)
        
        # Exploración: acción aleatoria
        if random.random() < self.epsilon:
            return random.choice(acciones_validas)
        
        # Explotación: mejor acción según Q-table
        mejor_accion = acciones_validas[0]
        mejor_valor = self.q_table[estado][mejor_accion]
        
        for accion in acciones_validas[1:]:
            valor = self.q_table[estado][accion]
            if valor > mejor_valor:
                mejor_valor = valor
                mejor_accion = accion
        
        return mejor_accion
    
    def actualizar(self, estado, accion, recompensa, siguiente_estado, terminado):
        """
        Actualiza la tabla Q usando la ecuación de Q-Learning.
        
        Q(s,a) = Q(s,a) + α * [r + γ * max_a' Q(s',a') - Q(s,a)]
        """
        # Obtener el valor Q actual
        q_actual = self.q_table[estado][accion]
        
        if terminado:
            # Si el episodio terminó, no hay futuro
            q_target = recompensa
        else:
            # Calcular el máximo Q del siguiente estado
            q_max_siguiente = max(self.q_table[siguiente_estado])
            
            # Calcular el valor objetivo
            q_target = recompensa + self.gamma * q_max_siguiente
        
        # Actualizar valor Q
        self.q_table[estado][accion] = q_actual + self.alpha * (q_target - q_actual)
    
    def entrenar(self, entorno, episodios=1000, mostrar_cada=100):
        """
        Entrena al agente en el entorno.
        
        Args:
            entorno: Instancia del entorno
            episodios: Número de episodios de entrenamiento
            mostrar_cada: Mostrar progreso cada N episodios
        """
        print("=" * 50)
        print("COMIENZO DEL ENTRENAMIENTO")
        print("=" * 50)
        print(f"Episodios: {episodios}")
        print(f"Alpha (tasa de aprendizaje): {self.alpha}")
        print(f"Gamma (factor de descuento): {self.gamma}")
        print(f"Epsilon (exploración): {self.epsilon}")
        print("=" * 50)
        
        for episodio in range(1, episodios + 1):
            # Reiniciar entorno
            estado = entorno.reset()
            terminado = False
            recompensa_episodio = 0
            pasos_episodio = 0
            
            while not terminado:
                # Obtener acciones válidas
                acciones_validas = entorno.get_acciones_validas(estado)
                
                # Seleccionar acción
                accion = self.seleccionar_accion(estado, acciones_validas)
                
                # Ejecutar acción
                siguiente_estado, recompensa, terminado = entorno.paso(accion)
                
                # Actualizar tabla Q
                self.actualizar(estado, accion, recompensa, siguiente_estado, terminado)
                
                # Actualizar estadísticas
                estado = siguiente_estado
                recompensa_episodio += recompensa
                pasos_episodio += 1
            
            # Actualizar estadísticas globales
            self.episodios_completados += 1
            self.recompensa_total += recompensa_episodio
            self.pasos_totales += pasos_episodio
            
            # Guardar historial
            self.historial_recompensas.append(recompensa_episodio)
            self.historial_pasos.append(pasos_episodio)
            
            # Mostrar progreso
            if episodio % mostrar_cada == 0 or episodio == 1:
                recompensa_promedio = sum(self.historial_recompensas[-mostrar_cada:]) / min(mostrar_cada, episodio)
                pasos_promedio = sum(self.historial_pasos[-mostrar_cada:]) / min(mostrar_cada, episodio)
                
                print(f"Episodio {episodio:4d} | "
                      f"Recompensa: {recompensa_episodio:6.1f} | "
                      f"Pasos: {pasos_episodio:3d} | "
                      f"Promedio (últimos {mostrar_cada}): "
                      f"Recompensa: {recompensa_promedio:6.2f}, "
                      f"Pasos: {pasos_promedio:5.1f}")
        
        print("=" * 50)
        print("ENTRENAMIENTO COMPLETADO")
        print("=" * 50)
    
    def get_politica_optima(self):
        """Obtiene la política óptima aprendida"""
        politica = []
        
        for estado in range(self.n_estados):
            # Encontrar la acción con mayor valor Q
            mejor_accion = 0
            mejor_valor = self.q_table[estado][0]
            
            for accion in range(1, self.n_acciones):
                if self.q_table[estado][accion] > mejor_valor:
                    mejor_valor = self.q_table[estado][accion]
                    mejor_accion = accion
            
            politica.append(mejor_accion)
        
        return politica
    
    def mostrar_q_table(self, max_estados=16):
        """Muestra la tabla Q de forma legible"""
        print("\n" + "=" * 50)
        print("TABLA Q (primeros estados)")
        print("=" * 50)
        
        acciones_nombres = ["Arriba", "Derecha", "Abajo", "Izquierda"]
        
        for estado in range(min(max_estados, self.n_estados)):
            fila = estado // 4
            columna = estado % 4
            
            print(f"\nEstado {estado:2d} ({fila},{columna}):")
            for accion in range(self.n_acciones):
                valor = self.q_table[estado][accion]
                print(f"  {acciones_nombres[accion]:10s}: {valor:7.3f}", end="")
            
            # Mostrar mejor acción
            mejor_accion = max(range(self.n_acciones), key=lambda a: self.q_table[estado][a])
            print(f"\n  Mejor acción: {acciones_nombres[mejor_accion]}")
    
    def mostrar_estadisticas(self):
        """Muestra estadísticas del entrenamiento"""
        print("\n" + "=" * 50)
        print("ESTADÍSTICAS DEL ENTRENAMIENTO")
        print("=" * 50)
        
        if not self.historial_recompensas:
            print("No hay datos de entrenamiento.")
            return
        
        # Calcular estadísticas
        total_episodios = len(self.historial_recompensas)
        recompensa_promedio = self.recompensa_total / total_episodios
        pasos_promedio = self.pasos_totales / total_episodios
        
        # Encontrar mejor y peor episodio
        mejor_recompensa = max(self.historial_recompensas)
        peor_recompensa = min(self.historial_recompensas)
        mejor_episodio = self.historial_recompensas.index(mejor_recompensa) + 1
        peor_episodio = self.historial_recompensas.index(peor_recompensa) + 1
        
        print(f"Episodios completados: {total_episodios}")
        print(f"Recompensa total acumulada: {self.recompensa_total:.2f}")
        print(f"Recompensa promedio por episodio: {recompensa_promedio:.2f}")
        print(f"Pasos promedio por episodio: {pasos_promedio:.1f}")
        print(f"\nMejor episodio: #{mejor_episodio} con recompensa {mejor_recompensa:.2f}")
        print(f"Peor episodio: #{peor_episodio} con recompensa {peor_recompensa:.2f}")
        
        # Análisis de convergencia
        if total_episodios > 100:
            primeras_100 = sum(self.historial_recompensas[:100]) / 100
            ultimas_100 = sum(self.historial_recompensas[-100:]) / 100
            mejora = ultimas_100 - primeras_100
            print(f"\nConvergencia:")
            print(f"  Primeros 100 episodios: {primeras_100:.2f} recompensa promedio")
            print(f"  Últimos 100 episodios: {ultimas_100:.2f} recompensa promedio")
            print(f"  Mejora: {mejora:.2f} ({mejora/primeras_100*100:.1f}%)")

# ============================================
# DEMOSTRACIÓN: ENTRENAMIENTO Y PRUEBA
# ============================================
def demostracion_entrenamiento():
    """Demuestra el entrenamiento completo del agente"""
    print("=" * 70)
    print("DEMOSTRACIÓN: Q-LEARNING EN LABERINTO")
    print("=" * 70)
    
    # Crear entorno y agente
    entorno = Laberinto()
    agente = AgenteQLearning(
        n_estados=16,  # 4x4 = 16 estados
        n_acciones=4,  # 4 direcciones
        alpha=0.1,     # Tasa de aprendizaje
        gamma=0.9,     # Factor de descuento
        epsilon=0.2    # Exploración inicial
    )
    
    # Mostrar entorno inicial
    print("\nENTORNO INICIAL:")
    entorno.render()
    
    # Entrenar agente
    print("\nINICIANDO ENTRENAMIENTO...")
    agente.entrenar(entorno, episodios=500, mostrar_cada=50)
    
    # Mostrar resultados
    agente.mostrar_estadisticas()
    
    # Mostrar política aprendida
    print("\n" + "=" * 50)
    print("POLÍTICA ÓPTIMA APRENDIDA")
    print("=" * 50)
    
    politica = agente.get_politica_optima()
    direcciones = ["↑", "→", "↓", "←"]
    
    print("\nMapa de políticas (mejor acción por estado):")
    print("-" * 25)
    
    for fila in range(4):
        fila_str = "|"
        for columna in range(4):
            estado = fila * 4 + columna
            
            if estado in entorno.obstaculos:
                fila_str += " X |"
            elif estado == entorno.estado_meta:
                fila_str += " M |"
            else:
                accion = politica[estado]
                fila_str += f" {direcciones[accion]} |"
        
        print(fila_str)
        print("-" * 25)
    
    # Mostrar tabla Q (resumida)
    agente.mostrar_q_table(max_estados=8)
    
    return entorno, agente

# ============================================
# PRUEBA DEL AGENTE ENTRENADO
# ============================================
def probar_agente(entorno, agente, episodios_prueba=10):
    """Prueba el agente entrenado sin exploración"""
    print("\n" + "=" * 70)
    print("PRUEBA DEL AGENTE ENTRENADO (sin exploración)")
    print("=" * 70)
    
    # Guardar epsilon original y ponerlo a 0 (sin exploración)
    epsilon_original = agente.epsilon
    agente.epsilon = 0.0
    
    resultados = []
    
    for i in range(episodios_prueba):
        print(f"\n--- Prueba {i+1} ---")
        
        estado = entorno.reset()
        terminado = False
        recompensa_total = 0
        pasos = 0
        
        # Mostrar posición inicial
        print(f"Inicio: estado {estado} = ({estado//4}, {estado%4})")
        
        while not terminado:
            # Obtener acciones válidas
            acciones_validas = entorno.get_acciones_validas(estado)
            
            # Seleccionar mejor acción (explotación pura)
            accion = agente.seleccionar_accion(estado, acciones_validas)
            
            # Ejecutar acción
            siguiente_estado, recompensa, terminado = entorno.paso(accion)
            
            # Mostrar paso
            direcciones = ["Arriba", "Derecha", "Abajo", "Izquierda"]
            print(f"  Paso {pasos+1}: {direcciones[accion]} -> "
                  f"Estado {siguiente_estado}, Recompensa: {recompensa}")
            
            # Actualizar
            estado = siguiente_estado
            recompensa_total += recompensa
            pasos += 1
        
        resultados.append((recompensa_total, pasos))
        print(f"Resultado: Recompensa total = {recompensa_total}, Pasos = {pasos}")
        
        if i == 0:  # Mostrar el laberinto solo en la primera prueba
            entorno.render()
    
    # Restaurar epsilon original
    agente.epsilon = epsilon_original
    
    # Análisis de resultados
    print("\n" + "=" * 50)
    print("ANÁLISIS DE RESULTADOS DE PRUEBA")
    print("=" * 50)
    
    recompensas = [r for r, _ in resultados]
    pasos_lista = [p for _, p in resultados]
    
    recompensa_promedio = sum(recompensas) / len(recompensas)
    pasos_promedio = sum(pasos_lista) / len(pasos_lista)
    
    print(f"Pruebas realizadas: {episodios_prueba}")
    print(f"Recompensa promedio: {recompensa_promedio:.2f}")
    print(f"Pasos promedio: {pasos_promedio:.1f}")
    
    # Eficiencia (recompensa por paso)
    if pasos_promedio > 0:
        eficiencia = recompensa_promedio / pasos_promedio
        print(f"Eficiencia (recompensa/paso): {eficiencia:.3f}")
    
    # Tasa de éxito
    exitos = sum(1 for r in recompensas if r > 0)
    tasa_exito = exitos / episodios_prueba * 100
    print(f"Tasa de éxito: {tasa_exito:.1f}%")

# ============================================
# EXPERIMENTACIÓN CON HIPERPARÁMETROS
# ============================================
def experimentar_hiperparametros():
    """Experimentos con diferentes valores de hiperparámetros"""
    print("\n" + "=" * 70)
    print("EXPERIMENTACIÓN CON HIPERPARÁMETROS")
    print("=" * 70)
    
    # Configuraciones a probar
    configuraciones = [
        {"alpha": 0.1, "gamma": 0.9, "epsilon": 0.2, "nombre": "Configuración Base"},
        {"alpha": 0.3, "gamma": 0.9, "epsilon": 0.2, "nombre": "Alta Tasa de Aprendizaje"},
        {"alpha": 0.05, "gamma": 0.9, "epsilon": 0.2, "nombre": "Baja Tasa de Aprendizaje"},
        {"alpha": 0.1, "gamma": 0.95, "epsilon": 0.2, "nombre": "Alto Factor de Descuento"},
        {"alpha": 0.1, "gamma": 0.8, "epsilon": 0.2, "nombre": "Bajo Factor de Descuento"},
        {"alpha": 0.1, "gamma": 0.9, "epsilon": 0.4, "nombre": "Alta Exploración"},
        {"alpha": 0.1, "gamma": 0.9, "epsilon": 0.05, "nombre": "Baja Exploración"},
    ]
    
    resultados = []
    
    for config in configuraciones:
        print(f"\n\n{config['nombre']}:")
        print(f"  Alpha: {config['alpha']}, Gamma: {config['gamma']}, Epsilon: {config['epsilon']}")
        print("-" * 50)
        
        # Crear entorno y agente con esta configuración
        entorno = Laberinto()
        agente = AgenteQLearning(
            n_estados=16,
            n_acciones=4,
            alpha=config['alpha'],
            gamma=config['gamma'],
            epsilon=config['epsilon']
        )
        
        # Entrenamiento rápido (100 episodios)
        agente.entrenar(entorno, episodios=100, mostrar_cada=100)
        
        # Prueba (5 episodios)
        epsilon_original = agente.epsilon
        agente.epsilon = 0.0  # Sin exploración para la prueba
        
        recompensas_prueba = []
        for _ in range(5):
            estado = entorno.reset()
            terminado = False
            recompensa_total = 0
            
            while not terminado:
                acciones_validas = entorno.get_acciones_validas(estado)
                accion = agente.seleccionar_accion(estado, acciones_validas)
                estado, recompensa, terminado = entorno.paso(accion)
                recompensa_total += recompensa
            
            recompensas_prueba.append(recompensa_total)
        
        agente.epsilon = epsilon_original
        
        # Calcular estadísticas
        recompensa_promedio = sum(recompensas_prueba) / len(recompensas_prueba)
        exitos = sum(1 for r in recompensas_prueba if r > 0)
        
        resultados.append({
            "configuracion": config['nombre'],
            "alpha": config['alpha'],
            "gamma": config['gamma'],
            "epsilon": config['epsilon'],
            "recompensa_promedio": recompensa_promedio,
            "tasa_exito": exitos / 5 * 100
        })
        
        print(f"  Recompensa promedio en prueba: {recompensa_promedio:.2f}")
        print(f"  Tasa de éxito: {exitos/5*100:.1f}%")
    
    # Mostrar comparativa
    print("\n" + "=" * 70)
    print("COMPARATIVA DE CONFIGURACIONES")
    print("=" * 70)
    
    print("\nConfiguración más exitosa:")
    mejor = max(resultados, key=lambda x: x['recompensa_promedio'])
    print(f"  {mejor['configuracion']}")
    print(f"  Alpha: {mejor['alpha']}, Gamma: {mejor['gamma']}, Epsilon: {mejor['epsilon']}")
    print(f"  Recompensa promedio: {mejor['recompensa_promedio']:.2f}")
    print(f"  Tasa de éxito: {mejor['tasa_exito']:.1f}%")
    
    return resultados

# ============================================
# SIMULACIÓN INTERACTIVA
# ============================================
def simulacion_interactiva():
    """Permite al usuario interactuar con el agente entrenado"""
    print("\n" + "=" * 70)
    print("SIMULACIÓN INTERACTIVA")
    print("=" * 70)
    
    # Entrenar un agente rápido
    entorno = Laberinto()
    agente = AgenteQLearning(n_estados=16, n_acciones=4)
    
    print("Entrenando agente rápidamente...")
    agente.entrenar(entorno, episodios=200, mostrar_cada=200)
    
    # Modo interactivo
    while True:
        print("\n" + "=" * 50)
        print("MENÚ INTERACTIVO")
        print("=" * 50)
        print("1. Ver laberinto actual")
        print("2. Hacer que el agente resuelva desde estado actual")
        print("3. Reiniciar laberinto")
        print("4. Mover manualmente")
        print("5. Mostrar política aprendida")
        print("6. Salir")
        
        opcion = input("\nSeleccione una opción (1-6): ")
        
        if opcion == "1":
            entorno.render()
        
        elif opcion == "2":
            print("\nAgente resolviendo laberinto...")
            estado = entorno.estado_actual
            terminado = False
            pasos = 0
            
            while not terminado:
                # Mostrar paso
                print(f"\nPaso {pasos+1}:")
                entorno.render()
                
                # Obtener acciones válidas
                acciones_validas = entorno.get_acciones_validas(estado)
                
                # Seleccionar mejor acción
                accion = agente.seleccionar_accion(estado, acciones_validas)
                
                # Ejecutar acción
                siguiente_estado, recompensa, terminado = entorno.paso(accion)
                
                # Mostrar acción
                direcciones = ["Arriba", "Derecha", "Abajo", "Izquierda"]
                print(f"Acción: {direcciones[accion]}")
                print(f"Recompensa: {recompensa}")
                
                estado = siguiente_estado
                pasos += 1
                
                # Pequeña pausa para visualización
                time.sleep(0.5)
            
            print(f"\n¡Meta alcanzada en {pasos} pasos!")
        
        elif opcion == "3":
            entorno.reset()
            print("\nLaberinto reiniciado.")
            entorno.render()
        
        elif opcion == "4":
            print("\nControles manuales:")
            print("w: Arriba")
            print("d: Derecha")
            print("s: Abajo")
            print("a: Izquierda")
            print("q: Volver al menú")
            
            while True:
                entorno.render()
                comando = input("\nDirección (w/a/s/d/q): ").lower()
                
                if comando == "q":
                    break
                elif comando == "w":
                    accion = 0
                elif comando == "d":
                    accion = 1
                elif comando == "s":
                    accion = 2
                elif comando == "a":
                    accion = 3
                else:
                    print("Comando inválido")
                    continue
                
                _, recompensa, terminado = entorno.paso(accion)
                print(f"Recompensa: {recompensa}")
                
                if terminado:
                    print("¡Has alcanzado la meta!")
                    break
        
        elif opcion == "5":
            politica = agente.get_politica_optima()
            direcciones = ["↑", "→", "↓", "←"]
            
            print("\nMapa de políticas aprendidas:")
            print("-" * 25)
            
            for fila in range(4):
                fila_str = "|"
                for columna in range(4):
                    estado = fila * 4 + columna
                    
                    if estado in entorno.obstaculos:
                        fila_str += " X |"
                    elif estado == entorno.estado_meta:
                        fila_str += " M |"
                    else:
                        accion = politica[estado]
                        fila_str += f" {direcciones[accion]} |"
                
                print(fila_str)
                print("-" * 25)
        
        elif opcion == "6":
            print("\nSaliendo de la simulación interactiva.")
            break
        
        else:
            print("\nOpción inválida. Intente de nuevo.")

# ============================================
# EJECUCIÓN PRINCIPAL
# ============================================
if __name__ == "__main__":
    print("=" * 80)
    print("APRENDIZAJE POR REFUERZO - Q-LEARNING")
    print("=" * 80)
    print("Problema: Agente en laberinto 4x4")
    print("Implementación 100% desde cero sin librerías especializadas")
    print("=" * 80)
    
    # Menú principal
    while True:
        print("\n" + "=" * 50)
        print("MENÚ PRINCIPAL")
        print("=" * 50)
        print("1. Demostración completa de entrenamiento")
        print("2. Experimentar con hiperparámetros")
        print("3. Simulación interactiva")
        print("4. Ejecutar todo el proceso paso a paso")
        print("5. Salir")
        
        opcion = input("\nSeleccione una opción (1-5): ")
        
        if opcion == "1":
            # Demostración básica
            entorno, agente = demostracion_entrenamiento()
            probar_agente(entorno, agente, episodios_prueba=5)
        
        elif opcion == "2":
            # Experimentación
            experimentar_hiperparametros()
        
        elif opcion == "3":
            # Simulación interactiva
            simulacion_interactiva()
        
        elif opcion == "4":
            # Proceso completo paso a paso
            print("\n" + "=" * 70)
            print("PROCESO COMPLETO PASO A PASO")
            print("=" * 70)
            
            # Paso 1: Crear entorno
            print("\nPASO 1: Creando entorno de laberinto 4x4...")
            entorno = Laberinto()
            entorno.render()
            
            # Paso 2: Crear agente
            print("\nPASO 2: Creando agente Q-Learning...")
            agente = AgenteQLearning(n_estados=16, n_acciones=4)
            print(f"Tamaño de tabla Q: {len(agente.q_table)} estados x {len(agente.q_table[0])} acciones")
            
            # Paso 3: Entrenamiento
            print("\nPASO 3: Entrenando agente...")
            agente.entrenar(entorno, episodios=300, mostrar_cada=100)
            
            # Paso 4: Mostrar resultados
            print("\nPASO 4: Analizando resultados...")
            agente.mostrar_estadisticas()
            
            # Paso 5: Probar agente
            print("\nPASO 5: Probando agente entrenado...")
            probar_agente(entorno, agente, episodios_prueba=5)
            
            # Paso 6: Mostrar política aprendida
            print("\nPASO 6: Mostrando política óptima aprendida...")
            politica = agente.get_politica_optima()
            
            direcciones = ["↑", "→", "↓", "←"]
            print("\nMapa de direcciones óptimas:")
            print("-" * 25)
            
            for fila in range(4):
                fila_str = "|"
                for columna in range(4):
                    estado = fila * 4 + columna
                    
                    if estado in entorno.obstaculos:
                        fila_str += " X |"
                    elif estado == entorno.estado_meta:
                        fila_str += " M |"
                    else:
                        accion = politica[estado]
                        fila_str += f" {direcciones[accion]} |"
                
                print(fila_str)
                print("-" * 25)
        
        elif opcion == "5":
            print("\n" + "=" * 50)
            print("FIN DEL PROGRAMA")
            print("=" * 50)
            break
        
        else:
            print("\nOpción inválida. Intente de nuevo.")
    
    # Resumen final
    print("\n" + "=" * 80)
    print("RESUMEN DE LA IMPLEMENTACIÓN Q-LEARNING")
    print("=" * 80)
    print("""
    Esta implementación incluye:
    
    1. ENTORNO DE LABERINTO 4x4:
       - Estados discretos (0-15)
       - Acciones: 4 direcciones
       - Recompensas diferenciadas
       - Obstáculos y meta
    
    2. AGENTE Q-LEARNING COMPLETO:
       - Tabla Q inicializada
       - Política epsilon-greedy
       - Actualización Q(s,a) = Q(s,a) + α[r + γ max Q(s',a') - Q(s,a)]
       - Manejo de acciones válidas
    
    3. CARACTERÍSTICAS AVANZADAS:
       - Entrenamiento con estadísticas
       - Prueba sin exploración
       - Visualización de resultados
       - Experimentación con hiperparámetros
       - Simulación interactiva
    
    4. ANÁLISIS Y VISUALIZACIÓN:
       - Tabla Q y política óptima
       - Estadísticas de rendimiento
       - Convergencia del aprendizaje
       - Comparativa de configuraciones
    
    HIPERPARÁMETROS PRINCIPALES:
       - α (alpha): Tasa de aprendizaje (0.1)
       - γ (gamma): Factor de descuento (0.9)
       - ε (epsilon): Probabilidad de exploración (0.2)
    
    APLICACIONES PRÁCTICAS:
       - Juegos simples
       - Navegación de robots
       - Sistemas de recomendación
       - Control de procesos
    """)