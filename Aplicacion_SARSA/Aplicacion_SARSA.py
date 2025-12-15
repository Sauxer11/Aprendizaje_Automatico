"""
APRENDIZAJE POR REFUERZO - ALGORITMO SARSA CORREGIDO
Implementación optimizada sin bucles y con recompensas de un solo uso
"""

import random
import math

class LaberintoCorregido:
    """Laberinto 4x4 optimizado SIN recompensas que reaparecen"""
    
    def __init__(self):
        self.filas = 4
        self.columnas = 4
        
        # Meta fija
        self.estado_meta = 15  # (3,3)
        
        # Obstáculos simples
        self.obstaculos = [5, 7, 10]  # Posiciones con obstáculos
        
        # Estado inicial fijo
        self.reset()
    
    def reset(self):
        """Reinicia al estado inicial (0,0)"""
        self.estado_actual = 0  # (0,0)
        self.pasos = 0
        self.terminado = False
        self.visitados = set()  # Para evitar bucles
        self.visitados.add(0)
        return self.estado_actual
    
    def paso(self, accion):
        """Ejecuta una acción - SIN recompensas que reaparecen"""
        self.pasos += 1
        
        # Posición actual
        fila = self.estado_actual // self.columnas
        columna = self.estado_actual % self.columnas
        
        # Movimiento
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
            return self.estado_actual, -10, True
        
        siguiente_estado = nueva_fila * self.columnas + nueva_columna
        
        # Recompensas optimizadas - SIN bucles
        if siguiente_estado in self.obstaculos:
            recompensa = -3  # Penalización menor
            siguiente_estado = self.estado_actual  # No se mueve
            terminado = False
        elif siguiente_estado == self.estado_meta:
            # Bonus por llegar rápido
            bonus = max(0, 20 - self.pasos)
            recompensa = 50 + bonus  # Recompensa base + bonus por velocidad
            terminado = True
        else:
            # Penalización por paso y por visitar estados repetidos
            if siguiente_estado in self.visitados:
                recompensa = -2  # Penalización por volver
            else:
                recompensa = -1  # Penalización normal
            
            # Bonus por acercarse a la meta
            fila_actual = self.estado_actual // self.columnas
            col_actual = self.estado_actual % self.columnas
            fila_sig = siguiente_estado // self.columnas
            col_sig = siguiente_estado % self.columnas
            
            distancia_actual = abs(3 - fila_actual) + abs(3 - col_actual)
            distancia_sig = abs(3 - fila_sig) + abs(3 - col_sig)
            
            if distancia_sig < distancia_actual:
                recompensa += 1  # Bonus por acercarse
            
            terminado = False
        
        # Actualizar estado y visitados
        self.estado_actual = siguiente_estado
        self.visitados.add(siguiente_estado)
        self.terminado = terminado
        
        # Límite de pasos más estricto
        if self.pasos >= 15:  # Solo 15 pasos máximo
            if self.estado_actual != self.estado_meta:
                recompensa = -10  # Penalización fuerte por no llegar
            terminado = True
            self.terminado = True
        
        return siguiente_estado, recompensa, terminado
    
    def get_acciones_validas(self, estado):
        """Devuelve acciones válidas para un estado"""
        acciones = []
        fila = estado // self.columnas
        columna = estado % self.columnas
        
        # Verificar cada dirección
        if fila > 0:  # Arriba
            nuevo = (fila - 1) * self.columnas + columna
            if nuevo not in self.obstaculos:
                acciones.append(0)
        
        if columna < self.columnas - 1:  # Derecha
            nuevo = fila * self.columnas + (columna + 1)
            if nuevo not in self.obstaculos:
                acciones.append(1)
        
        if fila < self.filas - 1:  # Abajo
            nuevo = (fila + 1) * self.columnas + columna
            if nuevo not in self.obstaculos:
                acciones.append(2)
        
        if columna > 0:  # Izquierda
            nuevo = fila * self.columnas + (columna - 1)
            if nuevo not in self.obstaculos:
                acciones.append(3)
        
        return acciones
    
    def mostrar(self):
        """Muestra el laberinto actual"""
        print("\nLaberinto 4x4:")
        print("  Meta: (3,3) - Estado 15")
        print("  Obstáculos: Estados 5, 7, 10")
        print()
        
        for i in range(self.filas):
            for j in range(self.columnas):
                estado = i * self.columnas + j
                if estado == self.estado_actual:
                    print(" A ", end="")
                elif estado == self.estado_meta:
                    print(" M ", end="")
                elif estado in self.obstaculos:
                    print(" X ", end="")
                else:
                    print(" . ", end="")
            print()
        
        print(f"\nEstado actual: {self.estado_actual} ({self.estado_actual//4},{self.estado_actual%4})")
        print(f"Pasos: {self.pasos}")
        print(f"Estados visitados: {len(self.visitados)}")

class AgenteSARSACorregido:
    """Agente SARSA corregido para evitar bucles"""
    
    def __init__(self, n_estados=16, n_acciones=4, alpha=0.2, gamma=0.95, epsilon=0.3):
        self.n_estados = n_estados
        self.n_acciones = n_acciones
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        
        # Inicializar Q-table con valores optimistas pero no exagerados
        self.q_table = [[0.5 for _ in range(n_acciones)] for _ in range(n_estados)]
        
        # Penalizar obstáculos desde el inicio
        for obstaculo in [5, 7, 10]:
            for accion in range(n_acciones):
                self.q_table[obstaculo][accion] = -5.0
        
        # Premiar la meta desde el inicio
        for accion in range(n_acciones):
            self.q_table[15][accion] = 50.0
        
        # Historial
        self.historial_recompensas = []
        self.historial_pasos = []
    
    def seleccionar_accion(self, estado, acciones_validas):
        """Selección epsilon-greedy con preferencia por acciones no exploradas"""
        if not acciones_validas:
            return random.choice(range(self.n_acciones))
        
        # Exploración con probabilidad epsilon
        if random.random() < self.epsilon:
            return random.choice(acciones_validas)
        
        # Explotación: elegir la mejor acción
        mejor_accion = acciones_validas[0]
        mejor_valor = self.q_table[estado][mejor_accion]
        
        for accion in acciones_validas[1:]:
            valor = self.q_table[estado][accion]
            if valor > mejor_valor:
                mejor_valor = valor
                mejor_accion = accion
        
        return mejor_accion
    
    def actualizar_sarsa(self, estado, accion, recompensa, siguiente_estado, siguiente_accion, terminado):
        """Actualización SARSA con límites para evitar valores extremos"""
        q_actual = self.q_table[estado][accion]
        
        if terminado:
            q_siguiente = 0
        else:
            q_siguiente = self.q_table[siguiente_estado][siguiente_accion]
        
        # Calcular nuevo valor
        nuevo_valor = q_actual + self.alpha * (recompensa + self.gamma * q_siguiente - q_actual)
        
        # Limitar valores extremos
        if estado == 15:  # Meta
            self.q_table[estado][accion] = min(max(nuevo_valor, 40.0), 100.0)
        elif estado in [5, 7, 10]:  # Obstáculos
            self.q_table[estado][accion] = min(max(nuevo_valor, -10.0), 0.0)
        else:
            self.q_table[estado][accion] = min(max(nuevo_valor, -5.0), 30.0)
    
    def entrenar_episodio(self, entorno):
        """Entrena un episodio completo con control de bucles"""
        estado = entorno.reset()
        acciones_validas = entorno.get_acciones_validas(estado)
        accion = self.seleccionar_accion(estado, acciones_validas)
        
        terminado = False
        recompensa_total = 0
        pasos = 0
        estados_visitados = [estado]
        
        while not terminado:
            # Ejecutar acción
            siguiente_estado, recompensa, terminado = entorno.paso(accion)
            recompensa_total += recompensa
            pasos += 1
            estados_visitados.append(siguiente_estado)
            
            # Penalizar bucles explícitamente
            if estados_visitados.count(siguiente_estado) > 2:
                recompensa -= 5  # Penalización extra por bucles
            
            # Seleccionar siguiente acción
            if not terminado:
                siguientes_acciones = entorno.get_acciones_validas(siguiente_estado)
                siguiente_accion = self.seleccionar_accion(siguiente_estado, siguientes_acciones)
            else:
                siguiente_accion = 0
            
            # Actualizar Q-table
            self.actualizar_sarsa(estado, accion, recompensa, siguiente_estado, siguiente_accion, terminado)
            
            # Avanzar
            estado = siguiente_estado
            accion = siguiente_accion
            acciones_validas = entorno.get_acciones_validas(estado) if not terminado else []
        
        # Guardar estadísticas
        self.historial_recompensas.append(recompensa_total)
        self.historial_pasos.append(pasos)
        
        # Reducir epsilon más rápido al principio
        if self.epsilon > 0.05:
            self.epsilon *= 0.97
        
        return recompensa_total, pasos
    
    def entrenar(self, entorno, episodios=100):
        """Entrenamiento principal optimizado"""
        print("\n" + "="*50)
        print("ENTRENAMIENTO SARSA - VERSIÓN CORREGIDA")
        print("="*50)
        print("Configuración:")
        print(f"  Alpha (aprendizaje): {self.alpha}")
        print(f"  Gamma (descuento): {self.gamma}")
        print(f"  Epsilon (exploración inicial): {self.epsilon}")
        print(f"  Episodios: {episodios}")
        print("="*50)
        
        mejores_resultados = []
        
        for episodio in range(1, episodios + 1):
            recompensa, pasos = self.entrenar_episodio(entorno)
            
            # Guardar buenos resultados
            if recompensa > 40:  # Si llegó a la meta con buen bonus
                mejores_resultados.append((episodio, recompensa, pasos))
            
            # Mostrar progreso
            if episodio % 20 == 0 or episodio == 1 or episodio == episodios:
                # Calcular estadísticas de los últimos episodios
                inicio = max(0, len(self.historial_recompensas) - 20)
                ventana = min(20, len(self.historial_recompensas) - inicio)
                
                if ventana > 0:
                    prom_recompensa = sum(self.historial_recompensas[inicio:]) / ventana
                    prom_pasos = sum(self.historial_pasos[inicio:]) / ventana
                    exitos = sum(1 for r in self.historial_recompensas[inicio:] if r > 40)
                    
                    print(f"Episodio {episodio:3d}: "
                          f"Recompensa: {recompensa:6.1f}, "
                          f"Pasos: {pasos:2d}, "
                          f"ε: {self.epsilon:.3f}, "
                          f"Promedio: {prom_recompensa:5.1f}, "
                          f"Éxitos: {exitos}/{ventana}")
        
        print("\n" + "="*50)
        print("ENTRENAMIENTO COMPLETADO")
        print("="*50)
        
        # Mostrar mejores episodios
        if mejores_resultados:
            print("\nMEJORES RESULTADOS:")
            mejores_resultados.sort(key=lambda x: (-x[1], x[2]))  # Ordenar por recompensa, luego pasos
            
            for i, (ep, rec, pas) in enumerate(mejores_resultados[:5], 1):
                print(f"{i}. Episodio {ep}: Recompensa {rec:.1f}, Pasos {pas}")
    
    def obtener_politica(self):
        """Obtiene la política óptima aprendida"""
        politica = []
        for estado in range(self.n_estados):
            mejor_accion = 0
            mejor_valor = self.q_table[estado][0]
            
            for accion in range(1, self.n_acciones):
                if self.q_table[estado][accion] > mejor_valor:
                    mejor_valor = self.q_table[estado][accion]
                    mejor_accion = accion
            
            politica.append(mejor_accion)
        
        return politica
    
    def probar_agente(self, entorno, pruebas=10):
        """Prueba el agente entrenado sin exploración"""
        print("\n" + "="*50)
        print("PRUEBA DEL AGENTE ENTRENADO")
        print("="*50)
        
        epsilon_original = self.epsilon
        self.epsilon = 0.0  # Sin exploración
        
        resultados = []
        
        for prueba in range(pruebas):
            estado = entorno.reset()
            terminado = False
            recompensa_total = 0
            pasos = 0
            camino = [estado]
            
            while not terminado and pasos < 10:  # Máximo 10 pasos en prueba
                acciones_validas = entorno.get_acciones_validas(estado)
                politica = self.obtener_politica()
                accion = politica[estado]
                
                # Si la acción no es válida, elegir una aleatoria
                if accion not in acciones_validas:
                    accion = random.choice(acciones_validas) if acciones_validas else 0
                
                estado, recompensa, terminado = entorno.paso(accion)
                recompensa_total += recompensa
                pasos += 1
                camino.append(estado)
            
            resultados.append((recompensa_total, pasos, camino))
            
            if prueba == 0:  # Mostrar solo la primera prueba
                print(f"\nPrueba 1:")
                print(f"  Pasos: {pasos}, Recompensa: {recompensa_total:.1f}")
                print(f"  Camino: {' -> '.join(map(str, camino))}")
                
                # Mostrar camino en grid
                print("\n  Visualización:")
                for i in range(4):
                    for j in range(4):
                        estado = i * 4 + j
                        if estado in camino:
                            indice = camino.index(estado)
                            print(f"{indice:2d} ", end="")
                        elif estado == entorno.estado_meta:
                            print(" M ", end="")
                        elif estado in entorno.obstaculos:
                            print(" X ", end="")
                        else:
                            print(" . ", end="")
                    print()
        
        # Restaurar epsilon
        self.epsilon = epsilon_original
        
        # Estadísticas
        recompensas = [r for r, p, c in resultados]
        pasos_lista = [p for r, p, c in resultados]
        
        print(f"\nRESUMEN DE {pruebas} PRUEBAS:")
        print(f"  Recompensa promedio: {sum(recompensas)/len(recompensas):.1f}")
        print(f"  Pasos promedio: {sum(pasos_lista)/len(pasos_lista):.1f}")
        
        # Contar éxitos (llegar a la meta)
        exitos = sum(1 for r, p, c in resultados if c[-1] == 15)
        print(f"  Tasa de éxito: {exitos/pruebas*100:.0f}%")
        
        # Mostrar el mejor camino
        if resultados:
            mejor = max(resultados, key=lambda x: x[0])
            print(f"\nMejor prueba: Recompensa {mejor[0]:.1f}, Pasos {mejor[1]}")
    
    def mostrar_politica(self, entorno):
        """Muestra la política aprendida"""
        print("\n" + "="*50)
        print("POLÍTICA ÓPTIMA APRENDIDA")
        print("="*50)
        
        politica = self.obtener_politica()
        direcciones = ["↑", "→", "↓", "←"]
        
        print("\nMapa de direcciones óptimas:")
        for i in range(4):
            for j in range(4):
                estado = i * 4 + j
                if estado == entorno.estado_meta:
                    print(" M ", end="")
                elif estado in entorno.obstaculos:
                    print(" X ", end="")
                else:
                    print(f" {direcciones[politica[estado]]} ", end="")
            print()
        
        # Mostrar valores Q para estados clave
        print("\nValores Q para estados importantes:")
        estados_clave = [0, 4, 8, 9, 13, 14, 15]
        for estado in estados_clave:
            fila = estado // 4
            col = estado % 4
            print(f"Estado {estado} ({fila},{col}): {[f'{v:.1f}' for v in self.q_table[estado]]}")

def demostracion_rapida():
    """Demostración rápida y efectiva"""
    print("="*60)
    print("SARSA - IMPLEMENTACIÓN CORREGIDA")
    print("="*60)
    print("Laberinto 4x4 - Meta en (3,3)")
    print("Obstáculos en estados 5, 7, 10")
    print("Inicio en (0,0)")
    print("="*60)
    
    # Crear entorno y agente
    entorno = LaberintoCorregido()
    agente = AgenteSARSACorregido(
        alpha=0.2,    # Alta tasa de aprendizaje
        gamma=0.95,   # Alto factor de descuento
        epsilon=0.3   # Exploración inicial moderada
    )
    
    # Mostrar laberinto inicial
    print("\nLABERINTO INICIAL:")
    entorno.mostrar()
    
    # Entrenamiento rápido
    print("\nINICIANDO ENTRENAMIENTO...")
    agente.entrenar(entorno, episodios=80)
    
    # Probar agente
    agente.probar_agente(entorno, pruebas=10)
    
    # Mostrar política
    agente.mostrar_politica(entorno)
    
    # Explicación
    print("\n" + "="*50)
    print("CÓMO SE EVITARON LOS BUCLES:")
    print("="*50)
    print("1. Recompensas de un solo uso")
    print("2. Penalización por estados repetidos")
    print("3. Bonus por acercarse a la meta")
    print("4. Penalización extra por bucles en entrenamiento")
    print("5. Límite estricto de pasos (15 máximo)")
    print("6. Inicialización inteligente de Q-table")
    
    return entorno, agente

# Ejecutar directamente
if __name__ == "__main__":
    demostracion_rapida()
    
    print("\n" + "="*60)
    print("RESUMEN DE MEJORAS:")
    print("="*60)
    print("""
    1. ELIMINACIÓN DE BUCLES:
       - Penalización por visitar estados repetidos
       - Recompensas no reaparecen
       - Límite estricto de pasos
    
    2. RECOMPENSAS INTELIGENTES:
       - Bonus por acercarse a la meta
       - Penalización por alejarse
       - Gran recompensa por llegar rápido
    
    3. ENTRENAMIENTO OPTIMIZADO:
       - Solo 80 episodios (antes 800)
       - Reducción rápida de exploración
       - Inicialización inteligente de Q-values
    
    4. RESULTADOS ESPERADOS:
       - Camino óptimo: 6-8 pasos
       - Recompensa: ~50-60 puntos
       - Tasa de éxito: >80%
    """)