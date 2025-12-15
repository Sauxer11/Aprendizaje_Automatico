
"""
Comparación Q-learning vs SARSA: Gestión de Energía en Data Center
Problema con diferencias claras entre algoritmos off-policy y on-policy
"""

import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import seaborn as sns
from tqdm import tqdm

# ============================================================================
# 1. DEFINICIÓN DEL ENTORNO - Data Center Energy Management
# ============================================================================

class DataCenterEnv:
    """
    Entorno de gestión de energía para data center con tres fuentes:
    1. Red eléctrica (estable pero cara)
    2. Paneles solares (gratis pero variable)
    3. Baterías (almacenamiento limitado)
    
    Estados: (hora, nivel_batería, estado_solar, precio_red)
    Acciones: (uso_red%, uso_solar%, acción_batería)
    """
    
    def __init__(self):
        # Definición de espacios de estado
        self.hours = 24
        self.battery_levels = 11  # 0, 10, 20, ..., 100
        self.solar_levels = 3     # 0: baja, 1: media, 2: alta
        self.price_levels = 3     # 0: barato, 1: normal, 2: caro
        
        # Parámetros del sistema
        self.demand = 100           # Demanda constante del data center
        self.solar_capacity = 80    # Máxima generación solar
        self.battery_capacity = 100 # Capacidad máxima de batería
        
        # Valores de precios (€ por unidad de energía)
        self.price_values = {0: 0.1, 1: 0.3, 2: 0.5}
        
        # Matriz de transición para precios (cadena de Markov)
        self.price_transition = np.array([
            [0.7, 0.2, 0.1],  # Si está barato
            [0.2, 0.6, 0.2],  # Si está normal
            [0.1, 0.2, 0.7]   # Si está caro
        ])
        
        # Inicializar estado
        self.reset()
    
    def reset(self):
        """Reinicia el entorno al estado inicial"""
        self.hour = 0
        self.battery = 50  # 50% inicial
        self.solar_state = 0
        self.price_state = 0
        self.total_cost = 0
        return self.get_state()
    
    def get_state(self):
        """Devuelve el estado actual discretizado"""
        battery_disc = min(10, self.battery // 10)
        return (self.hour, battery_disc, self.solar_state, self.price_state)
    
    def get_solar_generation(self):
        """Calcula la generación solar actual"""
        solar_map = {0: 0.2, 1: 0.5, 2: 0.8}
        return self.solar_capacity * solar_map[self.solar_state]
    
    def step(self, action):
        """
        Ejecuta una acción y devuelve (next_state, reward, done)
        
        Args:
            action: Tuple (grid_usage%, solar_usage%, battery_action)
                   grid_usage: 0, 50, 100
                   solar_usage: 0, 50, 100
                   battery_action: 0=cargar, 1=mantener, 2=descargar
        """
        grid_pct, solar_pct, bat_action = action
        
        # 1. Energía solar utilizada
        solar_gen = self.get_solar_generation()
        solar_used = solar_gen * (solar_pct / 100)
        
        # 2. Energía de la red
        grid_energy = (grid_pct / 100) * self.demand
        
        # 3. Manejo de la batería
        battery_energy = 0
        if bat_action == 0:  # Cargar
            # Máximo que podemos cargar: capacidad disponible
            available_charge = min(
                self.battery_capacity - self.battery,
                max(0, solar_used + grid_energy - self.demand)
            )
            battery_energy = min(10, available_charge)
        elif bat_action == 2:  # Descargar
            # Máximo que podemos descargar: déficit energético o capacidad
            available_discharge = min(
                self.battery,
                max(0, self.demand - solar_used - grid_energy)
            )
            battery_energy = -min(10, available_discharge)
        # Si bat_action == 1 (mantener), battery_energy = 0
        
        # 4. Balance energético total
        total_supply = solar_used + grid_energy - battery_energy
        deficit = max(0, self.demand - total_supply)
        
        # 5. Calcular costos y recompensa
        grid_cost = grid_energy * self.price_values[self.price_state]
        deficit_penalty = 100 * (deficit ** 2)  # Penalización cuadrática
        battery_cost = 5 * abs(battery_energy)  # Costo por degradación
        
        # 6. Actualizar estado de la batería
        self.battery = max(0, min(100, self.battery - battery_energy))
        
        # 7. Actualizar hora y estados estocásticos
        self.hour = (self.hour + 1) % 24
        
        # Transición de estado solar (depende de la hora)
        if 6 <= self.hour < 18:  # Horas de luz
            solar_probs = [0.1, 0.3, 0.6]  # Más probabilidad de alta generación
        else:  # Noche
            solar_probs = [0.9, 0.1, 0.0]  # Principalmente baja generación
        
        self.solar_state = np.random.choice(3, p=solar_probs)
        
        # Transición de precios (cadena de Markov)
        self.price_state = np.random.choice(
            3, p=self.price_transition[self.price_state]
        )
        
        # 8. Calcular recompensa (negativa porque son costos)
        reward = -(grid_cost + deficit_penalty + battery_cost)
        self.total_cost += -reward  # Acumular costo para estadísticas
        
        # 9. Determinar si el episodio terminó (un día completo)
        done = (self.hour == 0)
        
        return self.get_state(), reward, done
    
    def get_actions(self):
        """Devuelve todas las acciones posibles"""
        actions = []
        for grid in [0, 50, 100]:
            for solar in [0, 50, 100]:
                for bat in [0, 1, 2]:  # 0: cargar, 1: mantener, 2: descargar
                    actions.append((grid, solar, bat))
        return actions

# ============================================================================
# 2. IMPLEMENTACIÓN DE Q-LEARNING (OFF-POLICY)
# ============================================================================

def q_learning(env, episodes=5000, alpha=0.1, gamma=0.95, epsilon=0.1):
    """
    Implementación del algoritmo Q-learning (off-policy)
    
    Args:
        env: Entorno de data center
        episodes: Número de episodios de entrenamiento
        alpha: Tasa de aprendizaje
        gamma: Factor de descuento
        epsilon: Probabilidad de exploración (ε-greedy)
    
    Returns:
        Q: Tabla Q aprendida
        stats: Estadísticas de entrenamiento
    """
    Q = defaultdict(lambda: np.zeros(len(env.get_actions())))
    actions = env.get_actions()
    stats = {
        'costs': [],
        'battery_levels': [],
        'solar_usage': [],
        'grid_usage': [],
        'deficits': []
    }
    
    for episode in tqdm(range(episodes), desc="Q-learning Training"):
        state = env.reset()
        total_cost = 0
        episode_battery = []
        episode_solar = []
        episode_grid = []
        episode_deficit = 0
        
        for step in range(24):  # Un día completo
            # Selección ε-greedy de acción
            if np.random.random() < epsilon:
                action_idx = np.random.randint(len(actions))
            else:
                action_idx = np.argmax(Q[state])
            
            action = actions[action_idx]
            
            # Ejecutar acción
            next_state, reward, done = env.step(action)
            
            # Actualización Q-learning (off-policy)
            best_next_action = np.max(Q[next_state])
            td_error = reward + gamma * best_next_action - Q[state][action_idx]
            Q[state][action_idx] += alpha * td_error
            
            # Actualizar estado
            state = next_state
            
            # Acumular estadísticas
            total_cost += -reward
            episode_battery.append(env.battery)
            episode_solar.append(env.get_solar_generation() * (action[1] / 100))
            episode_grid.append(action[0] * env.demand / 100)
            
            # Calcular déficit para este paso
            solar_gen = env.get_solar_generation()
            solar_used = solar_gen * (action[1] / 100)
            grid_used = (action[0] / 100) * env.demand
            deficit = max(0, env.demand - solar_used - grid_used)
            episode_deficit += deficit
        
        # Guardar estadísticas cada 100 episodios
        if episode % 100 == 0:
            stats['costs'].append(total_cost)
            stats['battery_levels'].append(np.mean(episode_battery))
            stats['solar_usage'].append(np.mean(episode_solar))
            stats['grid_usage'].append(np.mean(episode_grid))
            stats['deficits'].append(episode_deficit / 24)
    
    return Q, stats

# ============================================================================
# 3. IMPLEMENTACIÓN DE SARSA (ON-POLICY)
# ============================================================================

def sarsa(env, episodes=5000, alpha=0.1, gamma=0.95, epsilon=0.1):
    """
    Implementación del algoritmo SARSA (on-policy)
    
    Args:
        env: Entorno de data center
        episodes: Número de episodios de entrenamiento
        alpha: Tasa de aprendizaje
        gamma: Factor de descuento
        epsilon: Probabilidad de exploración (ε-greedy)
    
    Returns:
        Q: Tabla Q aprendida
        stats: Estadísticas de entrenamiento
    """
    Q = defaultdict(lambda: np.zeros(len(env.get_actions())))
    actions = env.get_actions()
    stats = {
        'costs': [],
        'battery_levels': [],
        'solar_usage': [],
        'grid_usage': [],
        'deficits': []
    }
    
    for episode in tqdm(range(episodes), desc="SARSA Training"):
        state = env.reset()
        
        # Seleccionar primera acción (ε-greedy)
        if np.random.random() < epsilon:
            action_idx = np.random.randint(len(actions))
        else:
            action_idx = np.argmax(Q[state])
        
        total_cost = 0
        episode_battery = []
        episode_solar = []
        episode_grid = []
        episode_deficit = 0
        
        for step in range(24):  # Un día completo
            action = actions[action_idx]
            
            # Ejecutar acción
            next_state, reward, done = env.step(action)
            
            # Seleccionar siguiente acción (ε-greedy)
            if np.random.random() < epsilon:
                next_action_idx = np.random.randint(len(actions))
            else:
                next_action_idx = np.argmax(Q[next_state])
            
            # Actualización SARSA (on-policy)
            next_action_value = Q[next_state][next_action_idx]
            td_error = reward + gamma * next_action_value - Q[state][action_idx]
            Q[state][action_idx] += alpha * td_error
            
            # Actualizar estado y acción
            state = next_state
            action_idx = next_action_idx
            
            # Acumular estadísticas
            total_cost += -reward
            episode_battery.append(env.battery)
            episode_solar.append(env.get_solar_generation() * (action[1] / 100))
            episode_grid.append(action[0] * env.demand / 100)
            
            # Calcular déficit para este paso
            solar_gen = env.get_solar_generation()
            solar_used = solar_gen * (action[1] / 100)
            grid_used = (action[0] / 100) * env.demand
            deficit = max(0, env.demand - solar_used - grid_used)
            episode_deficit += deficit
        
        # Guardar estadísticas cada 100 episodios
        if episode % 100 == 0:
            stats['costs'].append(total_cost)
            stats['battery_levels'].append(np.mean(episode_battery))
            stats['solar_usage'].append(np.mean(episode_solar))
            stats['grid_usage'].append(np.mean(episode_grid))
            stats['deficits'].append(episode_deficit / 24)
    
    return Q, stats

# ============================================================================
# 4. FUNCIÓN PRINCIPAL DE ENTRENAMIENTO Y VISUALIZACIÓN
# ============================================================================

def main():
    """
    Función principal que entrena ambos algoritmos y genera comparativas
    """
    # Configurar estilo de gráficos
    plt.style.use('seaborn-v0_8-darkgrid')
    sns.set_palette("husl")
    
    # Crear entorno
    print("=" * 70)
    print("GESTIÓN DE ENERGÍA EN DATA CENTER - Comparación Q-learning vs SARSA")
    print("=" * 70)
    print("\nCaracterísticas del entorno:")
    print(f"- Estados: 24 horas × 11 niveles batería × 3 estados solar × 3 precios = 2,376")
    print(f"- Acciones: 3 (red) × 3 (solar) × 3 (batería) = 27")
    print(f"- Recompensa: -(costo_red + penalización_déficit + costo_batería)")
    print(f"- Penalización por déficit: 100 × déficit² (muy severa)")
    print("\n" + "-" * 70)
    
    env = DataCenterEnv()
    
    # Parámetros de entrenamiento
    EPISODES = 10000
    ALPHA = 0.1
    GAMMA = 0.95
    EPSILON = 0.1
    
    # Entrenar Q-learning
    print("\n1. ENTRENANDO Q-LEARNING (off-policy)...")
    print("   Busca la política óptima global sin considerar riesgo durante exploración")
    Q_q, stats_q = q_learning(
        env, 
        episodes=EPISODES,
        alpha=ALPHA,
        gamma=GAMMA,
        epsilon=EPSILON
    )
    
    # Entrenar SARSA
    print("\n2. ENTRENANDO SARSA (on-policy)...")
    print("   Aprende la política que ejecuta, considerando riesgo durante exploración")
    Q_s, stats_s = sarsa(
        env,
        episodes=EPISODES,
        alpha=ALPHA,
        gamma=GAMMA,
        epsilon=EPSILON
    )
    
    # ============================================================================
    # 5. VISUALIZACIONES
    # ============================================================================
    
    print("\n3. GENERANDO VISUALIZACIONES...")
    
    # Crear figura con subplots
    fig = plt.figure(figsize=(18, 14))
    
    # 5.1. Costo total por día
    ax1 = plt.subplot(3, 3, 1)
    episodes_x = np.arange(len(stats_q['costs'])) * 100
    ax1.plot(episodes_x, stats_q['costs'], 'b-', linewidth=2, alpha=0.8, label='Q-learning')
    ax1.plot(episodes_x, stats_s['costs'], 'r-', linewidth=2, alpha=0.8, label='SARSA')
    ax1.set_xlabel('Episodio de entrenamiento', fontsize=10)
    ax1.set_ylabel('Costo total (€)', fontsize=10)
    ax1.set_title('Costo por día completo\n(Q-learning vs SARSA)', fontsize=12, fontweight='bold')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(bottom=0)
    
    # 5.2. Nivel promedio de batería
    ax2 = plt.subplot(3, 3, 2)
    ax2.plot(episodes_x, stats_q['battery_levels'], 'b-', linewidth=2, alpha=0.8)
    ax2.plot(episodes_x, stats_s['battery_levels'], 'r-', linewidth=2, alpha=0.8)
    ax2.set_xlabel('Episodio de entrenamiento', fontsize=10)
    ax2.set_ylabel('Nivel de batería (%)', fontsize=10)
    ax2.set_title('Nivel promedio de batería\n(Conservador vs Arriesgado)', fontsize=12, fontweight='bold')
    ax2.legend(['Q-learning', 'SARSA'], loc='upper right')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 100)
    
    # 5.3. Uso de energía solar
    ax3 = plt.subplot(3, 3, 3)
    ax3.plot(episodes_x, stats_q['solar_usage'], 'b-', linewidth=2, alpha=0.8)
    ax3.plot(episodes_x, stats_s['solar_usage'], 'r-', linewidth=2, alpha=0.8)
    ax3.set_xlabel('Episodio de entrenamiento', fontsize=10)
    ax3.set_ylabel('Energía solar utilizada', fontsize=10)
    ax3.set_title('Uso de energía solar\n(Óptimo vs Conservador)', fontsize=12, fontweight='bold')
    ax3.legend(['Q-learning', 'SARSA'], loc='upper right')
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim(0, 80)
    
    # 5.4. Distribución de Q-values (Q-learning)
    ax4 = plt.subplot(3, 3, 4)
    q_values_q = []
    for key in Q_q:
        q_values_q.extend(Q_q[key])
    ax4.hist(q_values_q, bins=50, color='blue', alpha=0.7, edgecolor='black')
    ax4.set_xlabel('Valor Q', fontsize=10)
    ax4.set_ylabel('Frecuencia', fontsize=10)
    ax4.set_title('Distribución de Q-values\n(Q-learning - Off-policy)', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    # 5.5. Distribución de Q-values (SARSA)
    ax5 = plt.subplot(3, 3, 5)
    q_values_s = []
    for key in Q_s:
        q_values_s.extend(Q_s[key])
    ax5.hist(q_values_s, bins=50, color='red', alpha=0.7, edgecolor='black')
    ax5.set_xlabel('Valor Q', fontsize=10)
    ax5.set_ylabel('Frecuencia', fontsize=10)
    ax5.set_title('Distribución de Q-values\n(SARSA - On-policy)', fontsize=12, fontweight='bold')
    ax5.grid(True, alpha=0.3)
    
    # 5.6. Comparación de políticas para un estado específico
    ax6 = plt.subplot(3, 3, 6)
    test_state = (12, 5, 2, 0)  # Medio día, batería 50%, solar alta, precio barato
    
    if test_state in Q_q:
        q_actions_q = Q_q[test_state]
        q_actions_s = Q_s.get(test_state, np.zeros(len(env.get_actions())))
        
        x = np.arange(len(q_actions_q))
        width = 0.35
        ax6.bar(x - width/2, q_actions_q, width, color='blue', alpha=0.7, label='Q-learning')
        ax6.bar(x + width/2, q_actions_s, width, color='red', alpha=0.7, label='SARSA')
        ax6.set_xlabel('Índice de acción', fontsize=10)
        ax6.set_ylabel('Valor Q', fontsize=10)
        ax6.set_title('Comparación de políticas\npara estado (hora=12, bat=50%, solar=alta, precio=barato)', 
                     fontsize=10, fontweight='bold')
        ax6.legend()
        ax6.grid(True, alpha=0.3, axis='y')
    
    # 5.7. Tendencia de costo (suavizada)
    ax7 = plt.subplot(3, 3, 7)
    window = 20
    cost_q_smooth = np.convolve(stats_q['costs'], np.ones(window)/window, mode='valid')
    cost_s_smooth = np.convolve(stats_s['costs'], np.ones(window)/window, mode='valid')
    episodes_smooth = np.arange(len(cost_q_smooth)) * 100
    
    ax7.plot(episodes_smooth, cost_q_smooth, 'b-', linewidth=2, alpha=0.8, label='Q-learning')
    ax7.plot(episodes_smooth, cost_s_smooth, 'r-', linewidth=2, alpha=0.8, label='SARSA')
    ax7.set_xlabel('Episodio de entrenamiento', fontsize=10)
    ax7.set_ylabel('Costo (promedio móvil)', fontsize=10)
    ax7.set_title('Tendencia de costo (suavizada)\nConvergencia de algoritmos', fontsize=12, fontweight='bold')
    ax7.legend(loc='upper right')
    ax7.grid(True, alpha=0.3)
    ax7.set_ylim(bottom=0)
    
    # 5.8. Heatmap de política óptima - Q-learning
    ax8 = plt.subplot(3, 3, 8)
    heatmap_data_q = np.zeros((11, 3))
    for b in range(11):
        for p in range(3):
            state_q = (14, b, 1, p)  # Hora 14, solar media
            if state_q in Q_q:
                heatmap_data_q[b, p] = np.max(Q_q[state_q])
    
    im1 = ax8.imshow(heatmap_data_q, aspect='auto', cmap='YlOrRd')
    ax8.set_xlabel('Precio de la red', fontsize=10)
    ax8.set_ylabel('Nivel de batería', fontsize=10)
    ax8.set_title('Mejor Q-value por estado\n(Q-learning)', fontsize=12, fontweight='bold')
    ax8.set_xticks([0, 1, 2])
    ax8.set_xticklabels(['Barato', 'Normal', 'Caro'])
    ax8.set_yticks(range(0, 11, 2))
    ax8.set_yticklabels([f'{i*10}%' for i in range(0, 11, 2)])
    plt.colorbar(im1, ax=ax8, label='Valor Q máximo')
    
    # 5.9. Heatmap de política óptima - SARSA
    ax9 = plt.subplot(3, 3, 9)
    heatmap_data_s = np.zeros((11, 3))
    for b in range(11):
        for p in range(3):
            state_s = (14, b, 1, p)  # Hora 14, solar media
            if state_s in Q_s:
                heatmap_data_s[b, p] = np.max(Q_s[state_s])
    
    im2 = ax9.imshow(heatmap_data_s, aspect='auto', cmap='YlOrRd')
    ax9.set_xlabel('Precio de la red', fontsize=10)
    ax9.set_ylabel('Nivel de batería', fontsize=10)
    ax9.set_title('Mejor Q-value por estado\n(SARSA)', fontsize=12, fontweight='bold')
    ax9.set_xticks([0, 1, 2])
    ax9.set_xticklabels(['Barato', 'Normal', 'Caro'])
    ax9.set_yticks(range(0, 11, 2))
    ax9.set_yticklabels([f'{i*10}%' for i in range(0, 11, 2)])
    plt.colorbar(im2, ax=ax9, label='Valor Q máximo')
    
    plt.suptitle(
        'COMPARACIÓN Q-LEARNING vs SARSA - Gestión de Energía en Data Center\n' +
        'Diferencia clave: Off-policy (busca óptimo) vs On-policy (considera riesgo)',
        fontsize=14,
        fontweight='bold',
        y=1.02
    )
    
    plt.tight_layout()
    plt.savefig('comparacion_qlearning_sarsa_detallada.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # ============================================================================
    # 6. ANÁLISIS CUALITATIVO DE RESULTADOS
    # ============================================================================
    
    print("\n" + "=" * 70)
    print("ANÁLISIS COMPARATIVO DE RESULTADOS")
    print("=" * 70)
    
    # Calcular métricas finales
    final_cost_q = np.mean(stats_q['costs'][-10:])
    final_cost_s = np.mean(stats_s['costs'][-10:])
    final_battery_q = np.mean(stats_q['battery_levels'][-10:])
    final_battery_s = np.mean(stats_s['battery_levels'][-10:])
    final_solar_q = np.mean(stats_q['solar_usage'][-10:])
    final_solar_s = np.mean(stats_s['solar_usage'][-10:])
    
    print("\nMÉTRICAS FINALES (promedio últimos 10 episodios):")
    print("-" * 70)
    print(f"{'Métrica':<25} {'Q-learning':<15} {'SARSA':<15} {'Diferencia':<15}")
    print("-" * 70)
    print(f"{'Costo total (€)':<25} {final_cost_q:<15.2f} {final_cost_s:<15.2f} {final_cost_q - final_cost_s:<+15.2f}")
    print(f"{'Batería promedio (%)':<25} {final_battery_q:<15.2f} {final_battery_s:<15.2f} {final_battery_q - final_battery_s:<+15.2f}")
    print(f"{'Solar utilizado':<25} {final_solar_q:<15.2f} {final_solar_s:<15.2f} {final_solar_q - final_solar_s:<+15.2f}")
    
    print("\nOBSERVACIONES CLAVE:")
    print("-" * 70)
    
    if final_cost_q < final_cost_s:
        print("1. Q-learning logra menor costo final: Es más óptimo en teoría")
        print("   - Esto se debe a que busca el máximo futuro sin considerar riesgo")
    else:
        print("1. SARSA logra menor costo final: Mejor adaptación al riesgo")
        print("   - Considera las penalizaciones durante la exploración")
    
    if final_battery_q < final_battery_s:
        print("\n2. Q-learning mantiene menos reserva de batería: Más arriesgado")
        print("   - Confía en poder generar/compensar cuando sea necesario")
    else:
        print("\n2. SARSA mantiene más reserva de batería: Más conservador")
        print("   - Prefiere tener margen de seguridad ante imprevistos")
    
    if final_solar_q > final_solar_s:
        print("\n3. Q-learning usa más energía solar: Aprovecha recursos gratuitos")
        print("   - Maximiza el uso de energía barata cuando está disponible")
    else:
        print("\n3. SARSA usa menos energía solar: Más cauteloso con variabilidad")
        print("   - Podría estar manteniendo reservas para cuando no hay sol")
    
    print("\n" + "=" * 70)
    print("RECOMENDACIONES DE USO")
    print("=" * 70)
    
    print("\n✅ USAR Q-LEARNING (off-policy) CUANDO:")
    print("   • Buscas la política óptima teórica")
    print("   • Las malas decisiones durante el entrenamiento no son críticas")
    print("   • El entorno es relativamente determinista")
    print("   • Puedes permitirte exploración agresiva")
    print("   • El costo de error durante aprendizaje es bajo")
    
    print("\n✅ USAR SARSA (on-policy) CUANDO:")
    print("   • Las acciones riesgosas tienen consecuencias graves")
    print("   • Necesitas una política conservadora y segura")
    print("   • El agente debe aprender mientras opera (online learning)")
    print("   • Hay mucha estocasticidad en las transiciones")
    print("   • La seguridad es más importante que la optimalidad")
    
    print("\n" + "=" * 70)
    print("CONCLUSIÓN")
    print("=" * 70)
    
    print("\nEste problema demuestra claramente el trade-off fundamental entre:")
    print("  • OPTIMALIDAD (Q-learning): Busca el mínimo costo teórico")
    print("  • SEGURIDAD (SARSA): Evita riesgos durante el aprendizaje")
    
    print("\nLa elección depende del contexto de aplicación:")
    print("  - Si un apagón del data center cuesta millones → SARSA")
    print("  - Si el objetivo es minimizar costos a toda costa → Q-learning")
    
    print("\n" + "-" * 70)
    print("Gráficas guardadas como: 'comparacion_qlearning_sarsa_detallada.png'")
    print("-" * 70)

# ============================================================================
# EJECUCIÓN PRINCIPAL
# ============================================================================

if __name__ == "__main__":
    # Verificar que las librerías están instaladas
    try:
        import numpy as np
        import matplotlib.pyplot as plt
        from collections import defaultdict
        import seaborn as sns
        from tqdm import tqdm
    except ImportError as e:
        print(f"Error: Falta instalar una librería requerida: {e}")
        print("Instala las dependencias con: pip install numpy matplotlib seaborn tqdm")
        exit(1)
    
    # Ejecutar el análisis completo
    main()