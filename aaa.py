import gymnasium as gym
import sinergym

# 1. Crear la instancia del entorno
env = gym.make('Eplus-5zone-hot-continuous-v1')

# 2. Inspeccionar el espacio de observaciones (las 17 variables continuas)
print("=== ESPACIO DE OBSERVACIÓN ===")
print("Tipo de espacio:", env.observation_space)
print("Dimensiones (debe ser 17):", env.observation_space.shape)
print("Límites inferiores (low):", env.observation_space.low)
print("Límites superiores (high):", env.observation_space.high)

# Para ver los NOMBRES exactos de las 17 variables que componen el vector:
if hasattr(env.unwrapped, 'var_names'):
    print("\nNombres de las variables de observación:")
    for i, name in enumerate(env.unwrapped.var_names):
        print(f" [{i+1}] {name}")

# 3. Inspeccionar el espacio de acciones continuas
print("\n=== ESPACIO DE ACCIÓN ===")
print("Tipo de espacio:", env.action_space)
print("Dimensiones de acción:", env.action_space.shape)
print("Rango de acción (low):", env.action_space.low)
print("Rango de acción (high):", env.action_space.high)

print("Nombres de las variables de observación:")
print(env.unwrapped.observation_variables)

