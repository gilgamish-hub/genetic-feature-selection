import numpy as np


def initialize_population(pop_size, num_features):
    return [np.random.randint(0, 2, num_features) for _ in range(pop_size)]


def tournament_selection(population, fitness_scores, k=3):
    selected = []
    for _ in range(len(population)):
        indices = np.random.choice(len(population), k)
        best = max(indices, key=lambda i: fitness_scores[i])
        selected.append(population[best])
    return selected


# 🔥 Multi-point crossover
def crossover(parent1, parent2):
    points = sorted(np.random.choice(len(parent1), 2, replace=False))
    c1, c2 = parent1.copy(), parent2.copy()

    c1[points[0]:points[1]] = parent2[points[0]:points[1]]
    c2[points[0]:points[1]] = parent1[points[0]:points[1]]

    return c1, c2


def mutation(chromosome, generation, max_generations):
    rate = 0.1 * (1 - generation / max_generations)

    for i in range(len(chromosome)):
        if np.random.rand() < rate:
            chromosome[i] = 1 - chromosome[i]

    return chromosome