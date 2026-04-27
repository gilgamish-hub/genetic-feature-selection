import numpy as np
from joblib import Parallel, delayed

from src.ga.operators import (
    initialize_population,
    tournament_selection,
    crossover,
    mutation
)

from src.ga.fitness import fitness_function


class GeneticAlgorithm:

    def __init__(self, X, y, population_size=20, generations=10):
        self.X = X
        self.y = y
        self.population_size = population_size
        self.generations = generations
        self.num_features = X.shape[1]

    # ===============================
    # ⚡ Parallel Fitness Evaluation
    # ===============================
    def evaluate_population(self, population):
        fitness_scores = Parallel(n_jobs=-1)(
            delayed(fitness_function)(self.X, self.y, chrom)
            for chrom in population
        )
        return fitness_scores

    # ===============================
    # 🧬 Run GA
    # ===============================
    def run(self):

        # Initialize population
        population = initialize_population(self.population_size, self.num_features)

        best_chromosome = None
        best_fitness = -1
        fitness_history = []

        for gen in range(self.generations):

            print(f"\nGeneration {gen+1}")

            # Evaluate
            fitness_scores = self.evaluate_population(population)

            # Best in current generation
            max_fitness = max(fitness_scores)
            best_idx = np.argmax(fitness_scores)

            fitness_history.append(max_fitness)

            if max_fitness > best_fitness:
                best_fitness = max_fitness
                best_chromosome = population[best_idx]

            print("Best Fitness:", max_fitness)

            # ===============================
            # 🏆 Elitism (keep best)
            # ===============================
            elite = population[best_idx]

            # Selection
            selected = tournament_selection(population, fitness_scores)

            new_population = [elite.copy()]

            # ===============================
            # 🔄 Generate new population
            # ===============================
            i = 1
            while len(new_population) < self.population_size:

                parent1 = selected[np.random.randint(len(selected))]
                parent2 = selected[np.random.randint(len(selected))]

                child1, child2 = crossover(parent1, parent2)

                # 🔥 Adaptive mutation
                child1 = mutation(child1, gen, self.generations)
                child2 = mutation(child2, gen, self.generations)

                new_population.append(child1)

                if len(new_population) < self.population_size:
                    new_population.append(child2)

                i += 2

            population = new_population

        return best_chromosome, best_fitness, fitness_history