import numpy as np
import pandas as pd
import random
from sklearn.preprocessing import MinMaxScaler

# =======================================
# 1. LOAD DATASET
# =======================================
data = pd.read_csv("DATASET_CLUSTER_GIZI.csv")  

# Pilih kolom numerik untuk clustering
numerical_cols = data.select_dtypes(include=[np.number]).columns
dataset = data[numerical_cols].copy()

# Normalisasi data (penting untuk clustering)
scaler = MinMaxScaler()
dataset_scaled = scaler.fit_transform(dataset)

N = dataset_scaled.shape[0]   # jumlah data
K = 3                         # jumlah cluster (bisa diganti)

# =======================================
# 2. PARAMETER GA
# =======================================
POP_SIZE = 10             # jumlah populasi
GENERATIONS = 30          # jumlah generasi
PC = 0.8                  # probabilitas crossover
PM = 0.1                  # probabilitas mutasi

# =======================================
# 3. RANDOM CHROMOSOME
#    representasi: setiap gen = cluster dari 0 sampai K-1
# =======================================
def random_chromosome():
    return [random.randint(0, K-1) for _ in range(N)]


# =======================================
# 4. FITNESS: semakin kecil jarak intracluster, semakin baik
# =======================================
def fitness(chromosome):
    clusters = {i: [] for i in range(K)}

    for idx, cluster_id in enumerate(chromosome):
        clusters[cluster_id].append(dataset_scaled[idx])

    total_distance = 0

    for cluster_id, points in clusters.items():
        if len(points) == 0:
            total_distance += 999999   # cluster kosong = penalti besar
            continue

        points = np.array(points)
        center = points.mean(axis=0)
        dist = np.sum(np.linalg.norm(points - center, axis=1))
        total_distance += dist

    return 1 / (1 + total_distance)   # semakin kecil jarak → fitness besar


# =======================================
# 5. SELEKSI ROULETTE
# =======================================
def roulette_selection(population):
    total_fit = sum(fitness(ch) for ch in population)
    pick = random.uniform(0, total_fit)
    current = 0
    for chrom in population:
        current += fitness(chrom)
        if current >= pick:
            return chrom
    return population[-1]


# =======================================
# 6. CROSSOVER (one point)
# =======================================
def crossover(p1, p2):
    if random.random() < PC:
        point = random.randint(1, N - 1)
        return p1[:point] + p2[point:], p2[:point] + p1[point:]
    return p1, p2


# =======================================
# 7. MUTASI
# =======================================
def mutate(chrom):
    for i in range(N):
        if random.random() < PM:
            chrom[i] = random.randint(0, K-1)
    return chrom


# =======================================
# 8. MAIN PROGRAM EVOLUSI
# =======================================
population = [random_chromosome() for _ in range(POP_SIZE)]

print("=== Genetic Algorithm for Clustering Gizi ===")

for gen in range(GENERATIONS):
    new_population = []

    for _ in range(POP_SIZE // 2):
        parent1 = roulette_selection(population)
        parent2 = roulette_selection(population)

        child1, child2 = crossover(parent1[:], parent2[:])

        child1 = mutate(child1)
        child2 = mutate(child2)

        new_population += [child1, child2]

    population = new_population

    best = max(population, key=lambda c: fitness(c))
    print(f"Generasi {gen+1}: Fitness Terbaik = {fitness(best):.5f}")

# =======================================
# 9. OUTPUT HASIL AKHIR
# =======================================
best_solution = max(population, key=lambda c: fitness(c))

print("\n=== HASIL AKHIR GA ===")
print("Fitness terbaik:", fitness(best_solution))
print("Cluster assignment per data:")
print(best_solution)

# Tambahkan hasil cluster ke dataframe
data["cluster_ga"] = best_solution

# Simpan hasil
data.to_csv("hasil_cluster_gizi_GA.csv", index=False)
print("\nFile hasil disimpan sebagai hasil_cluster_gizi_GA.csv")
