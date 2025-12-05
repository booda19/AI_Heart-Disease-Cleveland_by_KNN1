
import random
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import os
random.seed(42)
np.random.seed(42)

# -------------------------
# Config / hyperparameters
# -------------------------
K = 5  # for KNN
TEST_SIZE = 0.20
RANDOM_STATE = 42

GA_POP_SIZE = 30
GA_GENERATIONS = 40
GA_CROSSOVER_PROB = 0.8
GA_MUTATION_PROB = 0.02
GA_TOURNAMENT_K = 3
CV_FOLDS = 5

# -------------------------
# Utility functions
# -------------------------
def load_dataset(csv_path):
    """
    targe === last column
    """
    df = pd.read_csv(csv_path)
    return df

def preprocess(df, target_col=None):
    if target_col is None:
        for name in ['target', 'Target', 'heartdisease', 'HeartDisease', 'num', 'condition']:
            if name in df.columns:
                target_col = name
                break
    if target_col is None:
        target_col = df.columns[-1]

    X = df.drop(columns=[target_col])
    y = df[target_col].copy()
    # Convert multi-valued target to binary: in Cleveland goal 0=no disease, 1-4 => disease
    if sorted(y.unique()) == [0,1,2,3,4] or any(val in [2,3,4] for val in y.unique()):
        y = (y > 0).astype(int)

    # Simple preprocessing:
    #  - numeric columns: impute median
    #  - categorical (object) -> one-hot
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

    if len(cat_cols) > 0:
        X = pd.get_dummies(X, columns=cat_cols, drop_first=True)

    imputer = SimpleImputer(strategy='median')
    X[num_cols] = imputer.fit_transform(X[num_cols])

    scaler = StandardScaler()
    X[num_cols] = scaler.fit_transform(X[num_cols])

    return X, y

# -------------------------
# KNN training & evaluation
# -------------------------
def evaluate_knn(X_train, X_test, y_train, y_test, n_neighbors=5):
    model = KNeighborsClassifier(n_neighbors=n_neighbors)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)
    cm = confusion_matrix(y_test, preds)
    return {'model': model, 'y_pred': preds, 'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1, 'confusion_matrix': cm}

# -------------------------
# Genetic Algorithm for feature selection
# -------------------------
def init_population(pop_size, n_features):
    return np.random.randint(0, 2, size=(pop_size, n_features)).astype(np.int8)

def fitness_function(chromosome, X, y, cv_folds=5):
    # If no features selected, return near-zero fitness
    if chromosome.sum() == 0:
        return 0.0
    selected_cols = [i for i, bit in enumerate(chromosome) if bit == 1]
    X_sub = X.iloc[:, selected_cols]
    clf = KNeighborsClassifier(n_neighbors=K)
    # Use stratified K-Fold cross-val accuracy as fitness
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(clf, X_sub, y, cv=cv, scoring='accuracy', n_jobs=1)
    return scores.mean()

def tournament_selection(pop, fitnesses, k=3):
    selected = []
    pop_size = len(pop)
    for _ in range(pop_size):
        inds = np.random.choice(pop_size, size=k, replace=False)
        best = inds[np.argmax(fitnesses[inds])]
        selected.append(pop[best].copy())
    return np.array(selected)

def single_point_crossover(parent1, parent2):
    n = len(parent1)
    if n < 2:
        return parent1.copy(), parent2.copy()
    pt = np.random.randint(1, n)
    child1 = np.concatenate([parent1[:pt], parent2[pt:]])
    child2 = np.concatenate([parent2[:pt], parent1[pt:]])
    return child1, child2

def mutate(chromosome, mutation_prob):
    for i in range(len(chromosome)):
        if np.random.rand() < mutation_prob:
            chromosome[i] = 1 - chromosome[i]

def run_ga(X_train, y_train,
           pop_size=GA_POP_SIZE, generations=GA_GENERATIONS,
           crossover_prob=GA_CROSSOVER_PROB, mutation_prob=GA_MUTATION_PROB,
           cv_folds=CV_FOLDS):
    n_features = X_train.shape[1]
    pop = init_population(pop_size, n_features)
    fitnesses = np.array([fitness_function(ind, X_train, y_train, cv_folds=cv_folds) for ind in pop])
    best_idx = np.argmax(fitnesses)
    best = pop[best_idx].copy()
    best_fit = fitnesses[best_idx]
    history = [best_fit]
    print(f"GA start: best fitness = {best_fit:.4f}")

    for gen in range(generations):
        # Selection
        selected = tournament_selection(pop, fitnesses, k=GA_TOURNAMENT_K)
        # Crossover
        next_pop = []
        i = 0
        while i < pop_size:
            p1 = selected[i]
            if i+1 < pop_size:
                p2 = selected[i+1]
            else:
                p2 = selected[0]
            if np.random.rand() < crossover_prob:
                c1, c2 = single_point_crossover(p1, p2)
            else:
                c1, c2 = p1.copy(), p2.copy()
            # Mutation
            mutate(c1, mutation_prob)
            mutate(c2, mutation_prob)
            next_pop.append(c1)
            if len(next_pop) < pop_size:
                next_pop.append(c2)
            i += 2
        pop = np.array(next_pop)
        fitnesses = np.array([fitness_function(ind, X_train, y_train, cv_folds=cv_folds) for ind in pop])
        gen_best_idx = np.argmax(fitnesses)
        gen_best_fit = fitnesses[gen_best_idx]
        if gen_best_fit > best_fit:
            best_fit = gen_best_fit
            best = pop[gen_best_idx].copy()
        history.append(best_fit)
        if (gen+1) % 5 == 0 or gen==0:
            print(f"Gen {gen+1}/{generations}: best fitness = {best_fit:.4f} selected_features = {best.sum()}")

    return {'best_chromosome': best, 'best_fitness': best_fit, 'history': history}

# -------------------------
# Main pipeline
# -------------------------
def main(csv_path, target_col=None, output_dir='results'):
    os.makedirs(output_dir, exist_ok=True)
    df = load_dataset(csv_path)
    print("Dataset shape:", df.shape)
    X, y = preprocess(df, target_col=target_col)
    print("Preprocessed X shape:", X.shape)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    print("Train/test sizes:", X_train.shape, X_test.shape)

    # 1) KNN on original dataset
    print("\nRunning KNN on original dataset...")
    orig_results = evaluate_knn(X_train, X_test, y_train, y_test, n_neighbors=K)
    print("Original dataset metrics:")
    print(f"Accuracy: {orig_results['accuracy']:.4f}, Precision: {orig_results['precision']:.4f}, Recall: {orig_results['recall']:.4f}, F1: {orig_results['f1']:.4f}")
    print("Confusion matrix:\n", orig_results['confusion_matrix'])

    # Save original report
    with open(os.path.join(output_dir, 'original_metrics.txt'), 'w') as f:
        f.write(str(orig_results))

    # 2) Run GA on training set for feature selection
    print("\nRunning Genetic Algorithm for feature selection...")
    ga_out = run_ga(X_train, y_train,
                    pop_size=GA_POP_SIZE, generations=GA_GENERATIONS,
                    crossover_prob=GA_CROSSOVER_PROB, mutation_prob=GA_MUTATION_PROB,
                    cv_folds=CV_FOLDS)

    best_chrom = ga_out['best_chromosome']
    selected_indices = [i for i, b in enumerate(best_chrom) if b == 1]
    selected_feature_names = [X.columns[i] for i in selected_indices]
    print(f"GA selected {len(selected_indices)} features: {selected_feature_names}")
    with open(os.path.join(output_dir, 'selected_features.txt'), 'w') as f:
        f.write('\n'.join(selected_feature_names))

    # 3) Rerun KNN on reduced dataset
    print("\nEvaluating KNN on GA-reduced dataset (selected features)...")
    if len(selected_indices) == 0:
        print("No features selected by GA; aborting reduced run.")
        reduced_results = None
    else:
        X_train_sub = X_train.iloc[:, selected_indices]
        X_test_sub = X_test.iloc[:, selected_indices]
        reduced_results = evaluate_knn(X_train_sub, X_test_sub, y_train, y_test, n_neighbors=K)
        print("Reduced dataset metrics:")
        print(f"Accuracy: {reduced_results['accuracy']:.4f}, Precision: {reduced_results['precision']:.4f}, Recall: {reduced_results['recall']:.4f}, F1: {reduced_results['f1']:.4f}")
        print("Confusion matrix:\n", reduced_results['confusion_matrix'])
        with open(os.path.join(output_dir, 'reduced_metrics.txt'), 'w') as f:
            f.write(str(reduced_results))

    # 4) Plot GA fitness history
    plt.figure(figsize=(8,4))
    plt.plot(ga_out['history'])
    plt.title('GA best fitness over generations')
    plt.xlabel('Generation')
    plt.ylabel('CV Accuracy (best)')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'ga_history.png'))
    print(f"\nAll results saved to {output_dir}/")

    # Print final summary
    summary = {
        'original_accuracy': orig_results['accuracy'],
        'original_precision': orig_results['precision'],
        'original_recall': orig_results['recall'],
        'original_f1': orig_results['f1'],
        'reduced_accuracy': reduced_results['accuracy'] if reduced_results else None,
        'reduced_precision': reduced_results['precision'] if reduced_results else None,
        'reduced_recall': reduced_results['recall'] if reduced_results else None,
        'reduced_f1': reduced_results['f1'] if reduced_results else None,
        'selected_features': selected_feature_names
    }
    pd.DataFrame([summary]).to_csv(os.path.join(output_dir, 'summary.csv'), index=False)
    print("Summary saved.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Heart disease KNN + GA feature selection pipeline")
    parser.add_argument('--csv', required=True, help='path to heart csv (e.g. heart.csv)')
    parser.add_argument('--target_col', default=None, help='name of target column if not auto-detected')
    parser.add_argument('--out', default='results', help='output folder')
    args = parser.parse_args()
    main(args.csv, target_col=args.target_col, output_dir=args.out)
