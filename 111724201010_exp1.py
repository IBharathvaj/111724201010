import numpy as np

data = np.array([
    ['Sunny', 'Warm', 'Normal', 'Strong', 'Warm', 'Same', 'Yes'],
    ['Sunny', 'Warm', 'High', 'Strong', 'Warm', 'Same', 'Yes'],
    ['Rainy', 'Cold', 'High', 'Strong', 'Warm', 'Change', 'No'],
    ['Sunny', 'Warm', 'High', 'Strong', 'Cool', 'Change', 'Yes']
])

X = data[:, :-1]
y = data[:, -1]

S = X[0].copy()
G = [['?' for _ in range(len(S))]]

print("Initial Specific Hypothesis:", S)
print("Initial General Hypothesis:", G)

for i in range(len(X)):
    if y[i] == 'Yes':
        for j in range(len(S)):
            if X[i][j] != S[j]:
                S[j] = '?'
        G = [g for g in G if all(g[j] == '?' or g[j] == S[j] for j in range(len(S)))]
    else:
        new_G = []
        for g in G:
            for j in range(len(S)):
                if g[j] == '?' and S[j] != X[i][j]:
                    new_hypothesis = g.copy()
                    new_hypothesis[j] = S[j]
                    new_G.append(new_hypothesis)
        G = new_G

    print(f"\nAfter instance {i+1}:")
    print("S =", S)
    print("G =", G)

print("\nFinal Version Space Boundaries:")
print("Specific Boundary:", S)
print("General Boundary:", G)
