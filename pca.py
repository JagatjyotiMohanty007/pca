# Import libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Load Iris Dataset
iris = load_iris()

# Features and Target
X = iris.data
y = iris.target

# Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply PCA (Reduce 4 features to 2 Principal Components)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Create DataFrame
pca_df = pd.DataFrame(
    data=X_pca,
    columns=['Principal Component 1', 'Principal Component 2']
)

pca_df['Species'] = y

# Display first 5 rows
print(pca_df.head())

# Explained Variance Ratio
print("\nExplained Variance Ratio:")
print(pca.explained_variance_ratio_)

# Visualization
plt.figure(figsize=(8,6))

colors = ['red', 'green', 'blue']
labels = iris.target_names

for i in range(3):
    plt.scatter(
        pca_df.loc[pca_df['Species'] == i, 'Principal Component 1'],
        pca_df.loc[pca_df['Species'] == i, 'Principal Component 2'],
        c=colors[i],
        label=labels[i]
    )

plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.title('PCA on Iris Dataset')
plt.legend()
plt.grid(True)
plt.show()