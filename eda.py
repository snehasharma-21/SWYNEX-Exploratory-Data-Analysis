import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('cleaned_breast_cancer_dataset.csv')
print("Shape:", df.shape)
print(df['DIAGNOSIS'].value_counts())

sns.set(style="whitegrid")

plt.figure(figsize=(8,5))
sns.countplot(x='DIAGNOSIS', data=df, palette='Set2')
plt.title('Diagnosis Count: Benign vs Malignant')
plt.savefig('1_DIAGNOSIS_count.png')
plt.close()

plt.figure(figsize=(8,5))
sns.histplot(data=df, x='mean_radius', hue='DIAGNOSIS', kde=True, palette='Set1')
plt.title('Mean Radius: Malignant tumors are larger')
plt.savefig('2_mean_radius.png')
plt.close()

plt.figure(figsize=(8,5))
sns.histplot(data=df, x='mean_area', hue='DIAGNOSIS', kde=True, palette='Set1')
plt.title('Mean Area: Malignant has much larger area')
plt.savefig('3_mean_area.png')
plt.close()

plt.figure(figsize=(10,8))
cols = ['mean_radius','mean_texture','mean_perimeter','mean_area','mean_smoothness','mean_compactness','mean_concavity','mean_concave_points','mean_symmetry','mean_fractal_dimension']
sns.heatmap(df[cols].corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation: Radius, Perimeter, Area move together')
plt.savefig('4_correlation.png')
plt.close()

plt.figure(figsize=(8,5))
sns.boxplot(x='DIAGNOSIS', y='worst_radius', data=df, palette='Set2')
plt.title('Worst Radius separates Benign vs Malignant best')
plt.savefig('5_worst_radius.png')
plt.close()

print("EDA Done! 5 graphs saved.")
print(df.describe().T)
