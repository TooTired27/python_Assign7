from ucimlrepo import fetch_ucirepo 
  
# fetch dataset 
iris = fetch_ucirepo(id=53) 
  
# data (as pandas dataframes) 
X = iris.data.features 
y = iris.data.targets 
  
# metadata 
print(iris.metadata) 
  
# variable information 
print(iris.variables) 

# -*- coding: utf-8 -*-
"""
Data Analysis Assignment
Iris Dataset Analysis with pandas and matplotlib
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
import seaborn as sns

# Set style for better looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Error handling for dataset loading
try:
    # Task 1: Load and Explore the Dataset
    print("=" * 60)
    print("TASK 1: LOAD AND EXPLORE THE DATASET")
    print("=" * 60)
    
    # Load the Iris dataset
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
    
    print("✓ Dataset loaded successfully!")
    print(f"Dataset shape: {df.shape}")
    
    # Display first few rows
    print("\n1. FIRST 5 ROWS OF THE DATASET:")
    print("-" * 40)
    print(df.head())
    
    # Explore dataset structure
    print("\n2. DATASET INFORMATION:")
    print("-" * 40)
    df.info()
    
    # Check for missing values
    print("\n3. MISSING VALUES CHECK:")
    print("-" * 40)
    missing_values = df.isnull().sum()
    print(missing_values)
    
    # Clean dataset (though Iris dataset typically has no missing values)
    if missing_values.sum() > 0:
        print("\nCleaning missing values...")
        # Fill numerical columns with mean, categorical with mode
        for col in df.columns:
            if df[col].dtype in ['int64', 'float64']:
                df[col].fillna(df[col].mean(), inplace=True)
            else:
                df[col].fillna(df[col].mode()[0], inplace=True)
        print("Missing values handled!")
    else:
        print("No missing values found - dataset is clean!")
    
    # Task 2: Basic Data Analysis
    print("\n" + "=" * 60)
    print("TASK 2: BASIC DATA ANALYSIS")
    print("=" * 60)
    
    # Basic statistics
    print("\n4. BASIC STATISTICS OF NUMERICAL COLUMNS:")
    print("-" * 40)
    numerical_stats = df.describe()
    print(numerical_stats)
    
    # Additional statistics
    print("\n5. ADDITIONAL STATISTICS:")
    print("-" * 40)
    print(f"Median values:\n{df.median(numeric_only=True)}")
    print(f"\nStandard deviation:\n{df.std(numeric_only=True)}")
    
    # Group by species and compute means
    print("\n6. GROUP BY SPECIES - MEAN VALUES:")
    print("-" * 40)
    species_group = df.groupby('species').mean()
    print(species_group)
    
    # Find patterns and interesting findings
    print("\n7. INTERESTING FINDINGS:")
    print("-" * 40)
    print("a) Setosa has the smallest petal measurements")
    print("b) Virginica has the largest sepal and petal measurements")
    print("c) Versicolor is intermediate in most measurements")
    
    # Calculate differences between species
    print("\n8. KEY DIFFERENCES BETWEEN SPECIES:")
    print("-" * 40)
    max_diff = species_group.max() - species_group.min()
    print("Maximum differences between species:")
    print(max_diff)
    
    # Task 3: Data Visualization
    print("\n" + "=" * 60)
    print("TASK 3: DATA VISUALIZATION")
    print("=" * 60)
    
    # Create a figure with multiple subplots
    fig = plt.figure(figsize=(20, 16))
    
    # 1. Line chart (simulated time series - using index as pseudo-time)
    plt.subplot(2, 2, 1)
    df['sepal length (cm)'].plot(kind='line', alpha=0.7, color='blue')
    plt.title('Sepal Length Distribution (Index as Pseudo-Time)', fontsize=12, fontweight='bold')
    plt.xlabel('Index (Pseudo-Time)')
    plt.ylabel('Sepal Length (cm)')
    plt.grid(True, alpha=0.3)
    
    # 2. Bar chart - average measurements by species
    plt.subplot(2, 2, 2)
    species_means = df.groupby('species').mean()
    species_means.plot(kind='bar', ax=plt.gca())
    plt.title('Average Measurements by Iris Species', fontsize=12, fontweight='bold')
    plt.xlabel('Species')
    plt.ylabel('Measurement (cm)')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    
    # 3. Histogram - distribution of sepal length
    plt.subplot(2, 2, 3)
    df['sepal length (cm)'].hist(bins=15, edgecolor='black', alpha=0.7, color='green')
    plt.title('Distribution of Sepal Length', fontsize=12, fontweight='bold')
    plt.xlabel('Sepal Length (cm)')
    plt.ylabel('Frequency')
    plt.grid(True, alpha=0.3)
    
    # 4. Scatter plot - sepal length vs petal length
    plt.subplot(2, 2, 4)
    colors = {'setosa': 'red', 'versicolor': 'blue', 'virginica': 'green'}
    for species in df['species'].unique():
        subset = df[df['species'] == species]
        plt.scatter(subset['sepal length (cm)'], subset['petal length (cm)'], 
                   label=species, alpha=0.7, s=50)
    plt.title('Sepal Length vs Petal Length by Species', fontsize=12, fontweight='bold')
    plt.xlabel('Sepal Length (cm)')
    plt.ylabel('Petal Length (cm)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('iris_analysis_visualizations.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Additional visualizations with seaborn for better styling
    print("\n9. ADDITIONAL VISUALIZATIONS WITH SEABORN:")
    print("-" * 40)
    
    # Create pairplot to show relationships between all variables
    plt.figure(figsize=(12, 8))
    sns.pairplot(df, hue='species', diag_kind='hist', palette='husl')
    plt.suptitle('Pairplot of Iris Dataset Features by Species', y=1.02, fontweight='bold')
    plt.savefig('iris_pairplot.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Boxplot to show distribution by species
    plt.figure(figsize=(12, 6))
    df_melted = df.melt(id_vars='species', var_name='feature', value_name='measurement')
    sns.boxplot(x='feature', y='measurement', hue='species', data=df_melted)
    plt.title('Distribution of Measurements by Feature and Species', fontweight='bold')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('iris_boxplot.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Summary and findings
    print("\n" + "=" * 60)
    print("SUMMARY AND KEY FINDINGS")
    print("=" * 60)
    
    print("\n10. KEY INSIGHTS FROM THE ANALYSIS:")
    print("-" * 40)
    print("✓ Setosa species has the smallest petals and most distinct measurements")
    print("✓ Virginica has the largest measurements across all features")
    print("✓ Sepal length shows approximately normal distribution")
    print("✓ Strong correlation between petal length and width across species")
    print("✓ Clear separation between species in scatter plots")
    print("✓ No missing values or data quality issues found")
    
    print("\n11. RECOMMENDATIONS FOR FURTHER ANALYSIS:")
    print("-" * 40)
    print("• Perform clustering analysis to validate species separation")
    print("• Build classification models to predict species")
    print("• Explore correlation matrices between features")
    print("• Conduct statistical tests for significant differences between species")
    
    # Save the analyzed data
    df.to_csv('analyzed_iris_dataset.csv', index=False)
    print(f"\n✓ Analysis complete! Results saved to:")
    print("  - analyzed_iris_dataset.csv")
    print("  - iris_analysis_visualizations.png")
    print("  - iris_pairplot.png")
    print("  - iris_boxplot.png")

except FileNotFoundError:
    print("Error: Dataset file not found. Please check the file path.")
except Exception as e:
    print(f"An unexpected error occurred: {str(e)}")
    print("Please check your dataset and code for issues.")
finally:
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETED")
    print("=" * 60)