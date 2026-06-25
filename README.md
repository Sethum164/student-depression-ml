# Student Depression — Data Preprocessing & Classification

A two-part machine learning project on a student mental-health dataset: a full data preprocessing/feature-engineering pipeline, followed by training and comparing multiple classification models to predict depression risk.

## Structure

```
Data-Preprocessing/
  data/                       # raw dataset
  notebooks/                  # individual preprocessing steps
    Handling missing data.ipynb
    Outlier removal.ipynb
    Encoding categorical variables.ipynb
    Normalization_scaling.ipynb
    Feature engineering.ipynb
    PCA.ipynb
  group_pipeline.ipynb        # combined end-to-end pipeline
  results/
    eda_visualizations/       # plots generated at each step
    outputs/                  # processed dataset at each stage

Classification-Model-Comparison/
  Logistic_Regression.ipynb
  Decision_Tree.ipynb
  Random_Forest.ipynb
  K-Nearest_Neighbors.ipynb
  Gaussian_Naive_Bayes.ipynb
  Gradient_Boosting.ipynb
  Model_Comparison.ipynb      # side-by-side performance comparison
```

## Pipeline overview

**Preprocessing**
- Missing data handling
- Outlier removal
- Categorical encoding
- Normalization / scaling
- Feature engineering (ANOVA F-test, Chi² test, correlation analysis)
- Dimensionality reduction (PCA)

**Modeling**
- Trained and evaluated six classification algorithms (Logistic Regression, Decision Tree, Random Forest, KNN, Gaussian Naive Bayes, Gradient Boosting)
- Compared models on the processed dataset to identify the best performer

## Tech Stack

Python, Jupyter, pandas, scikit-learn, matplotlib/seaborn

## Setup

```bash
git clone https://github.com/<your-username>/student-depression-ml.git
cd student-depression-ml
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

## Note

This is a coursework/academic project using a public dataset, intended for learning data preprocessing and classification techniques — not a clinical or diagnostic tool.
