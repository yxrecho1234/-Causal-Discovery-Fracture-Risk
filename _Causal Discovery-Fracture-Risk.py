"""
Causal-Guided Ensemble (CGE) Model Framework
==============================================
A machine learning framework that integrates causal inference with ensemble learning
for improved predictive performance on imbalanced classification tasks.

"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve, auc, recall_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')


class CausalGuidedEnsemble:
    """
    Causal-Guided Ensemble (CGE) Classifier
    
    This model combines multiple base learners with causal feature weighting
    to improve prediction accuracy on classification tasks.
    
    Parameters:
    -----------
    base_models : list of tuples
        List of (name, model) tuples for base learners
    alpha : float, default=0.8
        Weight parameter for causal feature importance (0-1)
    n_folds : int, default=5
        Number of folds for cross-validation
    random_state : int, default=42
        Random seed for reproducibility
    """
    
    def __init__(self, base_models=None, alpha=0.8, n_folds=5, random_state=42):
        self.alpha = alpha
        self.n_folds = n_folds
        self.random_state = random_state
        
        if base_models is None:
            self.base_models = [
                ('lr', LogisticRegression(max_iter=1000, solver='liblinear', 
                                         random_state=random_state)),
                ('rf', RandomForestClassifier(n_estimators=100, max_depth=10, 
                                             min_samples_leaf=5, random_state=random_state)),
                ('xgb', XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                                     eval_metric='logloss', random_state=random_state))
            ]
        else:
            self.base_models = base_models
            
        self.meta_learner = LogisticRegression(max_iter=1000, solver='liblinear', 
                                               random_state=random_state)
        
    def fit(self, X, y, causal_scores):
        """
        Fit the CGE model
        
        Parameters:
        -----------
        X : pd.DataFrame or np.ndarray
            Feature matrix
        y : pd.Series or np.ndarray
            Target vector
        causal_scores : pd.Series
            Causal importance scores for features (indexed by feature names)
        """
        if isinstance(X, pd.DataFrame):
            X_arr = X.values
            feature_names = X.columns
        else:
            X_arr = X
            feature_names = [f'feature_{i}' for i in range(X.shape[1])]
        
        # Generate out-of-fold predictions from base models
        skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, 
                             random_state=self.random_state)
        oof_meta_features = np.zeros((X_arr.shape[0], len(self.base_models)))
        
        for model_idx, (name, model) in enumerate(self.base_models):
            for train_idx, val_idx in skf.split(X_arr, y):
                model.fit(X_arr[train_idx], y.iloc[train_idx] if hasattr(y, 'iloc') else y[train_idx])
                pred_proba = model.predict_proba(X_arr[val_idx])[:, 1]
                oof_meta_features[val_idx, model_idx] = pred_proba
        
        # Apply causal weighting to features
        causal_weights = 1 + self.alpha * causal_scores.abs().reindex(
            feature_names, fill_value=0.0
        )
        X_weighted = X_arr * causal_weights.values
        
        # Combine base predictions with weighted features
        X_meta = np.hstack([oof_meta_features, X_weighted])
        
        # Train meta-learner
        self.meta_learner.fit(X_meta, y)
        
        # Store for prediction
        self.causal_weights = causal_weights
        self.feature_names = feature_names
        
        return self
    
    def predict_proba(self, X):
        """
        Predict class probabilities
        
        Parameters:
        -----------
        X : pd.DataFrame or np.ndarray
            Feature matrix
            
        Returns:
        --------
        np.ndarray : Predicted probabilities for each class
        """
        if isinstance(X, pd.DataFrame):
            X_arr = X.values
        else:
            X_arr = X
        
        # Get base model predictions
        base_predictions = np.zeros((X_arr.shape[0], len(self.base_models)))
        for idx, (name, model) in enumerate(self.base_models):
            base_predictions[:, idx] = model.predict_proba(X_arr)[:, 1]
        
        # Apply causal weighting
        X_weighted = X_arr * self.causal_weights.values
        
        # Combine features
        X_meta = np.hstack([base_predictions, X_weighted])
        
        return self.meta_learner.predict_proba(X_meta)
    
    def predict(self, X):
        """Predict class labels"""
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


class ModelEvaluator:
    """
    Comprehensive model evaluation framework
    """
    
    def __init__(self):
        self.results = {}
        self.predictions = {}
    
    def evaluate_model(self, model, X, y, model_name, causal_scores=None):
        """
        Evaluate a single model
        
        Parameters:
        -----------
        model : estimator object
            The model to evaluate
        X : pd.DataFrame or np.ndarray
            Feature matrix
        y : pd.Series or np.ndarray
            Target vector
        model_name : str
            Name of the model
        causal_scores : pd.Series, optional
            Causal scores (required for CGE model)
        """
        print(f"Evaluating model: {model_name}...")
        
        # Fit model
        if isinstance(model, CausalGuidedEnsemble):
            if causal_scores is None:
                raise ValueError("Causal scores required for CGE model")
            model.fit(X, y, causal_scores)
        elif model_name == 'Logistic Regression':
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('model', model)
            ])
            pipeline.fit(X, y)
            model = pipeline
        else:
            model.fit(X, y)
        
        # Get predictions
        y_pred_proba = model.predict_proba(X)[:, 1]
        y_pred_binary = (y_pred_proba > 0.5).astype(int)
        
        # Calculate metrics
        self.results[model_name] = {
            'AUC': roc_auc_score(y, y_pred_proba),
            'Recall': recall_score(y, y_pred_binary),
            'F1 Score': f1_score(y, y_pred_binary)
        }
        
        self.predictions[model_name] = y_pred_proba
        print(f"  ✓ {model_name} evaluation completed.")
        
        return model
    
    def get_results_dataframe(self):
        """Return results as a formatted DataFrame"""
        return pd.DataFrame(self.results).T.round(4)
    
    def plot_roc_curves(self, y_true, figsize=(10, 10), colors=None):
        """
        Plot ROC curves for all evaluated models
        
        Parameters:
        -----------
        y_true : array-like
            True labels
        figsize : tuple, default=(10, 10)
            Figure size
        colors : dict, optional
            Color mapping for each model
        """
        if colors is None:
            colors = {
                'XGBoost': '#003366',
                'Random Forest': '#CC6600',
                'Logistic Regression': '#6699CC',
                'CGE': '#FFC107'
            }
        
        plt.figure(figsize=figsize)
        
        for model_name, y_pred in self.predictions.items():
            fpr, tpr, _ = roc_curve(y_true, y_pred)
            roc_auc = auc(fpr, tpr)
            color = colors.get(model_name, '#000000')
            plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc:.4f})', 
                    color=color)
        
        plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--', 
                label='Random Guess (AUC = 0.50)')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.0])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve Comparison')
        plt.legend(loc="lower right")
        plt.gca().set_aspect('equal', adjustable='box')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.show()
    
    def plot_metrics_comparison(self, figsize=(16, 7), colors=None):
        """
        Plot bar charts comparing Recall and F1 Score
        
        Parameters:
        -----------
        figsize : tuple, default=(16, 7)
            Figure size
        colors : dict, optional
            Color mapping for each model
        """
        if colors is None:
            colors = {
                'XGBoost': '#003366',
                'Random Forest': '#CC6600',
                'Logistic Regression': '#6699CC',
                'CGE': '#FFC107'
            }
        
        model_names = list(self.results.keys())
        recall_values = [self.results[m]['Recall'] for m in model_names]
        f1_values = [self.results[m]['F1 Score'] for m in model_names]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Recall comparison
        bar_colors = [colors.get(name, '#000000') for name in model_names]
        bars1 = ax1.bar(model_names, recall_values, color=bar_colors)
        ax1.set_ylabel('Recall')
        ax1.set_title('Recall Comparison')
        ax1.set_ylim(0, max(recall_values) * 1.2)
        ax1.grid(axis='y', linestyle='--', alpha=0.7)
        
        for bar in bars1:
            height = bar.get_height()
            ax1.annotate(f'{height:.4f}', 
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points", 
                        ha='center', va='bottom')
        
        # F1 Score comparison
        bars2 = ax2.bar(model_names, f1_values, color=bar_colors)
        ax2.set_ylabel('F1 Score')
        ax2.set_title('F1 Score Comparison')
        ax2.set_ylim(0, max(f1_values) * 1.2)
        ax2.grid(axis='y', linestyle='--', alpha=0.7)
        
        for bar in bars2:
            height = bar.get_height()
            ax2.annotate(f'{height:.4f}', 
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points", 
                        ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()


def load_data(feature_file, target_file, causal_file, id_column='id'):
    """
    Load and merge data from CSV files
    
    Parameters:
    -----------
    feature_file : str
        Path to feature data CSV
    target_file : str
        Path to target data CSV
    causal_file : str
        Path to causal scores CSV
    id_column : str, default='id'
        Name of the ID column
        
    Returns:
    --------
    X : pd.DataFrame
        Feature matrix
    y : pd.Series
        Target vector
    causal_scores : pd.Series
        Causal importance scores
    """
    try:
        feature_df = pd.read_csv(feature_file)
        target_df = pd.read_csv(target_file)
        causal_df = pd.read_csv(causal_file)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"Error loading files: {e}")
    
    # Merge on ID column
    feature_df.set_index(id_column, inplace=True)
    target_df.set_index(id_column, inplace=True)
    
    common_ids = feature_df.index.intersection(target_df.index)
    merged_df = pd.concat([feature_df.loc[common_ids], target_df.loc[common_ids]], axis=1)
    
    # Assuming target column is named 'target'
    y = merged_df['target']
    X = merged_df.drop(columns=['target'])
    
    # Load causal scores
    causal_scores = causal_df.set_index('feature_name')['causal_score']
    causal_scores_aligned = causal_scores.reindex(X.columns, fill_value=0.0)
    
    print(f"Data loaded successfully:")
    print(f"  - Number of samples: {X.shape[0]}")
    print(f"  - Number of features: {X.shape[1]}")
    print(f"  - Target distribution: {y.value_counts().to_dict()}")
    print("-" * 60)
    
    return X, y, causal_scores_aligned


def main():
    """
    Main execution function - demonstrates the CGE framework
    """
    # Example usage (replace with your data paths)
    print("=" * 60)
    print("Causal-Guided Ensemble (CGE) Framework")
    print("=" * 60)
    
    # Load your data
    # X, y, causal_scores = load_data('features.csv', 'targets.csv', 'causal_scores.csv')
    
    # For demonstration, create synthetic data
    print("\nGenerating synthetic demonstration data...")
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=1000, n_features=20, n_informative=15,
                               n_redundant=5, random_state=42, flip_y=0.1)
    X = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(20)])
    y = pd.Series(y)
    
    # Create synthetic causal scores
    causal_scores = pd.Series(
        np.random.uniform(0, 1, 20),
        index=X.columns
    )
    
    print(f"  - Samples: {X.shape[0]}")
    print(f"  - Features: {X.shape[1]}")
    print("-" * 60)
    
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    # Define baseline models
    baseline_models = [
        ('XGBoost', XGBClassifier(n_estimators=100, random_state=42, 
                                  eval_metric='logloss')),
        ('Random Forest', RandomForestClassifier(n_estimators=100, max_depth=10, 
                                                 min_samples_leaf=5, random_state=42)),
        ('Logistic Regression', LogisticRegression(random_state=42)),
    ]
    
    # Evaluate baseline models
    print("\nEvaluating baseline models...")
    print("-" * 60)
    for name, model in baseline_models:
        evaluator.evaluate_model(model, X, y, name)
    
    # Evaluate CGE model
    print("\nEvaluating CGE model...")
    print("-" * 60)
    cge_model = CausalGuidedEnsemble(alpha=0.8, n_folds=5, random_state=42)
    evaluator.evaluate_model(cge_model, X, y, 'CGE', causal_scores=causal_scores)
    
    # Display results
    print("\n" + "=" * 60)
    print("Model Performance Summary")
    print("-" * 60)
    results_df = evaluator.get_results_dataframe()
    print(results_df)
    print("=" * 60)
    
    # Visualize results
    print("\nGenerating visualizations...")
    evaluator.plot_roc_curves(y)
    evaluator.plot_metrics_comparison()
    
    print("\nEvaluation completed successfully!")


if __name__ == "__main__":
    main()