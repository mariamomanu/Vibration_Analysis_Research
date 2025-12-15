import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle
import os

class LiquidLevelPredictor:
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.best_model = None
        self.best_model_name = None
        
    def load_data(self, features_file='extracted_features.csv'):
        
        df = pd.read_csv(features_file)
        print(f"Loaded {len(df)} samples")
        
        # Separate features and target and remove metadata columns
        exclude_cols = ['liquid_level', 'container_type', 'liquid_type', 'timestamp', 'filename']
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        # check for NaN values, and if find any, replace with 0
        nan_count = df[feature_cols].isna().sum().sum()
        if nan_count > 0:
            print(f"\nFound {nan_count} missing values (NaN)")
            print("Filling missing values with 0")
            df[feature_cols] = df[feature_cols].fillna(0)
        
        # check for infinity values and replace them with large nr
        inf_count = np.isinf(df[feature_cols].values).sum()
        if inf_count > 0:
            print(f"Found {inf_count} infinity values")
            print("Replace infinity values with large numbers")
            df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], 0)
        
        X = df[feature_cols].values
        y = df['liquid_level'].values
        
        print(f"Features: {X.shape[1]}")
        print(f"Samples per level:")
        for level in sorted(df['liquid_level'].unique()):
            count = len(df[df['liquid_level'] == level])
            print(f"  {level}%: {count} samples")
        
        return X, y, feature_cols
    
    # split and scale the data
    def prepare_data(self, X, y, test_size=0.2, random_state=42):
        

        # split into train and test
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"Training samples: {len(X_train)}")
        print(f"Testing samples: {len(X_test)}")
        
        # scale features (for SVM and Neural Networks)
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def train_random_forest(self, X_train, y_train):

        print("Training Random Forest model")
        
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=20,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        self.models['Random Forest'] = model
        
        return model
    
    def train_svm(self, X_train, y_train):

        print("Training SVM (support Vector Machine) model")
        
        model = SVR(
            kernel='rbf',
            C=100,
            gamma='scale',
            epsilon=0.1
        )
        
        model.fit(X_train, y_train)
        self.models['SVM'] = model

        return model
    
    def train_neural_network(self, X_train, y_train):

        print("Training Neural Network model")
        
        model = MLPRegressor(
            hidden_layer_sizes=(100, 50, 25),  # 3 hidden layers
            activation='relu',                  # Activation function
            solver='adam',                      # Optimizer
            alpha=0.001,                        # Regularization
            max_iter=1000,                      # Max iterations
            random_state=42,
            early_stopping=True,                # Stop if not improving
            validation_fraction=0.2             # Use 20% for validation
        )
        
        model.fit(X_train, y_train)
        self.models['Neural Network'] = model
        
        return model
    
    def evaluate_model(self, model, X_test, y_test, model_name):
        predictions = model.predict(X_test)
        
        # metrics
        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        r2 = r2_score(y_test, predictions)
        
        # calc accuracy within tolerances
        errors = np.abs(predictions - y_test)
        within_5 = np.mean(errors <= 5) * 100
        within_10 = np.mean(errors <= 10) * 100
        within_15 = np.mean(errors <= 15) * 100
        
        results = {
            'model': model_name,
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'within_5': within_5,
            'within_10': within_10,
            'within_15': within_15
        }
        
        return results, predictions
    
    def train_all_models(self, X_train, y_train, X_test, y_test):

        print("Training and evaluating all models")
        
        self.train_random_forest(X_train, y_train)
        self.train_svm(X_train, y_train)
        self.train_neural_network(X_train, y_train)
        
        print("Evaluating the results")
        
        all_results = []
        all_predictions = {}
        
        for model_name, model in self.models.items():
            results, predictions = self.evaluate_model(model, X_test, y_test, model_name)
            all_results.append(results)
            all_predictions[model_name] = predictions
            
            print(f"\n{model_name}:")
            print(f"  MAE (Mean Absolute Error): {results['mae']:.2f}%")
            print(f"  RMSE (Root Mean Square Error): {results['rmse']:.2f}%")
            print(f"  R2 Score: {results['r2']:.3f}")
            print(f"  Accuracy within ±5%: {results['within_5']:.1f}%")
            print(f"  Accuracy within ±10%: {results['within_10']:.1f}%")
            print(f"  Accuracy within ±15%: {results['within_15']:.1f}%")
        
        # find the best model (by lowest MAE)
        results_df = pd.DataFrame(all_results)
        best_idx = results_df['mae'].idxmin()
        self.best_model_name = results_df.loc[best_idx, 'model']
        self.best_model = self.models[self.best_model_name]
        
        print(f"BEST MODEL: {self.best_model_name}")
        print(f"MAE: {results_df.loc[best_idx, 'mae']:.2f}%")

        
        return results_df, all_predictions, y_test
    
    def plot_results(self, results_df, all_predictions, y_test):

        print("Plotting results to visualize models' performance")
        
        fig = plt.figure(figsize=(15, 10))
        
        # model comparison - MAE
        ax1 = plt.subplot(2, 3, 1)
        ax1.bar(results_df['model'], results_df['mae'], color=['#3498db', '#e74c3c', '#2ecc71'])
        ax1.set_ylabel('Mean Absolute Error (%)')
        ax1.set_title('Model Comparison - MAE', fontweight='bold')
        ax1.set_ylim([0, max(results_df['mae']) * 1.2])
        for i, v in enumerate(results_df['mae']):
            ax1.text(i, v + 0.5, f'{v:.2f}%', ha='center', fontweight='bold')
        
        # model comparison - R2 score
        ax2 = plt.subplot(2, 3, 2)
        ax2.bar(results_df['model'], results_df['r2'], color=['#3498db', '#e74c3c', '#2ecc71'])
        ax2.set_ylabel('R2 Score')
        ax2.set_title('Model Comparison - R2 Score', fontweight='bold')
        ax2.set_ylim([0, 1])
        for i, v in enumerate(results_df['r2']):
            ax2.text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')
        
        # accuracy within tolerance
        ax3 = plt.subplot(2, 3, 3)
        x = np.arange(len(results_df))
        width = 0.25
        ax3.bar(x - width, results_df['within_5'], width, label='±5%', color='#2ecc71')
        ax3.bar(x, results_df['within_10'], width, label='±10%', color='#3498db')
        ax3.bar(x + width, results_df['within_15'], width, label='±15%', color='#e67e22')
        ax3.set_ylabel('Accuracy (%)')
        ax3.set_title('Accuracy Within Tolerance', fontweight='bold')
        ax3.set_xticks(x)
        ax3.set_xticklabels(results_df['model'], rotation=45, ha='right')
        ax3.legend()
        ax3.set_ylim([0, 100])
        
        # prediction vs actual for each model
        colors = ['#3498db', '#e74c3c', '#2ecc71']
        for idx, (model_name, predictions) in enumerate(all_predictions.items()):
            ax = plt.subplot(2, 3, 4 + idx)
            ax.scatter(y_test, predictions, alpha=0.6, s=50, color=colors[idx])
            ax.plot([0, 100], [0, 100], 'k--', lw=2, label='Perfect prediction')
            ax.set_xlabel('Actual Liquid Level (%)')
            ax.set_ylabel('Predicted Liquid Level (%)')
            ax.set_title(f'{model_name}', fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.set_xlim([-5, 105])
            ax.set_ylim([-5, 105])
        
        plt.tight_layout()
        plt.savefig('model_results.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_best_model(self, filename='best_model.pkl'):
        print("Save the best model to disk")
        
        model_data = {
            'model': self.best_model,
            'scaler': self.scaler,
            'model_name': self.best_model_name
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Best model ({self.best_model_name}) saved to: {filename}")
        
    def predict_liquid_level(self, features):
        features_scaled = self.scaler.transform(features.reshape(1, -1))
        prediction = self.best_model.predict(features_scaled)[0]
        return prediction


def main():
    
    print("Liquid level model pipeline")

    predictor = LiquidLevelPredictor()
    
    X, y, feature_cols = predictor.load_data('extracted_features_water_oil.csv')
    
    X_train, X_test, y_train, y_test = predictor.prepare_data(X, y)
    
    results_df, all_predictions, y_test = predictor.train_all_models(
        X_train, y_train, X_test, y_test
    )
    
    predictor.plot_results(results_df, all_predictions, y_test)
    
    predictor.save_best_model('best_model.pkl')
    
    # summary
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print("\nFiles created:")
    print("best_model.pkl - Trained model")
    print("model_results.png - Performance visualizations")


if __name__ == "__main__":
    main()