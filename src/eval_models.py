# src/eval_models.py
import pickle
import pandas as pd
from train_models import FEATURE_COLS

def inspect_feature_importance():
    model_path = "data/processed/best_model.pkl"
    with open(model_path, "rb") as f:
        model = pickle.load(f)
        
    print("\n" + "="*60)
    print(f"FEATURE IMPORTANCE ANALYSIS ({type(model).__name__})")
    print("="*60)
    
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        imp_df = pd.DataFrame({
            "Feature": FEATURE_COLS,
            "Importance": importances
        }).sort_values(by="Importance", ascending=False)
        
        imp_df["Importance %"] = (imp_df["Importance"] * 100).round(2)
        print(imp_df.to_string(index=False))
    elif hasattr(model, "coef_"):
        coefs = model.coef_[0]
        imp_df = pd.DataFrame({
            "Feature": FEATURE_COLS,
            "Coefficient": coefs
        }).sort_values(by="Coefficient", ascending=False)
        print(imp_df.to_string(index=False))

if __name__ == "__main__":
    inspect_feature_importance()
