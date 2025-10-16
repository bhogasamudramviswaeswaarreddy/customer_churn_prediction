from sklearn.ensemble import RandomForestClassifier
import pickle

def train_model(X_train, y_train):
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    with open('artifacts/model.pkl', 'wb') as f:
        pickle.dump(model, f)
    return model
