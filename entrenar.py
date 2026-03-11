import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Configurar el nombre del experimento
mlflow.set_experiment("Mi_Experimento_MIOTI")

# Cargar datos de ejemplo
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.2, random_state=42)

# Iniciar el registro en MLflow
with mlflow.start_run(run_name="Bosque_Aleatorio_v1"):
    # Definir hiperparámetros
    params = {"n_estimators": 50, "max_depth": 3}
    mlflow.log_params(params)
    
    # Entrenar el modelo
    clf = RandomForestClassifier(**params)
    clf.fit(X_train, y_train)
    
    # Predecir y calcular métricas
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    # Registrar métrica
    mlflow.log_metric("accuracy", acc)
    
    # Guardar el modelo en MLflow
    mlflow.sklearn.log_model(clf, "modelo_random_forest")
    
    print(f"Entrenamiento completado. Accuracy: {acc}")
