import mlflow
import mlflow.sklearn
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

# Configuración del experimento
mlflow.set_experiment("Tarea_MIOTI_Diabetes")

def ejecutar_entrenamiento(n_estimators, max_depth):
    # Cargar datos
    datos = load_diabetes()
    X_train, X_test, y_train, y_test = train_test_split(datos.data, datos.target, test_size=0.2)

    # Iniciar el registro en MLflow
    with mlflow.start_run(run_name=f"RF_est_{n_estimators}_depth_{max_depth}"):
        
        # Definir y entrenar modelo
        modelo = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth)
        modelo.fit(X_train, y_train)
        
        # Métricas
        predicciones = modelo.predict(X_test)
        mse = mean_squared_error(y_test, predicciones)
        
        # --- REGISTRO EN MLFLOW ---
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_metric("mse", mse)
        mlflow.sklearn.log_model(modelo, "modelo_diabetes")
        
        print(f"Entrenamiento terminado: n_estimators={n_estimators}, MSE={mse:.2f}")

if __name__ == "__main__":
    # Ejecutamos dos pruebas con distintos parámetros
    ejecutar_entrenamiento(n_estimators=50, max_depth=3)
    ejecutar_entrenamiento(n_estimators=150, max_depth=10)