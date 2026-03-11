import mlflow
import mlflow.pyfunc
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

# 1. Cargar el modelo ganador usando su Run ID
logged_model = 'runs:/1f19f40f27574c11b00161053b5480b7/modelo_diabetes'
loaded_model = mlflow.pyfunc.load_model(logged_model)

# 2. Cargar datos nuevos para predecir
datos = load_diabetes()
X_train, X_test, y_train, y_test = train_test_split(datos.data, datos.target, test_size=0.2)

# 3. Hacer predicciones con el modelo cargado
predicciones = loaded_model.predict(X_test)

# 4. Mostrar resultados
print("Predicciones del modelo ganador:")
for i, pred in enumerate(predicciones[:5]):  # Mostramos las primeras 5
    print(f"  Muestra {i+1}: Predicho={pred:.2f} | Real={y_test[i]:.2f}")