# Simulador SIGINT / EW en Streamlit

Versión web del simulador didáctico de correlación de interceptaciones
goniométricas multisensor. El escenario es ficticio y cartesiano (0–1000
unidades); no utiliza cartografía real ni controla receptores o transmisores.

## Despliegue en Streamlit Community Cloud

1. Sube el contenido de esta carpeta a un repositorio de GitHub.
2. En [Streamlit Community Cloud](https://share.streamlit.io/), crea una app
   indicando el repositorio y `app.py` como archivo principal.
3. Streamlit instalará las dependencias de `requirements.txt`.

Para ejecutarlo localmente:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

## Sesiones y datos

Cada sesión de usuario utiliza una base de datos SQLite `:memory:` separada.
No se crea ni se necesita un archivo de base de datos, y los datos de otros
usuarios no se comparten. Configuración, transmisiones, interceptaciones,
emisiones fusionadas y soluciones de localización solo existen en memoria:
se pierden al finalizar la sesión o reiniciar el proceso de la aplicación.
No hay un botón de borrar datos porque no se guardan de forma persistente.

## Funcionalidad

- **Simulación:** iniciar, pausar, reanudar y detener el escenario; movimiento
  de emisores, bearings observados con error y emisiones fusionadas activas.
- **Localizaciones:** consultar las emisiones de la sesión y ver el heatmap
  histórico de soluciones derivadas de bearings.
- **Configuración:** modificar cantidad y posición de sensores, error angular,
  cantidad y velocidad de emisores, probabilidad de transmisión, ruido RF,
  modo de fusión, tolerancias y umbral.

Las tolerancias del modo avanzado se pueden ajustar individualmente. Los
perfiles RF se generan para la sesión y el correlador compara observaciones,
sin utilizar el identificador de transmisión como evidencia de asociación.

## Pruebas

```powershell
python -m unittest discover -s tests -v
```
