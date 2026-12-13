# Clasificación automática de requisitos de software

Proyecto de Inteligencia Artificial. Se entrenan Naive Bayes multinomial y Random Forest para clasificar requisitos en inglés como funcionales, de seguridad, de rendimiento o de usabilidad.

## Ejecutar en Google Colab

Abre [Google Colab](https://colab.research.google.com/), elige **Subir notebook** y selecciona `Clasificacion_requisitos.ipynb`. Elige **Entorno de ejecución → Ejecutar todas**. El notebook ya incluye los resultados de la ejecución de referencia y puede volver a generarlos sin el resto del proyecto.

Si Colab no puede descargar el conjunto de datos, descarga el ZIP original desde la [ficha de Kaggle](https://www.kaggle.com/datasets/iamsouvik/software-requirements-dataset), renómbralo a `software-requirements-dataset.zip` y súbelo a la raíz del entorno en Colab. El código también acepta ese archivo en una ejecución local.

## Ejecutar el código y el prototipo

Con Python 3.12, descomprime el paquete, abre una terminal dentro de la carpeta del proyecto y ejecuta:

```text
python -m pip install -r requirements.txt
python experimentos.py
python app.py
```

Abre [http://127.0.0.1:8000/](http://127.0.0.1:8000/). Escribe un requisito en inglés o pulsa **Usar un ejemplo**, luego selecciona **Clasificar**. La aplicación muestra la categoría y cuatro probabilidades estimadas por el modelo. Al ejecutar el prototipo usando el modelo que ya viene en `resultados/modelo.joblib`, se puede omitir `python experimentos.py`. Pulsa `Ctrl+C` en la terminal para cerrar el servidor.

## Cómo se hizo el experimento

- Fuente original de Kaggle con 626 registros repartidos entre `nfr.txt` y `test.txt`. Las etiquetas usadas son F, SE, PE y US.
- Tras revisar los textos duplicados y las etiquetas contradictorias, se seleccionaron 160 requisitos con semilla 42, 40 por clase.
- Se reservaron 32 para prueba. En los otros 128 se aplicó validación cruzada estratificada con cinco particiones. Los seis modelos candidatos usaron las mismas particiones.
- El vectorizador se ajustó dentro de cada partición de entrenamiento. Se eligió la configuración por su F1 macro medio de validación y después se evaluó una sola vez en los 32 casos reservados.
- Ganó Naive Bayes con α de 0,1, F1 macro medio de 0,785 en validación, exactitud de 0,750 y F1 macro de 0,741 en la prueba.

## Archivos

- `experimentos.py` contiene la descarga, limpieza, entrenamiento, comparación y evaluación.
- `Clasificacion_requisitos.ipynb` contiene el mismo experimento en formato notebook con resultados visibles.
- `app.py` e `index.html` sirven la interfaz web local.
- `requirements.txt` fija el entorno de referencia.
- `resultados/` incluye métricas, matrices y gráficas, predicciones de prueba con referencias al archivo fuente y el modelo entrenado.
- El ZIP original del dataset se obtiene desde su fuente. La huella SHA-256 de la versión utilizada es `9de7183dda1c818f46d29ac06d9668f0dcd63dfb8b2bd0aff8c816f646c366af`.

## Puntos para la exposición

1. Primer integrante. Explicar qué categorías se predicen, cómo se eligieron 40 requisitos por clase y cómo se convierte un texto en conteos.
2. Segundo integrante. Explicar por qué elegimos con F1 macro de validación y qué muestran los 24 aciertos y los errores en usabilidad.
3. Demostración. El ejemplo de la interfaz fija un límite de tres segundos para generar un informe y el modelo lo clasifica como rendimiento.
4. Si preguntan por generalización, mencionar que la prueba contiene ocho ejemplos por clase, que los textos son en inglés y que la fuente no conserva identificadores de proyecto que permitan una división por proyectos completos.
