# %% [markdown]
# # Clasificación automática de requisitos de software
#
# Clasificamos requisitos en inglés como funcionales, de seguridad, de rendimiento o de usabilidad.
# Comparamos Naive Bayes multinomial y Random Forest con Bag of Words y seis configuraciones.
# En Colab, ejecuta todas las celdas en orden. Los resultados se guardan en la carpeta `resultados`.
# El ZIP de Kaggle se descarga automáticamente. Si tu entorno bloquea la descarga, obtén el archivo
# original desde la ficha enlazada abajo y cárgalo en Colab con el nombre `software-requirements-dataset.zip`.
#
# Fuente: [Software Requirements Dataset, Kaggle](https://www.kaggle.com/datasets/iamsouvik/software-requirements-dataset).
# %% 
from collections import Counter
import hashlib
from io import BytesIO
from pathlib import Path
import platform
import re
import unicodedata
from urllib.request import Request, urlopen
from zipfile import ZipFile

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

SEMILLA = 42
POR_CLASE = 40
ETIQUETAS = {
    "F": "Funcional", "SE": "Seguridad", "PE": "Rendimiento", "US": "Usabilidad",
}
CLASES = list(ETIQUETAS.values())
URL = "https://www.kaggle.com/api/v1/datasets/download/iamsouvik/software-requirements-dataset"
NOMBRE_ZIP = Path("software-requirements-dataset.zip")
ARCHIVOS = ("nfr.txt", "test.txt")
SALIDA = Path("resultados")
SALIDA.mkdir(exist_ok=True)

print(f"Python {platform.python_version()} | scikit-learn {sklearn.__version__}")
print(f"pandas {pd.__version__} | NumPy {np.__version__} | Matplotlib {matplotlib.__version__}")

# %% [markdown]
# ## 1. Lectura y diagnóstico
#
# La etiqueta aparece antes del primer dos puntos. Los nombres originales de los archivos se
# conservan para rastrear cada fila. Se lee el corpus completo y se construye después una
# partición propia estratificada porque el archivo original `test.txt` carece de ejemplos PE.
# %% 
if NOMBRE_ZIP.is_file():
    archivo_zip = NOMBRE_ZIP.read_bytes()
else:
    peticion = Request(URL, headers={"User-Agent": "clasificacion-requisitos/1.0"})
    with urlopen(peticion, timeout=45) as respuesta:
        archivo_zip = respuesta.read()

huella_zip = hashlib.sha256(archivo_zip).hexdigest()
print(f"SHA-256 del archivo fuente: {huella_zip}")
registros = []
lineas_vacias = 0
with ZipFile(BytesIO(archivo_zip)) as corpus:
    for archivo in ARCHIVOS:
        lineas = corpus.read(archivo).decode("utf-8-sig").splitlines()
        for numero, linea in enumerate(lineas, start=1):
            if not linea.strip():
                lineas_vacias += 1
                continue
            codigo, separador, texto = linea.partition(":")
            if not separador or not codigo.strip():
                raise ValueError(f"Formato incorrecto en {archivo}:{numero}")
            registros.append(
                {"id": f"{archivo}:{numero}", "archivo": archivo,
                 "codigo": codigo.strip(), "requisito": texto.strip()}
            )
datos = pd.DataFrame(registros)
print(f"{len(datos)} registros. Líneas vacías: {lineas_vacias}.")
print(pd.crosstab(datos["codigo"], datos["archivo"], margins=True).to_string())

# %% [markdown]
# ## 2. Limpieza y muestra
#
# Se descartan textos vacíos. Para detectar duplicados se comparan los tokens del texto en
# minúsculas después de normalizar Unicode. Si un mismo texto tiene etiquetas en conflicto,
# se descarta el grupo completo. Si coincide la etiqueta se conserva la primera fila.
# Se toman 40 documentos al azar por categoría (160 en total, semilla 42). Este balanceo
# define el corpus del estudio antes de partirlo. No se aplica sobremuestreo ni se copian
# ejemplos entre particiones. El texto de cada ejemplo se conserva para vectorizarlo después.
# %% 
def clave_duplicado(texto):
    texto_normalizado = unicodedata.normalize("NFKC", texto).casefold()
    return " ".join(re.findall(r"\b\w+\b", texto_normalizado))


datos["clave"] = datos["requisito"].map(clave_duplicado)
llenos = datos.loc[datos["clave"].ne("")].copy()
variacion = llenos.groupby("clave")["codigo"].nunique()
conflictivas = variacion[variacion.gt(1)].index
sin_conflictos = llenos.loc[~llenos["clave"].isin(conflictivas)]
limpios = sin_conflictos.drop_duplicates(subset="clave").copy()
print(f"Textos vacíos o sin palabras: {len(datos) - len(llenos)}")
print(f"Grupos con etiquetas contradictorias: {len(conflictivas)}")
print(f"Filas descartadas por conflictos: {len(llenos) - len(sin_conflictos)}")
print(f"Filas duplicadas descartadas: {len(sin_conflictos) - len(limpios)}")

objetivo = limpios.loc[limpios["codigo"].isin(ETIQUETAS)].copy()
objetivo["clase"] = objetivo["codigo"].map(ETIQUETAS)
muestra = (
    objetivo.groupby("clase", sort=True).sample(n=POR_CLASE, random_state=SEMILLA)
    .sort_index().copy()
)
resumen = pd.DataFrame({
    "corpus bruto": datos["codigo"].map(ETIQUETAS).value_counts(),
    "después de limpiar": objetivo["clase"].value_counts(),
    "muestra": muestra["clase"].value_counts(),
}).reindex(CLASES)
print(resumen.to_string())
longitudes = muestra["clave"].str.split().str.len()
print(f"Muestra: {len(muestra)} textos, mediana {longitudes.median():g} tokens, "
      f"mínimo {longitudes.min()}, máximo {longitudes.max()}.")

# %% [markdown]
# ## 3. Partición y configuraciones
#
# Reservamos 32 requisitos (20 %, ocho por categoría) para la prueba final. Las seis
# configuraciones se comparan mediante cinco particiones estratificadas de los otros 128.
# Cada Pipeline aprende el vocabulario con la parte de entrenamiento de su partición. Usamos
# unigramas, minúsculas y normalización de acentos. Conservamos las palabras frecuentes
# porque algunas, como las negaciones, pueden cambiar el significado del requisito.
# %% 
entrenamiento, prueba = train_test_split(
    muestra, test_size=0.20, stratify=muestra["clase"], random_state=SEMILLA,
)
assert set(entrenamiento["clave"]).isdisjoint(prueba["clave"])
assert len(entrenamiento) == 128 and len(prueba) == 32

particiones_cv = list(
    StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA).split(
        entrenamiento["requisito"], entrenamiento["clase"]
    )
)
configuraciones = {
    "NB-1": ("Naive Bayes", "α = 0.1", MultinomialNB(alpha=0.1)),
    "NB-2": ("Naive Bayes", "α = 0.5", MultinomialNB(alpha=0.5)),
    "NB-3": ("Naive Bayes", "α = 1.0", MultinomialNB(alpha=1.0)),
    "RF-1": ("Random Forest", "100 árboles, profundidad 5",
             RandomForestClassifier(n_estimators=100, max_depth=5, random_state=SEMILLA)),
    "RF-2": ("Random Forest", "100 árboles, profundidad 15",
             RandomForestClassifier(n_estimators=100, max_depth=15, random_state=SEMILLA)),
    "RF-3": ("Random Forest", "100 árboles, profundidad sin límite",
             RandomForestClassifier(n_estimators=100, random_state=SEMILLA)),
}


def crear_pipeline(clasificador):
    return Pipeline([
        ("bag_of_words", CountVectorizer(lowercase=True, strip_accents="unicode")),
        ("clasificador", clasificador),
    ])


print(f"Entrenamiento y validación: {len(entrenamiento)}. Prueba final: {len(prueba)}.")
print(pd.crosstab(prueba["clase"], columns="Prueba").reindex(CLASES).to_string())

# %% [markdown]
# ## 4. Comparación con validación cruzada
#
# El criterio de selección es el mayor F1 macro medio. Si hay empate exacto se prefiere
# menor desviación entre particiones y, si persiste, el identificador alfabético.
# El accuracy sirve como métrica complementaria. Guardamos los valores de las cinco particiones.
# %% 
comparacion = []
for nombre, (tecnica, parametros, clasificador) in configuraciones.items():
    validacion = cross_validate(
        crear_pipeline(clasificador), entrenamiento["requisito"], entrenamiento["clase"],
        cv=particiones_cv, scoring={"f1_macro": "f1_macro", "accuracy": "accuracy"},
        return_train_score=True, error_score="raise",
    )
    f1_validacion = validacion["test_f1_macro"]
    comparacion.append({
        "configuracion": nombre,
        "clasificador": tecnica,
        "parametros": parametros,
        "f1_macro_cv": np.mean(f1_validacion),
        "desviacion_f1_cv": np.std(f1_validacion),
        "accuracy_cv": np.mean(validacion["test_accuracy"]),
        "f1_macro_entrenamiento_cv": np.mean(validacion["train_f1_macro"]),
        **{f"f1_particion_{i}": valor for i, valor in enumerate(f1_validacion, start=1)},
    })

resultados_cv = pd.DataFrame(comparacion).sort_values(
    ["f1_macro_cv", "desviacion_f1_cv", "configuracion"], ascending=[False, True, True]
)
resultados_cv.to_csv(SALIDA / "validacion.csv", index=False)
seleccion = resultados_cv.iloc[0]["configuracion"]
print(resultados_cv.iloc[:, :7].round(4).to_string(index=False))
print(f"Configuración seleccionada: {seleccion}.")

plt.style.use("seaborn-v0_8-whitegrid")
fig, ax = plt.subplots(figsize=(7, 3.45), layout="constrained")
resultados_orden = resultados_cv.sort_values("configuracion")
ax.bar(resultados_orden["configuracion"], resultados_orden["f1_macro_cv"],
       yerr=resultados_orden["desviacion_f1_cv"], capsize=4,
       color=["#226879"] * 3 + ["#9A5A37"] * 3)
ax.set(ylim=(0, 1), xlabel="Configuración", ylabel="F1 macro medio")
fig.savefig(SALIDA / "comparacion.png", dpi=200, bbox_inches="tight")
plt.show()
plt.close(fig)

# %% [markdown]
# ## 5. Prueba final y modelo para el prototipo
#
# La configuración elegida se ajusta con los 128 requisitos de desarrollo y se evalúa una
# sola vez en los 32 apartados. En la matriz, las filas son las clases reales y las columnas
# son las predichas. La precisión mide aciertos entre las predicciones de una clase y la
# exhaustividad (recall) mide cuántos de sus casos reales se detectaron. F1 combina ambas.
# %% 
modelo = crear_pipeline(configuraciones[seleccion][2])
modelo.fit(entrenamiento["requisito"], entrenamiento["clase"])
predicciones = modelo.predict(prueba["requisito"])
accuracy = accuracy_score(prueba["clase"], predicciones)
f1_macro = f1_score(prueba["clase"], predicciones, average="macro")
print(f"Accuracy: {accuracy:.4f} | F1 macro: {f1_macro:.4f}")
reporte = pd.DataFrame(classification_report(
    prueba["clase"], predicciones, labels=CLASES, zero_division=0, output_dict=True
)).T
reporte.drop(index="accuracy", errors="ignore").to_csv(SALIDA / "metricas_prueba.csv")
print(reporte.drop(index="accuracy", errors="ignore").round(4).to_string())

detalle = prueba[["id", "clase"]].assign(prediccion=predicciones)
detalle["acierto"] = detalle["clase"] == detalle["prediccion"]
detalle.to_csv(SALIDA / "predicciones_prueba.csv", index=False)
print("Ejemplos rastreables en el archivo original:")
print(pd.concat([detalle.loc[detalle["acierto"]].head(3),
                 detalle.loc[~detalle["acierto"]].head(5)]).to_string(index=False))

fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
matriz = ConfusionMatrixDisplay.from_predictions(
    prueba["clase"], predicciones, labels=CLASES, cmap="Blues", colorbar=False, ax=ax
)
ax.set(xlabel="Clase predicha", ylabel="Clase real")
fig.savefig(SALIDA / "matriz_confusion.png", dpi=200, bbox_inches="tight")
plt.show()
plt.close(fig)
print(matriz.confusion_matrix)
joblib.dump(modelo, SALIDA / "modelo.joblib")
print("Modelo y archivos de evaluación guardados en resultados/.")

# %% [markdown]
# ## 6. Ejemplo de inferencia
#
# El mismo Pipeline transforma el texto nuevo con el vocabulario aprendido y luego
# predice la clase. Las puntuaciones de predict_proba son estimaciones del modelo y
# no se han calibrado externamente.
# %%
ejemplo = "The system shall require users to enter a password and an authentication code."
prediccion = modelo.predict([ejemplo])[0]
probabilidades = modelo.predict_proba([ejemplo])[0]
print(ejemplo)
print(f"Predicción: {prediccion}")
print(pd.Series(probabilidades, index=modelo.classes_).sort_values(ascending=False).round(4))
