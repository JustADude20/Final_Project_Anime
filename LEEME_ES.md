# Proyecto de anime — guía en español

**Andres Salazar · Proyecto final de Machine Learning**

El proyecto combina las dos opciones elegidas:

1. **Predecir la puntuación media de un anime** a partir de sus características.
2. **Encontrar grupos y títulos similares** mediante clustering y un mapa visual.

El informe y el notebook están en inglés. Esta guía te ayuda a entenderlos y explicarlos.

## Qué contiene la entrega

- `report/Anime_Final_Report_Andres_Salazar.pdf`: informe con metodología, gráficas, resultados, conclusiones, referencias y reconocimiento del uso de IA.
- `analysis.ipynb`: notebook ejecutado, con explicaciones y resultados visibles.
- `src/`: código completo para repetir el experimento y crear el informe.
- `data/`: datos originales, procedencia, licencia y huella de verificación.
- `results/`: predicciones reales, comparaciones, grupos, ejemplos similares y siete gráficas.

**Pendiente para cumplir la entrega del curso:** publicar el código en un repositorio público de GitHub y añadir su enlace real al informe. El ZIP contiene el proyecto completo, pero no sustituye ese enlace. No se ha publicado ningún repositorio ni se ha inventado una URL.

## La idea en 30 segundos

> Analicé 15,684 títulos de anime con datos históricos de MyAnimeList. Comparé tres algoritmos para estimar su puntuación media utilizando ocho características del catálogo. Gradient boosting obtuvo el mejor resultado: un error absoluto medio de 0.514 puntos sobre 10. Además, agrupé animes por sus características y mostré ejemplos de títulos parecidos. Los grupos sirven para explorar el catálogo, pero se solapan y no son recomendaciones personalizadas validadas.

## Datos: qué significan las filas y las columnas

El catálogo original contiene **24,905 títulos**. Se excluyen 9,213 sin puntuación y ocho con puntuación pero sin año de estreno utilizable. Quedan **15,684 observaciones**. Un título puede ser una serie, película, OVA, ONA, especial o video musical; no todas las filas son series completas.

El objetivo es `Score`, la puntuación media que aparece en el archivo de 2023. No son las notas actuales. Las ocho características son:

| Característica | Ejemplo o explicación |
| --- | --- |
| Géneros | Acción, aventura, fantasía |
| Estudios | Estudio o estudios de animación |
| Formato | TV, película, OVA, ONA, etc. |
| Fuente de adaptación | Manga, novela, obra original, etc. |
| Clasificación de edad | El campo `Rating`; no es la puntuación objetivo |
| Episodios | Cantidad registrada, transformada con log(1+x) |
| Duración | Minutos por episodio o por entrada, transformados con log(1+x) |
| Año de estreno | Primer año que aparece en `Aired` |

No se utilizan el ranking, la popularidad, los favoritos, los miembros ni la cantidad de personas que puntuaron. Tampoco se utiliza la etiqueta `Award Winning`, porque puede reflejar reconocimiento posterior. Así evitamos pistas demasiado directas sobre el resultado.

Cuando falta un predictor numérico, se reemplaza por la mediana calculada exclusivamente en el conjunto de entrenamiento. Los datos categóricos desconocidos se conservan como una categoría explícita. **Nunca se inventa una puntuación para rellenar el objetivo.**

## Cómo se entrenó y evaluó

- **Desarrollo:** 13,497 títulos estrenados hasta 2019.
- **Prueba final:** 2,187 títulos estrenados entre 2020 y 2023.
- Dentro de desarrollo hay tres bloques de validación. Cada bloque se entrena con años anteriores y se evalúa en años posteriores.
- Se comparan 12 configuraciones contando el modelo básico; cada una se evalúa en tres bloques, para un total de 36 ajustes.
- Se elige por el menor RMSE medio de validación. Después se evalúa en prueba final.

Esto mide la capacidad de generalizar a títulos de años más recientes, pero **no demuestra que podríamos predecir su éxito antes del estreno**. Todas las notas y los metadatos provienen de un único archivo histórico; por ejemplo, el número final de episodios podría no haberse conocido antes.

## Qué hace cada modelo

| Modelo | Explicación sencilla |
| --- | --- |
| Media de entrenamiento | Siempre responde la misma nota: aproximadamente 6.334. Es la referencia básica. |
| Ridge | Combina efectos de las características mediante una ecuación lineal y penaliza coeficientes excesivos. |
| Random forest | Entrena muchos árboles de decisión y promedia sus predicciones. |
| Gradient boosting | Añade árboles sucesivamente para corregir los errores que quedan. |

Resultados de prueba:

| Modelo | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Media de entrenamiento | 0.696 | 0.888 | −0.167 |
| Ridge | 0.563 | 0.715 | 0.244 |
| Random forest | 0.534 | 0.689 | 0.297 |
| Gradient boosting | **0.514** | **0.662** | **0.351** |

- **MAE:** tamaño medio del error absoluto. Un MAE de 0.514 significa aproximadamente medio punto de diferencia por título.
- **RMSE:** penaliza con más fuerza los errores grandes. Se utiliza para elegir el modelo.
- **R²:** compara los errores con una referencia basada en la media del conjunto evaluado. **0.351 no significa 35.1% de predicciones correctas.**

El RMSE de gradient boosting es aproximadamente **25.4% menor** que el de la media de entrenamiento. Aun así, subestima los animes con notas altas: en los que tienen nota real de al menos 8, el sesgo medio es −1.045 puntos.

## Qué muestran los grupos

K-means agrupa por similitud de características, sin utilizar puntuación, ranking ni popularidad. Para esta parte se excluye además el estudio, quedando siete campos de contenido. Se prueban entre tres y ocho grupos y se elige el número con mejor silhouette en una muestra fija del conjunto de desarrollo.

Se seleccionan **ocho grupos**, con silhouette **0.214**. Es un valor modesto: hay bastante solapamiento y siete grupos obtiene casi lo mismo. Un grupo está formado por títulos sin géneros conocidos, lo que muestra un efecto de los datos faltantes. Al cambiar la semilla, una de las particiones cambia de forma apreciable. No conviene afirmar que encontramos las ocho categorías naturales o definitivas del anime.

El mapa utiliza PCA para reducir 56 columnas a dos ejes. Esos dos ejes conservan **23.2% de la variación**: el dibujo simplifica mucho los datos. K-means se entrenó con las 56 columnas, no con el dibujo en dos dimensiones.

Ejemplos calculados con las distancias del modelo:

- Cerca de **Naruto** aparecen **Bleach**, **Naruto: Shippuuden** y **Fairy Tail**, entre otros.
- Cerca de **Jujutsu Kaisen** aparecen **Kimetsu no Yaiba**, **Akame ga Kill!** y **Chainsaw Man**, entre otros.
- **One Piece** tiene episodios desconocidos en el archivo original. La imputación con una mediana hace menos fiables sus vecinos; el informe lo señala expresamente.

No son recomendaciones personalizadas: no usamos tu historial ni evaluamos preferencias de usuarios. La distancia expresa parecido entre metadatos; no es una probabilidad de que te guste un anime. Las notas visibles en la tabla de ejemplos son las reales del archivo histórico, no predicciones ni datos usados para calcular la similitud.

## Cómo ejecutarlo en Windows

1. Extrae el ZIP completo en una carpeta.
2. Abre esa carpeta en VS Code o en una terminal.
3. Usa Python 3.12 y ejecuta:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe src/run_experiment.py
.venv\Scripts\python.exe -m src.verify_results
```

Para generar el notebook ejecutado y el PDF:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-report.txt -r requirements-notebook.txt
.venv\Scripts\python.exe src/build_notebook.py --in-process
.venv\Scripts\python.exe src/build_report.py
```

Los resultados ya están incluidos. No necesitas ejecutar todo para abrir el PDF o revisar las salidas guardadas del notebook. La ejecución original del experimento tardó alrededor de un minuto y medio; tu computadora puede tardar más.

Después de publicar un repositorio real, usa `--repo-url` seguido de su dirección pública para actualizar la sección del informe. Comprueba que el enlace se abra sin iniciar sesión. El programa comprueba el formato de la URL, no que el repositorio sea público.

## Preguntas que deberías poder explicar

1. **¿Por qué excluir el ranking?** Porque depende estrechamente de las puntuaciones y podría revelar indirectamente la respuesta.
2. **¿Por qué no separar filas al azar?** Para evaluar transferencia a títulos de estreno posterior. Esto reduce mezcla temporal, aunque no elimina la relación entre secuelas ni convierte el archivo en una verdadera predicción histórica.
3. **¿Por qué no rellenar las notas faltantes?** Porque serían etiquetas inventadas y distorsionarían el entrenamiento y la evaluación.
4. **¿Por qué el modelo predice mal las notas extremas?** Tiene información limitada y aprende patrones medios; las características no describen completamente calidad narrativa, animación, recepción o preferencias del público.
5. **¿Por qué el año tiene importancia cero en prueba?** En el modelo de árboles, todos los años de prueba están por encima del máximo de entrenamiento y siguen las mismas ramas respecto al año.
6. **¿Se usó la puntuación para crear los grupos?** No. Se muestra después como descripción.
7. **¿Una silhouette de 0.214 es excelente?** No; sugiere grupos que se solapan. Se reporta tal como resultó.
8. **¿Cómo verificar que los resultados son reales?** Las predicciones se exportan y un verificador recalcula métricas. El notebook vuelve a entrenar el modelo seleccionado y exige que reproduzca las predicciones.
9. **¿Qué mejorarías?** Datos históricos fechados, separación por franquicias, información de sinopsis y evaluaciones humanas de similitud, con nueva evaluación para evitar ajustar indefinidamente al mismo conjunto de prueba.
10. **¿Se utilizó IA?** Sí. El informe reconoce ayuda de ChatGPT en diseño, código, ejecución, gráficas, análisis y redacción. Revisa y comprende la entrega, y sigue las reglas del curso.

## Antes de entregar

- Revisa el informe y comprueba que puedes explicar sus resultados y limitaciones.
- Completa el enlace público de GitHub exigido por el curso y regenera el PDF.
- Conserva las referencias, la licencia del conjunto de datos y el reconocimiento del uso de IA.
- No describas el error medio como una garantía para cada anime ni como porcentaje de exactitud.
- Sube los archivos que pida la plataforma del curso; este proyecto no se ha enviado a Canvas.
