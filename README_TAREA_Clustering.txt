

#**GRUPO CLUSTERING**

---
##**INTEGRANTES**
###- ALCON ELIZABETH
###- ALCON LUCY
###- CRUZ DENNYS


# Predicción de Precios de Bienes Raices en Australia - Regresión Avanzada

## Índice:

- [Índice](#índice)
- [Introducción](#introducción)
  - [Métodos Utilizados](#métodos-utilizados)
  - [Tecnologías](#tecnologías)
- [Descarga y Configuración](#descarga-y-configuración)
  - [Requisitos Previos](#requisitos-previos)
  - [Cómo Ejecutar](#cómo-ejecutar)

- [Declaración del Problema](#declaración-del-problema)
  - [Objetivo Comercial](#objetivo-comercial)
  - [Preparación de Datos:](#preparación-de-datos)
  - [Construcción y Evaluación del Modelo](#construcción-y-evaluación-del-modelo)

  - [Conclusiones](#conclusiones)
    - [Regresión Ridge](#regresión-ridge)
    - [Regresión Lasso](#regresión-lasso)
    - [Regresión ElasticNet](#regresión-lasso)
    - [Las Variables Más Significativas Son:](#las-variables-más-significativas-son)

## Introducción

Una empresa de vivienda con sede en EE. UU. llamada Surprise Housing ha decidido ingresar al mercado australiano. La empresa utiliza el análisis de datos para comprar casas a un precio inferior a sus valores reales y venderlas a un precio más alto. Con el mismo propósito, la empresa ha recopilado un conjunto de datos de la venta de casas en Australia. Los datos se proporcionan en el archivo CSV a continuación.
La compañía está buscando posibles propiedades para comprar e ingresar al mercado. Debe construir un modelo de regresión utilizando la regularización para predecir el valor real de las posibles propiedades y decidir si invertir en ellas o no.
La empresa quiere saber:
Qué variables son significativas para predecir el precio de una casa, y
Qué tan bien esas variables describen el precio de una casa.
Además, determine el valor óptimo de lambda para la regresión de Ridge y Lasso.

### Métodos Utilizados

En nuestro código primero dividimos los datos en conjuntos de entrenamiento y prueba para evitar sesgos; después los escalé con StandardScaler para que todas las variables tuvieran la misma escala. Apliqué RFE para seleccionar las variables más relevantes y luego calculé el VIF para eliminar las que tenían multicolinealidad alta. Con los datos depurados ajusté un modelo OLS para analizar la relación entre las variables y el precio de venta, y evalué su desempeño con R² y RMSE. Finalmente, entrené modelos regularizados (Ridge, Lasso y ElasticNet) usando GridSearchCV para encontrar los mejores hiperparámetros, comparé sus métricas y elegí el que obtuvo mejor resultado en el conjunto de prueba.

### Tecnologías

* NumPy → para cálculos numéricos y manejo de arreglos.
* Pandas → para manipular y analizar datos en estructuras tipo DataFrame.
* Matplotlib y Seaborn → para generar gráficos y visualizar relaciones entre variables.
* Scikit-learn (sklearn) → núcleo del modelado: selección de variables (RFE), regresiones (LinearRegression, Ridge, Lasso, ElasticNet), escalado, imputación, partición de datos, validación cruzada y métricas.
* Statsmodels → para estimar el modelo OLS, calcular el VIF y realizar diagnósticos estadísticos (como Durbin-Watson).
* Warnings → para suprimir mensajes de advertencia.
* Sys y Pylab → para configuraciones auxiliares del entorno (aunque pylab no se usa directamente).

## Descarga y Configuración
     
Utilizamos Google Colab para este trabajo porque permite ejecutar código en la nube sin necesidad de instalar nada en la computadora, ofrece acceso gratuito a recursos potentes como GPU y CPU, y facilita trabajar con grandes conjuntos de datos. Además, guarda automáticamente el progreso, permite compartir el notebook con otras personas como si fuera un documento de Google Drive y tiene integración directa con librerías de Python, lo que hace más rápido y práctico todo el proceso de análisis y modelado.

## Declaración del Problema

El código se hizo para predecir el precio de venta de las viviendas a partir de múltiples características, es decir, construir un modelo que estime SalePrice con buen desempeño fuera de muestra; para ello define y = data['SalePrice'], separa variables explicativas, divide en entrenamiento y prueba, y estandariza antes de seleccionar y depurar atributos con RFE y VIF, para luego ajustar OLS y modelos regularizados como Ridge, Lasso y ElasticNet mediante GridSearchCV y evaluar con R2, RMSE y MAE; además, agrega ingeniería de variables relevantes como TotalBathrooms y TotalPorchSF y codificación one-hot para categorías. Resumiendo: pronosticar precios y, de paso, identificar factores que más pesan en la valoración. Nota crítica: el título alude a mercado australiano pero el flujo y las variables se corresponden con Ames, conviene unificar narrativa y datos.

### Objetivo Comercial

Debe modelar el precio de las casas con las variables independientes disponibles. Luego, la gerencia utilizará este modelo para comprender cómo varían exactamente los precios con las variables. En consecuencia, pueden manipular la estrategia de la empresa y concentrarse en áreas que generarán altos rendimientos. Además, el modelo será una buena manera para que la gerencia entienda la dinámica de precios de un nuevo mercado.
---

### Preparación de Datos:

1. Limpieza de Datos y Análisis de Datos Faltantes.

En este punto se revisó la calidad del conjunto de datos, se empezó identificando valores nulos, inconsistencias y posibles duplicados en la base de datos. 
Para tratarlos, se aplicaron imputaciones: las variables numéricas se completaron con la mediana, una estrategia robusta frente a valores extremos; mientras que las variables categóricas se rellenaron con la etiqueta “Missing” para mantener la información sobre los registros incompletos. Además, se crearon variables adicionales que indicaban si un dato había sido imputado (Como numero de baños), lo que es bastante útil para el modelo al reconocer patrones asociados a los datos faltantes. Esta limpieza garantiza que el modelo no se vea afectado por vacíos de información ni por distorsiones estadísticas.

2. Análisis y Tratamiento de Valores Atípicos.

Para evitar que los valores extremos distorsionen los resultados del modelo, se aplicó un tratamiento basado en el rango intercuartílico (IQR) mediante una técnica de winsorización. Con la función winsorize_iqr, los valores por debajo del percentil 1% y por encima del 99% se reemplazaron por los límites de esos percentiles. Este procedimiento se aplicó a variables numéricas altamente sesgadas, como el tamaño del lote o el área habitable. La finalidad fue suavizar el efecto de los outliers sin eliminar observaciones, logrando una distribución más equilibrada y estable para los modelos de regresión posteriores

3. Derivación de Columnas Categóricas.

En este punto se crearon nuevas variables derivadas, que nos parecieron que representan mejor las características de las viviendas. Por ejemplo, HouseAge (antiguedad de la casa) que se obtuvo restando el año de construcción del año de venta, y SinceRemod = esta variable midió el tiempo desde la última remodelación. Asimismo, se calculó el número total de baños (TotalBathrooms) considerando baños completos y medios, y el área total de porches (TotalPorchSF) como la suma de todos los espacios de porche. También se transformó la columna MSSubClass en texto para que sea tratada como una categoría y no como número. Este proceso de ingeniería de variables enriquece la información disponible y ayuda al modelo a captar relaciones más relevantes entre las características y el precio de venta.

4. Análisis Univariable.

Se realizó un análisis exploratorio de las variables, especialmente de la variable objetivo SalePrice, visualizando su distribución mediante histogramas. El gráfico mostró una clara asimetría hacia la derecha, indicando que la mayoría de las casas tienen precios entre 100.000 y 200.000 dólares, mientras que unas pocas alcanzan valores mucho mayores. Este hallazgo es importante porque sugiere que una transformación logarítmica del precio podría mejorar la linealidad y la normalidad de los residuos en los modelos posteriores. Este análisis ayudó a comprender la naturaleza de los datos antes de aplicar modelos estadísticos.

5. Análisis Bivariable.

Posteriormente se exploraron las relaciones entre SalePrice nuestra variable objeto y las demás variables mediante gráficos de dispersión y el cálculo de correlaciones. Se observaron correlaciones altas con variables como OverallQual (calidad general), GrLivArea (área habitable sobre el suelo) y GarageArea. También se evaluaron patrones categóricos, por ejemplo, cómo varía el precio promedio según la calidad del material o el tipo de vecindario. Este análisis permitió identificar los predictores con mayor poder explicativo del precio de las viviendas y proporcionó una base sólida para la selección posterior de variables.

6. Análisis Multivariable.

En el análisis multivariable se consideraron las relaciones conjuntas entre múltiples predictores y la variable objetivo. Primero se codificaron las variables categóricas mediante One-Hot Encoding, transformándolas en variables binarias para que pudieran ser interpretadas por el modelo lineal. Se aplicó un control para no generar un número excesivo de columnas, agrupando categorías poco frecuentes en “Other”. Luego se analizaron las correlaciones y el Factor de Inflación de Varianza (VIF) para detectar y reducir la multicolinealidad entre predictores. 

### Construcción y Evaluación del Modelo

1. División de datos de entrenamiento y prueba.

Para el entrenamiento de datos el conjunto de datos se dividió en dos partes: un 80% para entrenamiento y un 20% para prueba. La variable dependiente SalePrice se separó del resto de las características, y se eliminó el identificador Id para evitar sesgos. Este procedimiento asegura que el modelo se entrene con una muestra representativa y que su rendimiento se evalúe sobre datos nunca vistos, lo que permite medir su capacidad de generalización. El resultado de esta división fue un conjunto de entrenamiento de 1.168 registros y un conjunto de prueba de 292 registros, ambos con 276 características.

2. Escalado de Características - StandardScaler.

Dado que las variables del dataset se encontraban en distintas escalas (metros, años, dólares, etc.), se aplicó un StandardScaler para estandarizar los datos. Este método ajusta las características para que todas tengan media 0 y desviación estándar 1. 
Por lo tanto, se ajustó el escalador únicamente con los datos de entrenamiento para evitar fugas de información y luego se aplicó al conjunto de prueba. Esta normalización mejora el rendimiento y la estabilidad de modelos sensibles a la escala de las variables, como la regresión lineal y los modelos regularizados.

3. Ingeniería y Selección de Características usando RFE y el Factor de Inflación de Varianza.

En esta fase se implementaron dos métodos complementarios de selección de variables. Primero, el RFE (Recursive Feature Elimination) este metodo, seleccionó las 40 variables más predictivas usando un modelo de regresión lineal como base. Posterior a ello, se aplicó el VIF (Variance Inflation Factor) para eliminar aquellas variables con alta multicolinealidad (VIF > 10), lo que puede distorsionar las estimaciones de los coeficientes. El proceso eliminó gradualmente variables redundantes como PoolArea, GarageQual_TA y RoofMatl_CompShg, reduciendo el conjunto final a 37 variables. Este proceso refinó el modelo, dejándolo más interpretable y eficiente.

4. Preparación del modelo usando OLS & Regresión Lineal.

Para la preparacion del modelo se utilizó el método OLS (Ordinary Least Squares) de statsmodels para ajustar un modelo de regresión lineal múltiple con las variables seleccionadas. Este modelo permitió evaluar la relación entre las características y el precio de venta mediante coeficientes y p-valores. Los resultados del OLS ofrecieron una visión estadística completa: se pudo identificar qué variables tienen efectos significativos y en qué medida influyen en el precio. Además, se calculó el rendimiento del modelo en los datos de prueba a través de métricas como el R² y el RMSE, que miden la calidad del ajuste y el error medio cuadrático, respectivamente.

5. Modelos de Regularización Ridge, Lasso y ElasticNet.

Para mejorar la estabilidad del modelo y evitar sobreajuste, se aplicaron tres técnicas de regularización: Ridge, Lasso y ElasticNet. Cada una penaliza los coeficientes del modelo de manera diferente para reducir complejidad. Se usó GridSearchCV para encontrar los valores óptimos de los hiperparámetros (especialmente el parámetro α). Ridge controla el tamaño de los coeficientes, Lasso además realiza selección automática de variables, y ElasticNet combina ambas ventajas. Este proceso permitió comparar la capacidad predictiva y la generalización de cada técnica, eligiendo el modelo con el mejor equilibrio entre precisión y simplicidad.

6. Análisis de Residuos.

Una vez ajustado el mejor modelo, se analizaron los residuos (diferencias entre valores reales y predichos). Se graficaron los residuos frente a los valores predichos para comprobar que no existiera un patrón sistemático, y se examinó su distribución mediante histogramas y un QQ-plot para verificar la normalidad. Este análisis confirmó si las suposiciones del modelo lineal (linealidad, homocedasticidad y normalidad) se cumplían. Un comportamiento aleatorio y una distribución aproximadamente normal de los residuos indican un modelo bien ajustado.

7. Evaluación y Valoración del Modelo.

El rendimiento de los modelos se evaluó usando métricas cuantitativas: R², RMSE y MAE, tanto en entrenamiento como en prueba. El R² mide la proporción de varianza explicada, mientras que el RMSE y MAE reflejan el error promedio en unidades monetarias (dólares). Estas métricas permitieron comparar los modelos OLS, Ridge, Lasso y ElasticNet para determinar cuál ofrecía la mejor combinación de precisión y generalización. Además, se identificaron los hiperparámetros óptimos y las variables más influyentes según los coeficientes del modelo ganador.

8. Predicción.

El modelo seleccionado se utilizó para realizar predicciones del precio de venta sobre los datos de prueba. Se generó un conjunto con las columnas “actual”, “predicted” y “residual” para comparar el valor real con el estimado. Este resultado permitió identificar qué propiedades fueron subvaloradas o sobrevaloradas por el modelo, además de evaluar su utilidad práctica en escenarios reales. Si se hubiera aplicado una transformación logarítmica a SalePrice, los resultados podrían revertirse con np.expm1() para obtener valores en dólares reales.

### Conclusiones

El proceso de modelado implementado permitió construir, depurar y evaluar distintos modelos predictivos para estimar el precio de venta de viviendas (SalePrice) a partir de un conjunto amplio de variables estructurales, de calidad y de ubicación. Se aplicaron etapas secuenciales de preprocesamiento, selección de características mediante RFE (Recursive Feature Elimination) y eliminación de multicolinealidad con el criterio de VIF (Variance Inflation Factor), lo cual garantizó la estabilidad y consistencia del modelo final.Los modelos regularizados de Ridge, Lasso y ElasticNet fueron calibrados con validación cruzada. Los mejores hiperparámetros obtenidos fueron: Ridge: α = 316.23,Lasso: α = 100.00, ElasticNet: α = 2.64, l1_ratio = 0.9.En la evaluación sobre el conjunto de prueba, el modelo Lasso obtuvo el mayor poder explicativo (R² = 0.8488) y el menor error cuadrático medio (RMSE = 34,056.26), superando ligeramente a Ridge (R² = 0.8342, RMSE = 35,659.65) y ElasticNet (R² = 0.8348, RMSE = 35,596.84). Esto demuestra que la penalización L1 del Lasso favoreció un equilibrio entre ajuste y simplicidad, reduciendo el sobreajuste y seleccionando solo las variables más relevantes. Estas características explican gran parte de la variación de precios, mientras que otras variables, como KitchenAbvGr o PoolQC_Fa, muestran efectos negativos, indicando que más cocinas o piscinas de baja calidad tienden a reducir el valor final del inmueble.

### Conclusions

R2_Score for Ridge regresion... 0.8342
R2_Score for Lasso regresion.... 0.8488
R2_Score for ElasticNet regresion.... 0.8348

#### Ridge Regression
* **Optimal Lambda Value:** 316.23
* **R2 Score Train:** 0.8489
* **R2 Test Score:**  0.8342
* **RMSE Test:**     35659.65

#### Lasso Regression
* **Optimal Lambda Value:** 100.0
* **R2 Score Train:**  0.8715
* **R2 Test Score:**   0.8488
* **RMSE Test:**       34056.26

#### ElasticNet Regression
* **Optimal Lambda Value:** 2.64 'l1_ratio': 0.9
* **R2 Score Train:**  0.8496
* **R2 Test Score:**   0.8348
* **RMSE Test:**      35596.84

#### Las Variables Más Significativas Son:
* Superficie habitable
* Calidad general de la vivienda
* Área total del sótano
* Año de construcción

