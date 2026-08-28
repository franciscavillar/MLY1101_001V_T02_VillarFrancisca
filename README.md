# MLY1101_001V_T02_VillarFrancisca

Taller 2 — Matrices, Tensores y Clasificación con MNIST

Descripción

Este proyecto corresponde al Taller 2 de la asignatura Machine Learning.
El objetivo es aplicar conceptos de matrices y tensores utilizando el dataset MNIST, comparar estrategias de clasificación multiclase One-vs-One (OvO) y One-vs-Rest (OvR), y utilizar KNN multisalida para reconstruir imágenes con ruido.

El trabajo fue desarrollado en un notebook de Google Colab utilizando mnist_784 mediante fetch_openml.

Contenidos desarrollados

1. Matrices y tensores

Carga del dataset MNIST con 70.000 imágenes.

Representación de imágenes como vectores de 784 elementos.

Conversión de vectores a matrices de 28×28.

Construcción de un tensor con forma (70000, 28, 28).

Visualización de ejemplos de los dígitos del 0 al 9.

Separación de los datos en:

60.000 imágenes de entrenamiento.

10.000 imágenes de prueba.

2. Clasificación multiclase: OvO vs OvR

Se utilizó SGDClassifier como clasificador base para ambas estrategias, usando 10.000 observaciones de entrenamiento.

Resultados obtenidos:

Estrategia

Accuracy

Tiempo entrenamiento

Tiempo predicción

OvO

90,89%

3,90 s

3,41 s

OvR

85,46%

14,81 s

0,28 s

En los resultados obtenidos, OvO alcanzó mayor accuracy y menor tiempo de entrenamiento, mientras que OvR realizó las predicciones más rápido.

También se analizaron matrices de confusión para identificar errores frecuentes entre dígitos.

3. Eliminación de ruido con KNN

Se generaron versiones con ruido de las imágenes originales y se entrenó un modelo KNeighborsClassifier utilizando:

Entrada: imágenes con ruido.

Salida: imágenes limpias.

Cantidad máxima de entrenamiento: 5.000 imágenes.

El modelo permitió reconstruir imágenes de prueba reduciendo gran parte del ruido y manteniendo la forma principal de los dígitos.

4. Prueba con una imagen externa

Se utilizó una imagen propia de un número escrito a mano.

El procesamiento realizado fue:

Carga de la imagen.

Conversión a escala de grises.

Redimensionamiento a 28×28.

Conversión a vector de 784 elementos.

Inversión de intensidades para aproximarla al formato MNIST.

Adición de ruido.

Reconstrucción mediante KNN.

La reconstrucción de la imagen externa presentó mayores dificultades, debido a que sus características no coinciden completamente con las imágenes utilizadas durante el entrenamiento en MNIST.

Tecnologías utilizadas

Python

NumPy

Pandas

Matplotlib

Pillow

Scikit-learn

Google Colab

Librerías principales

import time
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.datasets import fetch_openml
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.neighbors import KNeighborsClassifier
from PIL import Image

Archivo principal

MLY1101_001V_T02_VillarFrancisca.ipynb

Ejecución

Para ejecutar el proyecto:

Abrir el notebook en Google Colab.

Verificar que la imagen externa utilizada en la Parte 4 esté disponible en la ruta indicada.

Ejecutar todas las celdas en orden.

Revisar los resultados, matrices de confusión y reconstrucciones generadas.

Conclusión

El taller permitió trabajar con distintas representaciones de imágenes, desde vectores hasta tensores, y comparar dos estrategias de clasificación multiclase. En los resultados obtenidos, OvO presentó mejor precisión que OvR, aunque OvR fue más rápido al predecir. Además, KNN demostró ser capaz de reducir ruido en imágenes similares a las utilizadas durante su entrenamiento, mientras que la reconstrucción de una imagen externa resultó más difícil por sus diferencias respecto al formato y distribución de MNIST.
