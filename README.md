# Clasificador de Neumonía con Vision Transformer (ViT) y XAI
### Proyecto para la candidatura de Junior AI Engineer en Higia Health Solutions

Este repositorio documenta un proyecto de Deep Learning para clasificar radiografías de tórax como "Normal" o "Neumonía". El objetivo principal no era solo alcanzar una alta precisión, sino demostrar un ciclo de MLOps completo, con un foco especial en la **robustez del modelo** (diagnóstico de *overfitting*) y la **explicabilidad (XAI)**, alineándose con los requisitos de la oferta de trabajo.

El proyecto utiliza un modelo **Vision Transformer (ViT)** pre-entrenado y lo afina (*fine-tuning*) en el [dataset de Rayos X de Pecho de Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia).

---

## 🚀 Resultados del Modelo "Campeón"

Tras un ciclo de experimentación, el modelo "campeón" (ViT-Base afinado durante 3 épocas con aumentación y regularización) alcanzó las siguientes métricas en el set de **test** (datos nunca vistos):

* **Test AUC:** **97.7%**
* **Test F1-Score:** **94.4%**

## 📊 Evaluación de Resultados

Las métricas finales demuestran un modelo con una alta capacidad de discriminación (AUC) y un excelente equilibrio entre Precisión y Recall (F1-Score).

* **Matriz de Confusión (Izquierda):** Muestra un número muy bajo de **Falsos Negativos (3)**, que es la métrica de seguridad más crítica en un diagnóstico médico (evitar enviar pacientes enfermos a casa).
* **Curva ROC-AUC (Derecha):** Confirma la alta capacidad de discriminación del modelo, muy por encima de la línea de azar.

![Matriz de Confusión y Curva ROC-AUC](./assets/resultados_evaluacion.png)

## 🧠 Explicabilidad (XAI) - Validación del Modelo

Una puntuación alta no es suficiente. Para asegurar que el modelo no era una "caja negra" que acertaba por razones incorrectas (un "Clever Hans"), se implementó XAI.

Extrayendo los **mapas de atención** del Vision Transformer, pudimos validar que el modelo toma sus decisiones basándose en características clínicamente relevantes (infiltrados en el tejido pulmonar) y no en artefactos (como los huesos de las costillas).

![Heatmap XAI](./assets/xai_heatmap.png)

*(El mapa de calor rojo/naranja muestra las áreas en las que el modelo se "fijó" para decidir "PNEUMONIA". El foco está correctamente en el tejido pulmonar, validando que el modelo ha aprendido patrones relevantes.)*

---

## 🔬 Metodología y Experimentación

El proyecto siguió un proceso iterativo de MLOps para diagnosticar y solucionar problemas.

### 1. Análisis de Datos
El primer paso reveló dos problemas críticos en el dataset:
1.  **Set de Validación Débil:** El split de validación original era demasiado pequeño (32 imágenes), dando métricas falsas de `F1=1.0`.
    * **Solución:** Se creó un nuevo split de validación robusto (10% del set de `train`).
2.  **Desequilibrio y Desajuste de Clases:**
    * El set de `train` estaba muy desequilibrado (**75% Neumonía / 25% Normal**).
    * El set de `test` tenía una proporción diferente (**62.5% / 37.5%**).
    * Este **desajuste de distribución** fue la causa raíz de la caída inicial del F1-Score entre la validación y el test.

### 2. Diagnóstico de Overfitting
El modelo inicial se sobreajustaba (*overfitting*) rápidamente. El `Training Loss` se desplomaba mientras el `Validation Loss` se estancaba.

### 3. Solución (Modelo Campeón)
Para curar el sobreajuste y el sesgo, se implementaron dos técnicas:
* **Data Augmentation (Online):** Transformaciones aleatorias (rotación, zoom, volteo) aplicadas "al vuelo" en un `CustomDataCollator`. Esto fuerza al modelo a generalizar.
* **Regularización L2 (Weight Decay):** Se añadió un `weight_decay=0.01` al optimizador para penalizar la memorización y reducir el *overfitting*.

Este modelo (97.7% AUC, 94.4% F1) fue el que proporcionó el mejor equilibrio.

### 4. Experimentos Adicionales (Descartados)
Se probaron otras técnicas para intentar cerrar la brecha de F1, pero fueron descartadas tras la experimentación:
* **Pesos de Clase (Class Weights):** Aunque equilibró los Falsos Positivos, aumentó peligrosamente los Falsos Negativos (de 3 a 5), lo cual es inaceptable médicamente.
* **Pre-procesamiento de Contraste (CLAHE, LogTransform):** Ambas técnicas empeoraron las métricas finales. El modelo funcionaba mejor aprendiendo de las imágenes originales.

---

## 🛠️ Cómo Ejecutar este Proyecto

1.  **Clonar el repositorio:**
    ```bash
    git clone [https://github.com/](https://github.com/)[TuUsuario]/[TuRepositorio].git
    cd [TuRepositorio]
    ```

2.  **(Opcional) Crear un entorno virtual:**
    ```bash
    python3 -m venv rayos_x_venv
    source rayos_x_venv/bin/activate
    ```

3.  **Instalar las dependencias:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Configurar Kaggle (para el dataset):**
    Este proyecto descarga el dataset usando `kagglehub`. Necesitarás tener tu archivo `kaggle.json` (token de API) en `~/.kaggle/kaggle.json`.

5.  **Ejecutar el Notebook:**
    ```bash
    jupyter notebook Pneumonia_ViT_Proyecto.ipynb
    ```