# 🚦 Analizador de objetos de tránsito con IA

Aplicación web que clasifica imágenes de objetos de tránsito con una **red neuronal convolucional** entrenada con TensorFlow/Keras.

![Resultado de la clasificación de una señal STOP](docs/screenshot.png)

## Clases que reconoce

Bicicleta · Carro · Límite de velocidad · Persona · STOP · Semáforo · Camión

Si la confianza es baja, la app avisa que no pudo reconocer el objeto.

## Tecnologías

Python · TensorFlow/Keras · Flask · Pillow · NumPy · HTML

## Cómo ejecutarlo

```bash
git clone https://github.com/tiagoshan/Analizador-de-objetos-de-transito-con-IA.git
cd Analizador-de-objetos-de-transito-con-IA
pip install -r requirements.txt
python app.py
```

Abre `http://localhost:8000`, sube una imagen y recibe la clase predicha con su nivel de confianza.

## Detalles técnicos

- Modelo: `my_traffic_object_model.h5`
- Entrada: imágenes RGB redimensionadas a 128×128
- Endpoint de predicción: `POST /predict`

## Pruebas

Comprueban la carga del modelo, el preprocesado y las rutas web. No miden la precisión del modelo.

```bash
pip install -r requirements-dev.txt
pytest
```

GitHub Actions las ejecuta en cada push.

## Licencia

[MIT](LICENSE).
