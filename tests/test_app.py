import io
import os
from pathlib import Path

import pytest
from PIL import Image

# app.py carga el modelo con una ruta relativa a la raíz del proyecto
os.chdir(Path(__file__).resolve().parent.parent)
import app as analizador  # noqa: E402


@pytest.fixture
def cliente():
    analizador.app.config["TESTING"] = True
    return analizador.app.test_client()


def imagen_png():
    buf = io.BytesIO()
    Image.new("RGB", (60, 40), "red").save(buf, format="PNG")
    buf.seek(0)
    return buf


def test_el_modelo_carga_con_las_formas_esperadas():
    assert analizador.model is not None
    assert analizador.model.input_shape == (None, 128, 128, 3)
    assert analizador.model.output_shape == (None, len(analizador.CLASS_NAMES))


@pytest.mark.parametrize("nombre, valido", [("a.png", True), ("a.JPG", True), ("a.txt", False), ("sin_extension", False)])
def test_extensiones_permitidas(nombre, valido):
    assert analizador.allowed_file(nombre) is valido


def test_preprocesado_normaliza_y_redimensiona(tmp_path):
    ruta = tmp_path / "a.png"
    ruta.write_bytes(imagen_png().read())
    lote = analizador.preprocess_image_debug(str(ruta))
    assert lote.shape == (1, 128, 128, 3)
    assert 0 <= lote.min() and lote.max() <= 1


def test_prediccion_devuelve_una_clase_valida(tmp_path):
    ruta = tmp_path / "a.png"
    ruta.write_bytes(imagen_png().read())
    clase, confianza, error = analizador.predict_traffic_sign_debug(str(ruta))
    assert error is None
    assert clase in analizador.CLASS_NAMES and 0 <= confianza <= 1


def test_subir_imagen_muestra_resultado(cliente):
    respuesta = cliente.post("/predict", data={"file": (imagen_png(), "a.png")})
    assert respuesta.status_code == 200


def test_subir_archivo_no_permitido_redirige(cliente):
    respuesta = cliente.post("/predict", data={"file": (io.BytesIO(b"x"), "a.txt")})
    assert respuesta.status_code == 302
