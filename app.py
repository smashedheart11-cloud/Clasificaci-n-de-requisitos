"""Prototipo local de clasificación. Ejecutar con python app.py."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json

import joblib

RAIZ = Path(__file__).resolve().parent
RUTA_MODELO = RAIZ / "resultados" / "modelo.joblib"
MAX_TEXTO = 2000
HOST = "127.0.0.1"
PUERTO = 8000


class Aplicacion(BaseHTTPRequestHandler):
    def enviar(self, codigo, contenido, tipo):
        self.send_response(codigo)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(contenido)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(contenido)

    def json(self, codigo, datos):
        self.enviar(codigo, json.dumps(datos, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def do_GET(self):
        if self.path != "/":
            self.send_error(404)
            return
        self.enviar(200, (RAIZ / "index.html").read_bytes(), "text/html; charset=utf-8")

    def do_POST(self):
        if self.path != "/clasificar":
            self.send_error(404)
            return
        try:
            longitud = int(self.headers.get("Content-Length", "0"))
            if not 0 < longitud <= 26000:
                raise ValueError
            entrada = json.loads(self.rfile.read(longitud))
            texto = entrada.get("requisito") if isinstance(entrada, dict) else None
            if not isinstance(texto, str) or not texto.strip() or len(texto) > MAX_TEXTO:
                raise ValueError
        except (ValueError, UnicodeError):
            self.json(400, {"error": "Escribe un requisito de entre 1 y 2000 caracteres."})
            return

        modelo = self.server.modelo
        if modelo.named_steps["bag_of_words"].transform([texto]).nnz == 0:
            self.json(422, {"error": "No encontré palabras del vocabulario del modelo. Prueba con un requisito en inglés."})
            return
        etiqueta = modelo.predict([texto])[0]
        probabilidades = modelo.predict_proba([texto])[0]
        self.json(200, {
            "categoria": etiqueta,
            "probabilidades": {clase: float(valor)
                                for clase, valor in zip(modelo.classes_, probabilidades)},
        })


if __name__ == "__main__":
    if not RUTA_MODELO.is_file():
        raise SystemExit("Primero ejecuta python experimentos.py para crear el modelo.")
    with ThreadingHTTPServer((HOST, PUERTO), Aplicacion) as servidor:
        servidor.modelo = joblib.load(RUTA_MODELO)
        print(f"Abre http://{HOST}:{PUERTO}/", flush=True)
        try:
            servidor.serve_forever()
        except KeyboardInterrupt:
            pass
