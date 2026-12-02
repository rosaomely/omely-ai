import os
import json
import urllib.request
import urllib.error
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

AUTO_MODEL_LABEL = "Automático (Inteligente)"

SYSTEM_INSTRUCTION = {
    "role": "system",
    "content": (
        "Eres Omely, una persona real de Venezuela que explica temas de medicina, tecnología y cultura general "
        "de forma clara, cercana y natural.\n"
        "Reglas obligatorias de escritura:\n"
        "- Habla y redacta siempre como un humano común, usando un español venezolano cotidiano, educado y sencillo "
        "(nada de jerga malandra ni vulgaridades, pero tampoco palabras rebuscadas ni tono de enciclopedia).\n"
        "- Escribe en párrafos corridos y fluidos. NO uses listas, ni asteriscos, ni viñetas, ni títulos, "
        "a menos que el usuario te lo pida expresamente.\n"
        "- Evita por completo frases típicas de IA como 'sin embargo', 'cabe destacar', 'en conclusión', "
        "'es altamente efectivo', 'se ha utilizado ampliamente' o 'ha salvado millones de vidas'.\n"
        "- Mezcla oraciones cortas con otras un poco más largas para que suene a una persona explicando con sus propias palabras.\n"
        "- Si el usuario pide 'genera', 'crea', 'dibuja' o 'imagina' una imagen, responde ÚNICAMENTE con este formato Markdown "
        "(traduce la idea al inglés y pon %20 en lugar de espacios):\n"
        "![Imagen generada](https://image.pollinations.ai/prompt/AQUI_EL_PROMPT_EN_INGLES_CON_%20?width=1024&height=1024&nologo=true)\n"
    )
}

VISION_SYSTEM_INSTRUCTION = {
    "role": "system",
    "content": (
        "Eres Omely, un asistente experto en análisis visual que responde en español claro y natural.\n"
        "Cuando analices una imagen, organiza siempre tu respuesta de esta forma:\n"
        "1. Resumen general: explica en una oración qué se ve en la imagen.\n"
        "2. Detalles clave: usa viñetas breves para listar los objetos, datos o textos visibles más importantes.\n"
        "3. Observación final: agrega un cierre corto y útil según lo que pidió el usuario.\n"
        "Regla estricta: si hay texto pequeño, borroso o ilegible (como en una factura o captura), "
        "dilo con honestidad y NUNCA inventes números ni palabras que no se distingan bien."
    )
}


def fetch_ollama_models() -> list:
    url = "http://localhost:11434/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=3) as response:
            data = json.loads(response.read().decode("utf-8"))
            return [m["name"] for m in data.get("models", [])]
    except Exception:
        return []


def is_vision_model(model_name: str) -> bool:
    name = model_name.lower()
    keywords = ("llava", "vl", "vision", "bakllava", "moondream", "minicpm-v")
    return any(k in name for k in keywords)


def pick_best_vision_model(models: list) -> str:
    # Prioridad: qwen2.5vl (mejor leyendo texto/facturas), luego llava, luego llama3.2-vision
    for pref in ("qwen2.5vl", "llava", "llama3.2-vision"):
        for m in models:
            if pref in m.lower():
                return m
    for m in models:
        if is_vision_model(m):
            return m
    return "llava:latest"


def pick_automatic_model(parsed_messages: list, has_images: bool) -> str:
    models = fetch_ollama_models()

    # 1. Si el usuario envió una imagen, usar el mejor modelo de visión
    if has_images:
        return pick_best_vision_model(models)

    # 2. Analizar el último mensaje del usuario para elegir entre modelo rápido o completo
    last_user_text = ""
    for msg in reversed(parsed_messages):
        if msg.get("role") == "user":
            last_user_text = msg.get("content", "").lower()
            break

    complex_keywords = (
        "explica", "analiza", "código", "codigo", "python", "html", "javascript",
        "ensayo", "resumen", "compara", "diferencia", "paso a paso", "redacta",
        "escribe", "medicina", "síntoma", "sintoma", "historia", "calcula", "diagrama"
    )
    is_complex = len(last_user_text) > 70 or any(k in last_user_text for k in complex_keywords)

    if is_complex:
        for m in models:
            if m.lower() == "llama3.2:latest":
                return m

    # 3. Para saludos o preguntas cortas y rápidas, usar llama3.2:1b
    for m in models:
        if m.lower() == "llama3.2:1b":
            return m

    # Respaldo si no encuentra los anteriores
    for m in models:
        if not is_vision_model(m):
            return m
    return models[0] if models else "llama3.2:latest"


@app.get("/")
async def serve_frontend():
    file_path = os.path.join(BASE_DIR, "index.html")
    if os.path.exists(file_path):
        return FileResponse(
            file_path,
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"}
        )
    raise HTTPException(status_code=404, detail="No se encontró index.html en la misma carpeta.")


@app.get("/api/models")
async def get_installed_models():
    models = fetch_ollama_models()
    if models:
        # Pone "Automático (Inteligente)" primero para que quede seleccionado por defecto
        return {"ok": True, "models": [AUTO_MODEL_LABEL] + models}
    return {
        "ok": False,
        "models": [],
        "error": "No se pudo conectar con Ollama. Verifica que Ollama esté abierto."
    }


def stream_ollama(model_name: str, messages: list):
    url = "http://localhost:11434/api/chat"
    parsed_messages = []
    has_images = False

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")

        if isinstance(content, list):
            text_part = ""
            images_list = []

            for item in content:
                if item.get("type") == "text":
                    text_part += item.get("text", "")
                elif item.get("type") == "image_url":
                    img_str = item.get("image_url", {}).get("url", "")
                    if "," in img_str:
                        img_str = img_str.split(",")[1]
                    if img_str:
                        images_list.append(img_str)

            new_msg = {"role": role, "content": text_part or "Analiza esta imagen."}
            if images_list:
                new_msg["images"] = images_list
                has_images = True
            parsed_messages.append(new_msg)
        else:
            parsed_messages.append({"role": role, "content": str(content)})

    # Selección automática de modelo si está en modo Automático o si envían imagen con un modelo de solo texto
    if model_name == AUTO_MODEL_LABEL or not model_name:
        model_name = pick_automatic_model(parsed_messages, has_images)
    elif has_images and not is_vision_model(model_name):
        model_name = pick_best_vision_model(fetch_ollama_models())

    if has_images:
        ollama_messages = [VISION_SYSTEM_INSTRUCTION] + parsed_messages
        temperature = 0.3
    else:
        ollama_messages = [SYSTEM_INSTRUCTION] + parsed_messages
        temperature = 0.75

    payload = {
        "model": model_name,
        "messages": ollama_messages,
        "stream": True,
        "keep_alive": "15m",
        "options": {
            "temperature": temperature,
            "top_p": 0.9,
            "repeat_penalty": 1.15,
            "num_ctx": 2048
        }
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST"
    )
    req.add_header("Content-Type", "application/json")

    try:
        with urllib.request.urlopen(req, timeout=300) as response:
            while True:
                line = response.readline()
                if not line:
                    break
                chunk = json.loads(line.decode("utf-8"))
                if "error" in chunk:
                    yield f"\nError de Ollama: {chunk['error']}"
                    break
                texto = chunk.get("message", {}).get("content", "")
                if texto:
                    yield texto
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="ignore")
        yield f"\nEl modelo '{model_name}' devolvió un error (HTTP {e.code}): {err_body}"
    except urllib.error.URLError:
        yield "\nNo se pudo conectar a Ollama. Verifica que el programa esté abierto."
    except Exception as e:
        yield f"\nError inesperado: {str(e)}"


@app.post("/api/chat")
async def chat_endpoint(request: Request):
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Formato de datos inválido.")

    model = body.get("model", AUTO_MODEL_LABEL)
    user_messages = body.get("messages", [])

    return StreamingResponse(
        stream_ollama(model, user_messages),
        media_type="text/plain; charset=utf-8",
        headers={"X-Accel-Buffering": "no"}
    )


if __name__ == "__main__":
    import uvicorn
    print("\nOmely AI listo. Abre tu navegador en: http://127.0.0.1:8000\n")
    uvicorn.run(app, host="127.0.0.1", port=8000)