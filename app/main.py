from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware # 1. Importar el middleware
from pydantic import BaseModel
from typing import Dict, List
import logging
import uvicorn

# Asumo que estos módulos son internos de tu proyecto
from .matcher_improved import ImprovedPhraseMatcher as PhraseMatcher
from .groups import get_all_phrases
from .preprocess import spell_out_text

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Inicializar FastAPI
app = FastAPI(
    title="Buscador de Frase Similar",
    description="API para encontrar frases similares usando embeddings y similitud coseno",
    version="1.0.0"
)


URLS_VIDEOS: Dict[str, str] = {
    "Ayuda, por favor": "https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_emergencias/Ayuda_por_favor.mp4",
    "Llama a la policía": "https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_emergencias/Llama_policia.mp4",
    "Necesito un médico": "https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_emergencias/Necesito_un_medico.mp4",
    "Estoy herido": "https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_emergencias/Estoy_herido.mp4",
    "¿Dónde está el hospital?": "https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_emergencias/Dondeestaelhospital.mp4",
    "Es una emergencia": "https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_emergencias/Es_una_emergencia.mp4",
    "¿Necesitas ayuda?": "https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_emergencias/necesitasayuda.mp4",
    "¿Dónde está la salida": "https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_emergencias/Donde_esta_la_salida.mp4",
    "¡Fuego! ¡Fuego!": "https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_emergencias/Incendio.mp4",
    "Estoy sangrando": "https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_emergencias/Estoy_sangrando.mp4",
    "Alto": "https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_emergencias/Alto.mp4",
    "Hola": "https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_saludos/Hola.mp4",
    "Buenos días": "https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_saludos/Buenos_dias.mp4",
    "Buenas tardes": "https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_saludos/Buenas_tardes.mp4",
    "Buenas noches": "https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_saludos/buenas_noches.mp4",
    "¿Cómo estas?": "https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_saludos/Como_estas.mp4",
    "Bienvenido": "https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_saludos/Bienvenido.mp4",
    "Encantado de conocerte": "https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_saludos/Mucho_gusto.mp4",
    "¿Cómo te llamas?": "https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_saludos/Como_te_llamas.mp4",
    "Me llamo": "https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_saludos/Me_llamo.mp4",
    "Nos vemos": "https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_saludos/Nos_vemos.mp4",
    "Me voy": "https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_saludos/Me_voy.mp4",
    "Gracias": "https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_agradecimientos/Gracias.mp4",
    "Soy sordo": "https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_agradecimientos/Soy+sordo.mp4",
    "Sí": " https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_agradecimientos/sI.mp4",
    "No": "https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_agradecimientos/No.mp4",
    "Bien": "https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_agradecimientos/Bien.mp4",
    "No lo sé": "https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_agradecimientos/Nolose.mp4",
    "Perdón": "https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_agradecimientos/Perdon.mp4",
    "Entiendo": "https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_agradecimientos/Entiendo.mp4",
    "Mal": "https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_agradecimientos/Mal.mp4",
    "No entiendo": "https://singai-bucket-videos.s3.us-east-2.amazonaws.com/videos_agradecimientos/No+entiendo.mp4",
}

# 2. CONFIGURACIÓN DEL MIDDLEWARE CORS (SOLUCIÓN AL ERROR)
# Esto permite que tu app de React Native/Expo acceda a tu API
# a pesar de estar en diferentes orígenes (localhost:8081 -> 192.168.0.96:8000).
app.add_middleware(
    CORSMiddleware,
    # Permite todos los orígenes para facilitar el desarrollo con Expo Go
    # Es crucial para que el navegador/cliente móvil acepte la conexión
    allow_origins=["*"], 
    allow_credentials=True,
    # Permite todos los métodos, incluyendo POST y el necesario OPTIONS (preflight)
    allow_methods=["*"], 
    allow_headers=["*"], # Permite todos los encabezados
)

# Instancia global del matcher
matcher = None


class QueryRequest(BaseModel):
    """Modelo para la solicitud de búsqueda."""
    texto: str


class QueryResponse(BaseModel):
    """Modelo para la respuesta de búsqueda."""
    query: str
    grupo: str | None
    frase_similar: str
    similitud: float
    deletreo_activado: bool
    deletreo: List[str] | None = None
    total_caracteres: int | None = None
    url_video: str


class StatusResponse(BaseModel):
    """Modelo para la respuesta de estado."""
    status: str
    grupos_disponibles: List[str]
    total_frases: int


class SpellOutRequest(BaseModel):
    """Modelo para la solicitud de deletreo."""
    texto: str
    incluir_espacios: bool = True


class SpellOutResponse(BaseModel):
    """Modelo para la respuesta de deletreo."""
    texto_original: str
    deletreo: List[str]
    total_caracteres: int


@app.on_event("startup")
async def startup_event():
    """Inicializa el matcher mejorado al arrancar la aplicación."""
    global matcher
    try:
        logger.info("Inicializando la aplicación con matcher mejorado...")
        # Usar modelo balanceado optimizado para español con todas las mejoras
        matcher = PhraseMatcher(
            model_type="multilingual_balanced",  # Mejor modelo para español
            use_reranking=True,  # Re-ranking en dos fases
            use_synonym_expansion=True  # Expansión de sinónimos
        )
        matcher.initialize()
        logger.info("Aplicación inicializada correctamente con matcher mejorado")
    except Exception as e:
        logger.error(f"Error al inicializar la aplicación: {e}")
        raise


@app.get("/", response_model=StatusResponse)
async def root():
    """
    Endpoint raíz que muestra el estado del sistema.
    """
    try:
        grupos = get_all_phrases()
        total_frases = sum(len(frases) for frases in grupos.values())

        return StatusResponse(
            status="OK",
            grupos_disponibles=list(grupos.keys()),
            total_frases=total_frases
        )
    except Exception as e:
        logger.error(f"Error en endpoint root: {e}")
        raise HTTPException(status_code=500, detail="Error interno del servidor")


@app.post("/buscar", response_model=QueryResponse)
async def buscar_frase_similar(request: QueryRequest):
    """
    Busca la frase más similar al texto proporcionado.

    Args:
        request: Solicitud con el texto a buscar

    Returns:
        Respuesta con la frase más similar encontrada
    """
    if matcher is None:
        raise HTTPException(status_code=503, detail="Servicio no disponible: matcher no inicializado")

    if not request.texto or not request.texto.strip():
        raise HTTPException(status_code=400, detail="El texto no puede estar vacío")

    try:
        logger.info(f"Buscando similitud para: {request.texto}")
        resultado = matcher.search_similar_phrase(request.texto)
        
        frase_similar_key = resultado["frase_similar"]
        url_del_video = ""

        if not resultado["deletreo_activado"]:
            # Solo buscamos la URL si no activamos el modo deletreo
            url_del_video = URLS_VIDEOS.get(frase_similar_key, "")
            
            if not url_del_video:
                 # Manejo si la frase similar está en el PLN pero NO en el mapeo de videos
                logger.warning(f"URL de video NO encontrada para la frase: {frase_similar_key}")
        
        response = QueryResponse(
            query=resultado["query"],
            grupo=resultado["grupo"],
            frase_similar=resultado["frase_similar"],
            similitud=resultado["similitud"],
            deletreo_activado=resultado["deletreo_activado"],
            deletreo=resultado.get("deletreo"),
            total_caracteres=resultado.get("total_caracteres"),
            url_video=url_del_video
        )

        if resultado["deletreo_activado"]:
            logger.info(f"Resultado: {response.grupo} - {response.similitud} (DELETREO ACTIVADO)")
        else:
            logger.info(f"Resultado: {response.grupo} - {response.similitud} - URL: {url_del_video[:40]}...")

        return response

    except Exception as e:
        logger.error(f"Error al buscar frase similar: {e}")
        raise HTTPException(status_code=500, detail="Error interno del servidor")


@app.get("/grupos")
async def obtener_grupos():
    """
    Obtiene todos los grupos y sus frases.

    Returns:
        Diccionario con todos los grupos y frases
    """
    try:
        grupos = get_all_phrases()
        return {"grupos": grupos}
    except Exception as e:
        logger.error(f"Error al obtener grupos: {e}")
        raise HTTPException(status_code=500, detail="Error interno del servidor")


@app.get("/grupos/{grupo}")
async def obtener_frases_grupo(grupo: str):
    """
    Obtiene las frases de un grupo específico.

    Args:
        grupo: Nombre del grupo (A, B, C)

    Returns:
        Lista de frases del grupo
    """
    try:
        grupos = get_all_phrases()
        if grupo not in grupos:
            raise HTTPException(status_code=404, detail=f"Grupo '{grupo}' no encontrado")

        return {
            "grupo": grupo,
            "frases": grupos[grupo]
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error al obtener frases del grupo {grupo}: {e}")
        raise HTTPException(status_code=500, detail="Error interno del servidor")


@app.post("/deletreo", response_model=SpellOutResponse)
async def deletrear_texto(request: SpellOutRequest):
    """
    Deletrea el texto proporcionado carácter por carácter.

    Args:
        request: Solicitud con el texto a deletrear

    Returns:
        Respuesta con el deletreo del texto
    """
    if not request.texto:
        raise HTTPException(status_code=400, detail="El texto no puede estar vacío")

    try:
        logger.info(f"Deletreando texto: {request.texto}")
        deletreo = spell_out_text(request.texto, request.incluir_espacios)

        response = SpellOutResponse(
            texto_original=request.texto,
            deletreo=deletreo,
            total_caracteres=len(deletreo)
        )

        logger.info(f"Deletreo completado: {len(deletreo)} caracteres")
        return response

    except Exception as e:
        logger.error(f"Error al deletrear texto: {e}")
        raise HTTPException(status_code=500, detail="Error interno del servidor")


@app.get("/health")
async def health_check():
    """
    Endpoint de verificación de salud del servicio.

    Returns:
        Estado del servicio
    """
    try:
        # Verificar que el matcher esté inicializado
        if matcher is None:
            return {"status": "unhealthy", "reason": "Matcher no inicializado"}

        # Verificar que los grupos se puedan cargar
        grupos = get_all_phrases()
        if not grupos:
            return {"status": "unhealthy", "reason": "No se pudieron cargar los grupos"}

        return {"status": "healthy"}
    except Exception as e:
        logger.error(f"Error en health check: {e}")
        return {"status": "unhealthy", "reason": str(e)}


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
