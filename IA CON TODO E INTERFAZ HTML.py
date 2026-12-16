import os
import queue
import random
import threading
import time
from flask import Flask, render_template
from flask_socketio import SocketIO
import numpy as np
import pyttsx3
import snap7
import sounddevice as sd
from faster_whisper import WhisperModel
from sklearn.covariance import EllipticEnvelope
from snap7.util import get_dint, get_real, set_bool

# ---------------------------------------------------------
# CONFIGURACIÓN GENERAL Y FLASK-SOCKETIO
# ---------------------------------------------------------
# Al inicio del script de Python
# 1. Primero defines las rutas y creas la aplicación Flask
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IP_PLC = "192.168.1.4"

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["SECRET_KEY"] = "aura_secret_key"
print("========================================")
print("PYTHON:", __file__)
print("BASE_DIR:", BASE_DIR)
print("INDEX:", os.path.join(BASE_DIR, "templates", "index.html"))
print("========================================")

# 2. LUEGO inicializas SocketIO pasándole la 'app' ya creada
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

intencion_detectada = None
AURA_ACTIVA = False
AURA_HABLANDO = False
voz_en_proceso = False


# Constantes para Mantenimiento Predictivo
CICLOS_MAX = 5000000.0
ARRANQUES_MAX_MOTOR = 1000000.0
MAX_PULSOS_PARO_EMERGENCIA = 1000000.0
MAX_CICLOS_ELECTROVALVULA = 3000000.0
TIEMPO_INICIO_PROGRAMA = time.time()

# Variables de Machine Learning para Anomaly Detection
DATOS_T, DATOS_P, DATOS_C = [], [], []
LIMITE_MUESTRAS_CALIBRACION = 100
CALIBRADO_T = CALIBRADO_P = CALIBRADO_C = False
MODELO_T = MODELO_P = MODELO_C = None


# ---------------------------------------------------------
# FUNCIONES MATEMÁTICAS PREDICTIVAS Y RIESGO
# ---------------------------------------------------------
def calcular_riesgo_anomalia(
    dist_t,
    dist_p,
    dist_c,
    anomalia_t,
    anomalia_p,
    anomalia_c,
    racha_t,
    racha_p,
    racha_c,
    tendencia_t,
    tendencia_p,
    tendencia_c
):
    """
    Calcula un índice estimado de riesgo de 0 a 100.

    El índice combina:
    - Severidad de la anomalía: 45%
    - Persistencia: 25%
    - Cantidad de sensores afectados: 15%
    - Tendencia: 15%

    IMPORTANTE:
    Este valor es un índice de riesgo estimado,
    no una probabilidad estadística real de falla.
    """

    severidades = []

    # -----------------------------------------------------
    # 1. SEVERIDAD DE CADA ANOMALÍA
    # -----------------------------------------------------

    if anomalia_t:
        severidad_t = min(
            100.0,
            max(0.0, ((-dist_t) - 0.15) / 0.35 * 100.0)
        )
        severidades.append(severidad_t)

    if anomalia_p:
        severidad_p = min(
            100.0,
            max(0.0, ((-dist_p) - 0.15) / 0.35 * 100.0)
        )
        severidades.append(severidad_p)

    if anomalia_c:
        severidad_c = min(
            100.0,
            max(0.0, ((-dist_c) - 0.15) / 0.35 * 100.0)
        )
        severidades.append(severidad_c)

    if not severidades:
        return 0.0, "sin anomalía"

    severidad = max(severidades)


    # -----------------------------------------------------
    # 2. PERSISTENCIA
    # -----------------------------------------------------

    racha_maxima = max(
        racha_t,
        racha_p,
        racha_c
    )

    persistencia = min(
        100.0,
        (racha_maxima / 10.0) * 100.0
    )


    # -----------------------------------------------------
    # 3. CANTIDAD DE SENSORES AFECTADOS
    # -----------------------------------------------------

    sensores_afectados = sum([
        anomalia_t,
        anomalia_p,
        anomalia_c
    ])

    if sensores_afectados == 1:
        multisensor = 0.0

    elif sensores_afectados == 2:
        multisensor = 50.0

    else:
        multisensor = 100.0


    # -----------------------------------------------------
    # 4. TENDENCIA
    # -----------------------------------------------------

    tendencias = sum([
        tendencia_t,
        tendencia_p,
        tendencia_c
    ])

    tendencia = min(
        100.0,
        (tendencias / 3.0) * 100.0
    )


    # -----------------------------------------------------
    # 5. ÍNDICE FINAL
    # -----------------------------------------------------

    indice_riesgo = (
        severidad * 0.45
        + persistencia * 0.25
        + multisensor * 0.15
        + tendencia * 0.15
    )

    indice_riesgo = min(
        100.0,
        max(0.0, indice_riesgo)
    )


    # -----------------------------------------------------
    # 6. TIEMPO ESTIMADO
    # -----------------------------------------------------

    if indice_riesgo >= 85:
        tiempo_texto = "menos de 12 horas"

    elif indice_riesgo >= 70:
        tiempo_texto = "12 a 24 horas"

    elif indice_riesgo >= 50:
        tiempo_texto = "24 a 48 horas"

    elif indice_riesgo >= 25:
        tiempo_texto = "3 a 5 días"

    else:
        tiempo_texto = "más de 5 días"


    return round(indice_riesgo, 1), tiempo_texto


def obtener_nivel_riesgo(probabilidad):
    if probabilidad < 40:
        return "BAJO"
    elif probabilidad < 65:
        return "MEDIO"
    elif probabilidad < 85:
        return "ALTO"
    else:
        return "CRITICO"


def calcular_vida_util_restante(ciclos_actuales):
    tiempo_transcurrido = time.time() - TIEMPO_INICIO_PROGRAMA
    dias_operando = max(tiempo_transcurrido / 86400.0, 0.001)
    ciclos_restantes = max(CICLOS_MAX - ciclos_actuales, 0)
    if ciclos_actuales == 0:
        return 5.0
    return (ciclos_restantes / (ciclos_actuales / dias_operando)) / 365.0


def vida_util_motor(arranques_actuales):
    tiempo_transcurrido = time.time() - TIEMPO_INICIO_PROGRAMA
    dias_operando = max(tiempo_transcurrido / 86400.0, 0.001)
    arranques_restantes = max(ARRANQUES_MAX_MOTOR - arranques_actuales, 0)
    if arranques_actuales == 0:
        return 10.0
    return (
        arranques_restantes / (arranques_actuales / dias_operando)
    ) / 365.0


def vida_util_electrovalvula(ciclos_actuales):
    tiempo_transcurrido = time.time() - TIEMPO_INICIO_PROGRAMA
    dias_operando = max(tiempo_transcurrido / 86400.0, 0.001)
    ciclos_restantes = max(MAX_CICLOS_ELECTROVALVULA - ciclos_actuales, 0)
    if ciclos_actuales == 0:
        return 7.0
    return (ciclos_restantes / (ciclos_actuales / dias_operando)) / 365.0


def vida_util_paro_emergencia(pulsos_actuales):
    tiempo_transcurrido = time.time() - TIEMPO_INICIO_PROGRAMA
    dias_operando = max(tiempo_transcurrido / 86400.0, 0.001)
    pulsos_restantes = max(MAX_PULSOS_PARO_EMERGENCIA - pulsos_actuales, 0)
    if pulsos_actuales == 0:
        return 15.0
    return (pulsos_restantes / (pulsos_actuales / dias_operando)) / 365.0


# ---------------------------------------------------------
# PROCESAMIENTO DE LENGUAJE NATURAL (NLP)
# ---------------------------------------------------------
def clasificar_intencion(texto):
    t = texto.lower()
    if any(
        p in t
        for p in [
            "despierta",
            "actívate",
            "activat",
            "enciende",
            "buenas",
            "buenos días",
            "escucha aura",
            "iniciar asistente",
            "háblame",
            "sistema en línea",
            "desfierta",
            "la esperta",
            "esberta",
            "¡esperta",
            "¡vierta",
            "vierda",
            "desperta",
            "despierto",
            " respierta",
            "pierda",
            "la izquierda",
            "de fierta",
            "espierta",
            "me esperta",
            "de fuerta",


        ]
    ):
        return "DESPERTAR"
    elif any(
        p in t
        for p in [
            "duérmete",
            "duermete",
            "apágate",
            "apagate",
            "descansa",
            "modo de espera",
            "adiós",
            "adios",
            "modo pasivo",
            "silencio",
            "vuelve a dormir",
            "párate",
            "parate",
            "dormete",
            "¡dormate",
            "dormate",
            "duormete",
            "tormenta",
            "nuevamente",
            "guarmité",
            "duormente",
            "¡apa goto",
            "duaramente",
            "dormeta",
            "¡dorante",
            "vermete",
            "durmete",
            "¡gueramete",
            " dueramete  ",
            "¡gormate",
            "bormete",
            "¡burmete",
            "¡dorvete",
            "¡dórmete"
            

        
            
        ]
    ):
        return "DORMIR"
    elif any(
        p in t
        for p in [
            "arranca",
            "arrancar",
            "iniciar marcha",
            "encender motor",
            "poner en marcha",
            "iniciar proceso",
            "banda en marcha",
            "dale play",
            "enciende la banda",
            "activar motores",
            "iniciar producción",
            "inicia",
            "enciende",
            "y misia",
            "y misión",
            "enfende",
            "enciéndolo"

        ]
    ):
        return "START_BANDA"
    elif any(
        p in t
        for p in [
            "detener",
            "detén",
            "deten",
            "parar banda",
            "frena",
            "frenar",
            "apaga todo",
            "para el motor",
            "stop proceso",
            "detener marcha",
            "apagar el proceso",
            "¡prena",
            "¡verena",
            "perena",
            "verena",
            "¡vrena",
            "prena",
            "brena",
            "¡parena",
            "¡brenna",
            "pero no",
            "arena",
            "¡bren",
            "¡vrena",
            "vrena",
            "¡forena",
            "¡bena",
            "¡biena",
            "trena",
            "¡pena"
            

        ]
    ):
        return "STOP_BANDA"
    elif any(
        p in t
        for p in [
            "temperatura",
            "grados",  
            "primera entrada",
            "primera analógica",
            "primera analogica",
            "calor",
            "caldera",
            "en peratura",
            "emperaturas",
            "en peradura"
            
        ]
    ):
        return "VER_TEMP"
    elif any(
        p in t
        for p in [
            "presión",
            "presion",
            "psi",
            "libras",
            "segunda entrada",
            "segunda analógica",
            "segunda analogica",
            "neumática",
            "neumatica",
            "manómetro",
            "manometro"
        ]
    ):
        return "VER_PRESION"
    elif any(
        p in t
        for p in [
            "corriente",
            "amperaje",
            "amperios",
            "tercera entrada",
            "tercera analógica",
            "tercera analogica",
            "consumo eléctrico",
            "consumo electrico",
            "carga del motor",
            "¡garriente",
            "¡garriente."
            
            
        ]
    ):
        return "VER_CORRIENTE"
    elif (
        "reporte completo" in t
        or "diagnóstico general" in t
        or "diagnostico general" in t
        or "reporte de todos" in t
        or "vida útil de todos" in t
        or "vida de todo" in t
        or "estado general predictivo" in t
    ):
        return "VER_VIDA_TODOS"
    elif "motor" in t and (
        "vida" in t or "desgaste" in t or "mantenimiento" in t or "fallar" in t
    ):
        return "VER_VIDA_MOTOR"
    elif (
        "inicio" in t or "arranque" in t or "marcha" in t
    ) and (
        "vida" in t
        or "desgaste" in t
        or "pulsador" in t
        or "botón" in t
        or "boton" in t
    ):
        return "VER_VIDA_INICIO"
    elif (
        ("paro" in t or "parada" in t or "detención" in t or "detencion" in t)
        and ("vida" in t or "desgaste" in t)
        and "emergencia" not in t
    ):
        return "VER_VIDA_PARO"
    elif (
        "electroválvula" in t
        or "electrovalvula" in t
        or "válvula" in t
        or "valvula" in t
        or "solenoide" in t
        or "electróvalbula" in t
        or "¡valbula" in t
        or "suele noide" in t
        or "electrovalgula" in t
        or "malbola" in t
        or "¡balbola" in t
        or "¡valbola" in t
        or "electrovaludo" in t
        or "electrobalzla" in t
        or "elektro balgula" in t
        or "no le no iré" in t
        or "¡valbuela" in t
        or "¡val voila" in t
        or "¡balbula" in t
        or "albola" in t
        or "¡valgula" in t
        or "¡balpula" in t
        or "electrobalbula" in t
        or "electro valgula" in t

    ):
        return "VER_VIDA_VALVULA"
    elif "emergencia" in t or "hongo" in t or "seguridad" in t:
        return "VER_VIDA_EMERGENCIA"
    elif any(
        p in t
        for p in [
            "pulsaciones",
            "contadores",
            "cuántas pulsaciones",
            "cuantas pulsaciones",
            "registro de activación",
            "registro de activacion",
        ]
    ):
        return "VER_CONTEOS"
    elif any(
        p in t
        for p in [
            "quién eres",
            "quien eres",
            "preséntate",
            "presentate",
            "tu nombre y función",
            "tu objetivo",
            "bien eres",
            "y bien ¡es es",
            "bienvenido",
            "bien edifices",

        ]
    ):
        return "PRESENTACION"
    return None


# ---------------------------------------------------------
# SÍNTESIS DE VOZ Y EMISIÓN WEBSOCKET
# ---------------------------------------------------------


def liberar_retencion_alarma_ia():

    global alarma_ia_retenida

    # ---------------------------------------------------------
    # AURA YA TERMINÓ DE HABLAR
    # ---------------------------------------------------------

    alarma_ia_retenida = False

    print("✅ RETENCIÓN DE ALARMA ML LIBERADA")

def _ejecutar_voz(texto):
    global AURA_HABLANDO, voz_en_proceso

    try:

        AURA_HABLANDO = True

        # AURA ESTÁ HABLANDO
        socketio.emit("estado_aura", {
            "hablando": True,
            "activa": True
        })

        engine = pyttsx3.init()

        engine.setProperty("rate", 175)

        voices = engine.getProperty("voices")

        if len(voices) > 2:
            engine.setProperty("voice", voices[2].id)
        else:
            engine.setProperty("voice", voices[0].id)

        engine.say(texto)

        engine.runAndWait()

        engine.stop()

    except Exception as e:

        print(f"[Error de Voz] {e}")

    finally:

        AURA_HABLANDO = False
        voz_en_proceso = False

        print("🔴 AURA TERMINÓ DE HABLAR")

        socketio.emit("estado_aura", {
            "hablando": False,
            "activa": AURA_ACTIVA
        })

def hablar(texto):

    global voz_en_proceso

    # =========================================================
    # EVITAR DOS LOCUCIONES SIMULTÁNEAS
    # =========================================================

    if voz_en_proceso:

        print("⚠️ AURA ya está hablando. Nueva locución ignorada.")

        return


    # =========================================================
    # BLOQUEAR NUEVA LOCUCIÓN
    # =========================================================

    voz_en_proceso = True


    threading.Thread(
        target=_ejecutar_voz,
        args=(texto,),
        daemon=True
    ).start()

# ---------------------------------------------------------
# RUTAS WEB (FLASK)
# ---------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


# ---------------------------------------------------------
# RECONOCIMIENTO DE VOZ CONTINUO (FASTER-WHISPER)
# ---------------------------------------------------------
def reconocer_voz_bucle():
    global intencion_detectada, AURA_HABLANDO

    print("[IA Aura] Cargando modelo Faster-Whisper...")
    modelo_whisper = WhisperModel("tiny", device="cpu", compute_type="float32")
    print("[IA Aura] Modelo de voz cargado.")

    TASA_MUESTREO = 16000
    UMBRAL_SILENCIO = 0.002
    TIEMPO_SILENCIO_MAX = 0.8

    buffer_audio = []
    hablando_flag = False
    segundos_silencio = 0.0
    procesar_ahora = False

    def callback_audio(indata, frames, time_info, status):
        nonlocal hablando_flag, segundos_silencio, buffer_audio, procesar_ahora

        if AURA_HABLANDO or procesar_ahora:
            return

        audio_chunk = indata[:, 0]
        amplitud = np.abs(audio_chunk).mean()

        if amplitud > UMBRAL_SILENCIO:
            if not hablando_flag:
                hablando_flag = True
            buffer_audio.append(audio_chunk.copy())
            segundos_silencio = 0.0
        else:
            if hablando_flag:
                buffer_audio.append(audio_chunk.copy())
                segundos_silencio += frames / TASA_MUESTREO

                if segundos_silencio >= TIEMPO_SILENCIO_MAX:
                    procesar_ahora = True

    stream = sd.InputStream(
        samplerate=TASA_MUESTREO,
        channels=1,
        callback=callback_audio,
        device=None,
    )

    with stream:
        while True:
            if procesar_ahora and len(buffer_audio) > 0:
                audio_a_procesar = buffer_audio.copy()
                buffer_audio = []
                hablando_flag = False
                segundos_silencio = 0.0
                audio_completo = np.concatenate(audio_a_procesar, axis=0)

                try:
                    intencion_deducida = None
                    segmentos, _ = modelo_whisper.transcribe(
                        audio_completo,
                        language="es",
                        beam_size=5,
                        vad_filter=True,
                    )
                    texto_crudo = (
                        "".join([s.text for s in segmentos])
                        .lower()
                        .strip()
                        .replace(".", "")
                        .replace(",", "")
                        .replace("?", "")
                        .replace("!", "")
                    )
                    print(f"LA IA ESCUCHO: {texto_crudo}")

                    if texto_crudo:
                        intencion_deducida = clasificar_intencion(texto_crudo)

                        # AURA dormida: solamente reconoce el comando de despertar
                        if not AURA_ACTIVA:
                            if intencion_deducida == "DESPERTAR":
                                print(
                                    f"🎙️ [AURA DORMIDA] Comando de despertar detectado: '{texto_crudo}'"
                                )
                                intencion_detectada = "DESPERTAR"

                        # AURA activa: puede procesar cualquier intención
                        else:
                            if intencion_deducida:
                                print(
                                    f"🎙️ [Voz Reconocida] Intención: {intencion_deducida} ('{texto_crudo}')"
                                )

                                socketio.emit(
                                    "transcripcion",
                                    {
                                        "frase": texto_crudo,
                                        "intencion": intencion_deducida,
                                    },
                                )
                                intencion_detectada = intencion_deducida

                except Exception as e:
                    print(f"[Error Whisper] {e}")

                procesar_ahora = False

            time.sleep(0.1)

# ---------------------------------------------------------
# LAZO DE CONTROL INDUSTRIAL Y MONITOREO S7
# ---------------------------------------------------------
def lazo_control_industrial():
    global intencion_detectada, AURA_ACTIVA, voz_en_proceso
    global CALIBRADO_T, CALIBRADO_P, CALIBRADO_C
    global MODELO_T, MODELO_P, MODELO_C

    plc = snap7.client.Client()
    print(f"Conectando al PLC Siemens S7 ({IP_PLC})...")

    dist_t_anterior = None
    dist_p_anterior = None
    dist_c_anterior = None

    try:
        plc.connect(IP_PLC, 0, 1)
        print("¡Conexión S7 establecida con éxito!")
        socketio.emit("estado_plc", {"conectado": True})

        alarma_ia_reproducida = False
        alarma_fisica_reproducida = False
        alarma_ia_retenida = False
        alarma_ia_en_proceso = False
        voz_en_proceso = False

        while True:
            # Lectura de Contadores (DINT - 4 bytes)
            pulsos_inicio = get_dint(plc.mb_read(4, 4), 0)
            pulsos_paro = get_dint(plc.mb_read(8, 4), 0)
            arranques_motor = get_dint(plc.mb_read(12, 4), 0)
            contador_electrovalvula = get_dint(plc.mb_read(16, 4), 0)
            pulsos_paro_emergencia = get_dint(plc.mb_read(20, 4), 0)

            # Lectura de Variables Analógicas (REAL - 4 bytes)
            temperatura_c = get_real(plc.mb_read(54, 4), 0)
            presion_psi = get_real(plc.mb_read(62, 4), 0)
            corriente_amp = get_real(plc.mb_read(70, 4), 0)

            # -----------------------------------------------------
            # CALIBRACIÓN Y EVALUACIÓN ML (ELLIPTIC ENVELOPE)
            # -----------------------------------------------------
            distancias_anomalia = []
            # ==========================================
# DISTANCIAS DE ANOMALIA
# ==========================================

            dist_t = 0.0
            dist_p = 0.0
            dist_c = 0.0

            # 1. TEMPERATURA
            if not CALIBRADO_T:
                DATOS_T.append(float(temperatura_c))
                if len(DATOS_T) >= LIMITE_MUESTRAS_CALIBRACION:
                    datos_ruido = [
                        x + random.uniform(-3.0, 3.0) for x in DATOS_T
                    ]
                    MODELO_T = EllipticEnvelope(
                        contamination=0.005, random_state=42
                    ).fit(np.array(datos_ruido).reshape(-1, 1))
                    CALIBRADO_T = True
                    print("✅ Modelo Temperatura Calibrado.")
                anomalia_t = False
            else:
                dist_t = float(
                    MODELO_T.decision_function(np.array([[temperatura_c]]))[0]
                )
                anomalia_t = dist_t < -0.15
                if anomalia_t:
                    distancias_anomalia.append(dist_t)
                if anomalia_t:
                    racha_anomalia_t += 1
                else:
                        racha_anomalia_t = 0
                


            # 2. PRESIÓN
            if not CALIBRADO_P:
                DATOS_P.append(float(presion_psi))
                if len(DATOS_P) >= LIMITE_MUESTRAS_CALIBRACION:
                    datos_ruido = [
                        x + random.uniform(-10.0, 10.0) for x in DATOS_P
                    ]
                    MODELO_P = EllipticEnvelope(
                        contamination=0.005, random_state=42
                    ).fit(np.array(datos_ruido).reshape(-1, 1))
                    CALIBRADO_P = True
                    print("✅ Modelo Presión Calibrado.")
                anomalia_p = False
            else:
                dist_p = float(
                    MODELO_P.decision_function(np.array([[presion_psi]]))[0]
                )
                anomalia_p = dist_p < -0.15
                if anomalia_p:
                    distancias_anomalia.append(dist_p)

                if anomalia_p:
                    racha_anomalia_p += 1
                else:
                    racha_anomalia_p = 0


            # 3. CORRIENTE
            if not CALIBRADO_C:
                DATOS_C.append(float(corriente_amp))
                if len(DATOS_C) >= LIMITE_MUESTRAS_CALIBRACION:
                    datos_ruido = [
                        x + random.uniform(-0.005, 0.005) for x in DATOS_C
                    ]
                    MODELO_C = EllipticEnvelope(
                        contamination=0.001, random_state=42
                    ).fit(np.array(datos_ruido).reshape(-1, 1))
                    CALIBRADO_C = True
                    print("✅ Modelo Corriente Calibrado.")
                anomalia_c = False
            else:
                dist_c = float(
                    MODELO_C.decision_function(np.array([[corriente_amp]]))[0]
                )
                anomalia_c = dist_c < -0.13
                if anomalia_c:
                    distancias_anomalia.append(dist_c)

                if anomalia_c:
                    racha_anomalia_c += 1
                else:
                    racha_anomalia_c = 0


            # -----------------------------------------------------
# TENDENCIA DE LAS ANOMALÍAS
# -----------------------------------------------------

            tendencia_t = False
            tendencia_p = False
            tendencia_c = False


            if CALIBRADO_T and dist_t_anterior is not None:
                tendencia_t = dist_t < dist_t_anterior


            if CALIBRADO_P and dist_p_anterior is not None:
                tendencia_p = dist_p < dist_p_anterior


            if CALIBRADO_C and dist_c_anterior is not None:
                tendencia_c = dist_c < dist_c_anterior


            # Guardar valores actuales para el siguiente ciclo
            if CALIBRADO_T:
                dist_t_anterior = dist_t

            if CALIBRADO_P:
                dist_p_anterior = dist_p

            if CALIBRADO_C:
                dist_c_anterior = dist_c

            SISTEMA_CALIBRADO = CALIBRADO_T and CALIBRADO_P and CALIBRADO_C
            anomalia_ia = anomalia_t or anomalia_p or anomalia_c

            prob_falla = 0.0
            tiempo_fallo = ""
            nivel_riesgo = "BAJO"
            variable_principal = "NINGUNA"


            if anomalia_ia and distancias_anomalia:

                prob_falla, tiempo_fallo = calcular_riesgo_anomalia(
                    dist_t,
                    dist_p,
                    dist_c,
                    anomalia_t,
                    anomalia_p,
                    anomalia_c,
                    racha_anomalia_t,
                    racha_anomalia_p,
                    racha_anomalia_c,
                    tendencia_t,
                    tendencia_p,
                    tendencia_c
                )


                # -----------------------------------------------------
                # NIVEL DE RIESGO
                # -----------------------------------------------------

                nivel_riesgo = obtener_nivel_riesgo(prob_falla)


                # -----------------------------------------------------
                # VARIABLE PRINCIPAL
                # -----------------------------------------------------

                variables_anomalia = {}


                if anomalia_t:
                    variables_anomalia["TEMPERATURA"] = abs(dist_t)


                if anomalia_p:
                    variables_anomalia["PRESIÓN"] = abs(dist_p)


                if anomalia_c:
                    variables_anomalia["CORRIENTE"] = abs(dist_c)


                if variables_anomalia:

                    variable_principal = max(
                        variables_anomalia,
                        key=variables_anomalia.get
                    )


                # -----------------------------------------------------
                # MENSAJE DE AURA
                # -----------------------------------------------------

                if not alarma_ia_reproducida and not voz_en_proceso and AURA_ACTIVA:

                    mensaje_anomalia = (
                        f"Falla detectada. "
                        f"El nivel de riesgo es {nivel_riesgo.lower()}, "
                        f"con un índice estimado de {prob_falla} por ciento. "
                        f"El sensor involucrado es "
                        f"{variable_principal.lower()}."
                    )

                    hablar(mensaje_anomalia)

                    alarma_ia_reproducida = True
                    alarma_ia_retenida = True
                    alarma_ia_en_proceso = True


            elif not anomalia_ia and alarma_ia_reproducida:

                if not AURA_HABLANDO:
                    
                    alarma_ia_reproducida = False
                    alarma_ia_en_proceso = False
                    alarma_ia_retenida = False

            # INTERRUPCIÓN Y SEGURIDAD POR LÍMITES FÍSICOS
            anomalia_limite_fisico = (
                temperatura_c > 55.0
                or presion_psi < 10.0
                or corriente_amp > 1.5
            )
            byte_marcas = plc.mb_read(0, 1)

            if anomalia_limite_fisico:
                set_bool(byte_marcas, 0, 0, True)
                set_bool(byte_marcas, 0, 1, False)
                plc.mb_write(0, 1, byte_marcas)

                if not alarma_fisica_reproducida and not voz_en_proceso and AURA_ACTIVA:
                    if temperatura_c > 55.0:
                        hablar(
                            "Atención, la línea de producción se detuvo por un exceso crítico de temperatura."
                        )
                    elif presion_psi < 10.0:
                        hablar(
                            "Alerta del sistema, proceso interrumpido debido a una perdida en la presion neumática."
                        )
                    elif corriente_amp > 1.5:
                        hablar(
                            "Seguridad activa detectada, se registró una sobrecorriente en el motor principal."
                        )
                    alarma_fisica_reproducida = True
            else:
                set_bool(byte_marcas, 0, 0, False)
                plc.mb_write(0, 1, byte_marcas)
                if (
                    alarma_fisica_reproducida
                    and temperatura_c < 45.0
                    and presion_psi > 10.0
                    and corriente_amp < 0.8
                ):
                    alarma_fisica_reproducida = False

            # Transmisión por WebSockets a la Interfaz Web
            print(">>> EMITIENDO TELEMETRIA A WEBSOCKETS...")
            socketio.emit(
                "telemetria",
                {
                    "temp": round(temperatura_c, 1),
                    "presion": round(presion_psi, 1),
                    "corriente": round(corriente_amp, 1),
                    "anomalia_ml": anomalia_ia,
                    "prob_falla": prob_falla,
                    "tiempo_fallo": tiempo_fallo,
                    "calibrado": SISTEMA_CALIBRADO,
                    "muestras": len(DATOS_T),
                    "nivel_riesgo": nivel_riesgo,
                    "variable_riesgo": variable_principal,
                    "anomalia_fisica": anomalia_limite_fisico,
                    "anomalia_ml_retenida": alarma_ia_retenida,
                },
                
            )
            socketio.sleep(0.1)

            # -----------------------------------------------------
            # ATENCIÓN A LAS ÓRDENES DE VOZ (NLP ACCIONES)
            # -----------------------------------------------------
            if intencion_detectada:
                accion = intencion_detectada
                intencion_detectada = None

                if not AURA_ACTIVA and accion != "DESPERTAR":
                    continue

                if accion == "DESPERTAR":
                    AURA_ACTIVA = True
                    hablar(
                        "Hola, he despertado. Módulo de análisis semántico activo. ¿Qué orden deseas procesar?"
                    )

                
                elif AURA_ACTIVA:

                    if accion == "DORMIR":
                        hablar(
                        "Entendido, apagando funciones de escucha activa."
                    )
                        AURA_ACTIVA = False

                    elif accion == "START_BANDA":
                        byte_m = plc.mb_read(0, 1)
                        set_bool(byte_m, 0, 1, True)
                        plc.mb_write(0, 1, byte_m)
                        time.sleep(0.5)
                        byte_m = plc.mb_read(0, 1)
                        set_bool(byte_m, 0, 1, False)
                        plc.mb_write(0, 1, byte_m)
                        if AURA_ACTIVA:
                            hablar("Poniendo la banda transportadora en marcha.")

                    elif accion == "STOP_BANDA":
                        byte_m = plc.mb_read(0, 1)
                        set_bool(byte_m, 0, 2, True)
                        plc.mb_write(0, 1, byte_m)
                        time.sleep(0.5)
                        byte_m = plc.mb_read(0, 1)
                        set_bool(byte_m, 0, 2, False)
                        plc.mb_write(0, 1, byte_m)
                        if AURA_ACTIVA:
                            hablar(
                                "Deteniendo la línea de producción de inmediato."
                            )


                    elif accion == "VER_TEMP":
                        hablar(
                            f"El sensor registra una temperatura de {temperatura_c:.1f} grados centígrados."
                        )
                    elif accion == "VER_PRESION":
                        hablar(
                            f"La presión medida en el sistema es de {presion_psi:.1f} libras por pulgada cuadrada."
                        )
                    elif accion == "VER_CORRIENTE":
                        hablar(
                            f"La lectura de corriente actual corresponde a {corriente_amp:.1f} amperios."
                        )
                    elif accion == "VER_VIDA_INICIO":
                        v = calcular_vida_util_restante(pulsos_inicio)
                        hablar(
                            f"El análisis probabilístico proyecta {v:.1f} años de vida útil para el botón de arranque."
                        )
                    elif accion == "VER_VIDA_PARO":
                        v = calcular_vida_util_restante(pulsos_paro)
                        hablar(
                            f"Al pulsador de parada le quedan aproximadamente {v:.1f} años de ciclo operativo."
                        )
                    elif accion == "VER_VIDA_MOTOR":
                        v = vida_util_motor(arranques_motor)
                        hablar(
                            f"La estimación predictiva sitúa la vida del motor en {v:.1f} años."
                        )
                    elif accion == "VER_VIDA_VALVULA":
                        v = vida_util_electrovalvula(contador_electrovalvula)
                        hablar(
                            f"La vida operativa restante de la electroválvula es de {v:.1f} años."
                        )
                    elif accion == "VER_VIDA_EMERGENCIA":
                        v = vida_util_paro_emergencia(pulsos_paro_emergencia)
                        hablar(
                            f"Al hongo de paro de emergencia le restan {v:.1f} años de operatividad certificada."
                        )
                    elif accion == "VER_CONTEOS":
                        hablar(
                            f"Reporte de telemetría: registrados {pulsos_inicio} arranques y {pulsos_paro} de parada."
                        )
                    elif accion == "PRESENTACION":
                        hablar(
                            "Soy Aura, una inteligencia artificial para el control predictivo y procesamiento del lenguaje natural."
                        )
                    elif accion == "VER_VIDA_TODOS":
                        v_i = calcular_vida_util_restante(pulsos_inicio)
                        v_p = calcular_vida_util_restante(pulsos_paro)
                        v_m = vida_util_motor(arranques_motor)
                        v_v = vida_util_electrovalvula(contador_electrovalvula)
                        v_e = vida_util_paro_emergencia(
                            pulsos_paro_emergencia
                        )
                        hablar(
                            f"Diagnóstico predictivo: inicio {v_i:.1f} años, paro {v_p:.1f} años, motor {v_m:.1f} años, electroválvula {v_v:.1f} años y emergencia {v_e:.1f} años."
                        )

            time.sleep(0.2)

    except Exception as e:
        print(f"❌ Error en el lazo S7: {e}")
        socketio.emit("estado_plc", {"conectado": False, "error": str(e)})
    finally:
        if plc.get_connected():
            plc.disconnect()


# ---------------------------------------------------------
# PUNTO DE ENTRADA
# ---------------------------------------------------------
if __name__ == "__main__":
    print("🌐 Servidor AURA listo en http://localhost:5000")
    
    # Iniciar los procesos en segundo plano usando el Gestor de SocketIO
    socketio.start_background_task(reconocer_voz_bucle)
    socketio.start_background_task(lazo_control_industrial)

    socketio.run(app, host="0.0.0.0", port=5000)