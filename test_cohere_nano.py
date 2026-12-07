"""
Prueba rapida: Cohere Transcribe 2 Nano (local) contra Groq Whisper (nube).

No toca assistant.py. Graba del microfono (o usa un .wav), transcribe con los
dos y te muestra texto y tiempos lado a lado.

Instalacion (Python 3.11 o mas nuevo; el modelo aun no esta en una version
publicada de transformers, por eso se instala desde GitHub):

    pip install "transformers[torch,audio] @ git+https://github.com/huggingface/transformers" accelerate

Uso:
    python test_cohere_nano.py                 # graba 8 s del micro, en bucle
    python test_cohere_nano.py --segundos 15
    python test_cohere_nano.py --archivo nota.wav
    python test_cohere_nano.py --cpu           # forzar CPU aunque tengas GPU
    python test_cohere_nano.py --modo verbatim # deja muletillas ("este", "eh")
"""

import argparse
import os
import tempfile
import time
import wave

import requests
from dotenv import load_dotenv

MODEL_ID = "CohereLabs/cohere-transcribe-2.0-nano"
RATE = 16000

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_WHISPER_MODEL = os.getenv("WHISPER_MODEL", "whisper-large-v3-turbo")
MIC_INDEX = int(os.getenv("SELECTED_MICROPHONE_INDEX", "0"))


def grabar(segundos):
    import pyaudio

    pa = pyaudio.PyAudio()
    stream = pa.open(format=pyaudio.paInt16, channels=1, rate=RATE, input=True,
                     input_device_index=MIC_INDEX, frames_per_buffer=1024)
    print(f"\nGrabando {segundos} s... habla ahora.")
    frames = [stream.read(1024, exception_on_overflow=False)
              for _ in range(int(RATE / 1024 * segundos))]
    stream.stop_stream()
    stream.close()
    pa.terminate()

    ruta = os.path.join(tempfile.gettempdir(), "prueba_cohere.wav")
    with wave.open(ruta, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(RATE)
        wf.writeframes(b"".join(frames))
    return ruta


def cargar_nano(forzar_cpu):
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    usar_gpu = torch.cuda.is_available() and not forzar_cpu
    print(f"Cargando {MODEL_ID} en {'GPU' if usar_gpu else 'CPU'} "
          "(la primera vez descarga ~1 GB)...")
    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    if usar_gpu:
        model = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL_ID, device_map="auto")
    else:
        model = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    model.eval()
    print(f"Modelo listo en {time.perf_counter() - t0:.1f} s")
    return processor, model


def transcribir_nano(processor, model, ruta, idioma, modo):
    import torch

    t0 = time.perf_counter()
    inputs = processor.apply_transcription_request(
        ruta, language=idioma, transcript_mode=modo
    ).to(model.device, dtype=model.dtype)
    with torch.inference_mode():
        outputs = model.generate(**inputs)
    texto = processor.decode(outputs, skip_special_tokens=True,
                             audio_chunk_index=inputs["audio_chunk_index"])[0]
    return texto, time.perf_counter() - t0


def transcribir_groq(ruta, idioma):
    if not GROQ_API_KEY:
        return "(sin GROQ_API_KEY en .env)", 0.0
    t0 = time.perf_counter()
    with open(ruta, "rb") as f:
        r = requests.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
            files={"file": (os.path.basename(ruta), f, "audio/wav")},
            data={"model": GROQ_WHISPER_MODEL, "language": idioma},
        )
    dt = time.perf_counter() - t0
    if r.status_code != 200:
        return f"(error {r.status_code}: {r.text[:120]})", dt
    return r.json()["text"].strip(), dt


def comparar(processor, model, ruta, args):
    nano, t_nano = transcribir_nano(processor, model, ruta, args.idioma, args.modo)
    groq, t_groq = transcribir_groq(ruta, args.idioma)
    print("\n" + "=" * 60)
    print(f"Cohere Nano local  ({t_nano:.2f} s):\n  {nano}")
    print(f"\nGroq Whisper nube  ({t_groq:.2f} s):\n  {groq}")
    print("=" * 60)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archivo", help="usar un .wav en vez del microfono")
    p.add_argument("--segundos", type=int, default=8)
    p.add_argument("--idioma", default="es")
    p.add_argument("--modo", default="clean", choices=["clean", "verbatim"])
    p.add_argument("--cpu", action="store_true", help="forzar CPU")
    args = p.parse_args()

    processor, model = cargar_nano(args.cpu)

    if args.archivo:
        comparar(processor, model, args.archivo, args)
        return

    while True:
        if input("\nEnter para grabar, 'q' para salir: ").strip().lower() == "q":
            break
        comparar(processor, model, grabar(args.segundos), args)


if __name__ == "__main__":
    main()
