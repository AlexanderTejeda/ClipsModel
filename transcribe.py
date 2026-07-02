import os
import json
import math
import subprocess
import statistics
from typing import Any
import torch
from faster_whisper import WhisperModel
from pydub import AudioSegment
from colorama import Fore, init

init(autoreset=True)

VIDEO_INPUT   = "gameplay.mp4"
OUTPUT_FOLDER = "output"

MODEL_SIZE   = "large-v3"
DEVICE       = "cuda"
COMPUTE_TYPE = "float16"

SRT_OUTPUT          = os.path.join(OUTPUT_FOLDER, "transcript.srt")
TRANSCRIPT_JSON     = os.path.join(OUTPUT_FOLDER, "transcript.json")
ENERGY_MAP_JSON     = os.path.join(OUTPUT_FOLDER, "energy_map.json")

WHISPER_INITIAL_PROMPT = (
    # Contexto — calibra idioma, acento y registro
    "Gameplay en español latino mexicano, canal dexlexdt. Mezcla español e inglés mid-sentence. "
    "Groserías frecuentes. Frases incompletas intencionales. Código mixto normal. "

    # Juegos — nombres propios que Whisper destruye fonéticamente
    "Juegos: Resident Evil, Resident Evil 1 Remake, Resident Evil 2 Remake, Resident Evil 9 Requiem, "
    "Call of Duty, World at War, Black Ops, Modern Warfare, Warzone, "
    "Nacht der Untoten, Treyarch, Activision, Infinity Ward, Capcom, "
    "Minecraft, SMITE, Dispatch 2025, Poppy Playtime, Elden Ring, "
    "The Stanley Parable, ABZÛ, Alien Isolation, DD Tech, Gamecube. "

    # Personajes y entidades
    "Personajes: Wesker, Jill, Rebecca, Christopher, Brad, Lisa Trevor, Tyrant, "
    "Marcus, Billy, Umbrella, equipo Bravo, mansión Spencer, Proyecto 1006, Big Subject, Poppy. "

    # Términos gaming
    "Términos: easter egg, power-ups, lore, DLC, glitch, tryhard, bugear, craftear, "
    "spawn, headshot, horda, loop, skin, loot box, RNG, crowd control, escripteado, "
    "platinar, platinado, survival horror, banear, staff, merch, puzzle, "
    "jungler, support, carry, mage, warrior, guardian. "

    # Correcciones fonéticas — transcripción incorrecta → correcta
    "Nacht der Untoten, no nacho de tote ni natch undertodden. "
    "Treyarch, no trayarch. "
    "Resident Evil, no recien evil ni recien nivel ni recien igual. "
    "World at War, no war at war. "
    "power-ups, no power points. "
    "mi IQ, no miku. "
    "animal, no anima. "
    "puerca, no porca. "
    "banda, no panda. "
    "Jorobado de Notre Dame, no probado de Notre Dame. "
    "Just Chatting, no jus chatira. "
    "was a mistake, no guasa mistake. "
    "is a mystery, no guasa misterio. "
    "buenardo, no buen ardo. "
    "ABZÛ, no apps ni el lapso. "
    "banear, no navarear. "
    "DD Tech, no diditech. "
    "GOAT, no got. "

    # Frases firma — calibran acento, ritmo y vocabulario del creador
    "El creador dice: amigo, wey, loco, vale, bueno, a ver, cabrón, no mames, pinche, no padre, chavos, "
    "qué carajos, Dios santo, What the fuck, no puede ser posible, dios mío que frustrante loco, "
    "nos la pasamos por el forro de los huevos, me lo saqué del orto, ese número me lo saqué del orto, "
    "soy literalmente Flash, soy un animal, soy un imbécil, soy un hijo de perra, un estúpido hecho y derecho, "
    "chingue su madre, chingue en la su madre, que caca la neta, esto es una basura, una mamada, "
    "culeros, vaya pinchanaca, weísimo, valió pito, es una putísima mierda, "
    "me está dando ansiedad, no entiendo una pija, cierre el orto, me castró, "
    "atén a la banda, córenle, se la peló, muchas gracias papi, ay ayúdenme mierdas, no señor, "
    "está un poquito complicado, no me la quiero jugar, ah hice lo que pude, "
    "es meh, no lo compraría, saborcito, escripteado, del orto, pon tú, "
    "facilito pa, chocalas, un besote y bye bye, llego Santa Claus banda, te mamaste, "
    "vas a sentir la ira de nuestro señor Jesucristo, suéltame puerca, estoy hasta el pito, "
    "mi IQ es superior, puro cine, buenardo, GOAT, dificultad orgánica, dificultad inorgánica, "
    "maldito Jorobado de Notre Dame, hermano paradigmático, Werevertumorro, "
    "was a mistake, is a mystery, trolio, lo voy a dropear, me ganó el videojuego, "
    "tucson, me van a banear, cambio de sexo de golpe, ponte pilas joto, "
    "la perra cámara wey, feliz juagolin, deja me acabo mi cerealito. "
)


AUDIO_MAP_RESOLUTION = 2
ENERGY_WINDOW_MS     = 300

def run_quiet(cmd: str) -> None:
    subprocess.run(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def seconds_to_srt_time(seconds: float) -> str:
    h  = int(seconds // 3600)
    m  = int((seconds % 3600) // 60)
    s  = int(seconds % 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    if ms >= 1000:
        ms = 999
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

def extract_audio(video_path: str, audio_path: str = "temp_audio.wav") -> str:
    if os.path.exists(audio_path):
        os.remove(audio_path)
    run_quiet(
        f'ffmpeg -i "{video_path}" -vn -acodec pcm_s16le '
        f'-ar 16000 -ac 1 "{audio_path}" -y'
    )
    return audio_path


def build_audio_energy_map(audio_path: str) -> dict[float, str]:
    print(Fore.CYAN + "\n[AUDIO] Generando mapa de energía...")
    try:
        audio = AudioSegment.from_wav(audio_path)
    except Exception as exc:
        print(Fore.RED + f"  Error al leer audio: {exc}")
        return {}

    raw: list[tuple[float, float]] = []
    for ms in range(0, len(audio), ENERGY_WINDOW_MS):
        chunk = audio[ms: ms + ENERGY_WINDOW_MS]
        if len(chunk) < ENERGY_WINDOW_MS // 2:
            continue
        db = chunk.dBFS if chunk.dBFS > -90 else -90.0
        raw.append((ms / 1000.0, db))

    if not raw:
        return {}

    values   = [db for _, db in raw]
    mean_db  = statistics.mean(values)
    std_db   = statistics.stdev(values) if len(values) > 1 else 4.0
    high_thr = mean_db + std_db
    mid_thr  = mean_db

    energy_map: dict[float, str] = {}
    for t_start in range(0, math.ceil(len(audio) / 1000), AUDIO_MAP_RESOLUTION):
        t_end  = t_start + AUDIO_MAP_RESOLUTION
        window = [db for t, db in raw if t_start <= t < t_end]
        if not window:
            continue
        peak = max(window)
        if peak >= high_thr:
            label = "ALTO"
        elif peak >= mid_thr:
            label = "MEDIO"
        else:
            label = "BAJO"
        energy_map[float(t_start)] = label

    high_count = sum(1 for v in energy_map.values() if v == "ALTO")
    print(Fore.CYAN + f"  Mapa generado: {len(energy_map)} puntos | "
          f"media={mean_db:.1f}dB | σ={std_db:.1f} | picos ALTO={high_count}")
    return energy_map

def transcribe_video(video_path: str, model: WhisperModel) -> list[dict[str, Any]]:
    print(Fore.YELLOW + f"\n[WHISPER] Transcribiendo con modelo '{MODEL_SIZE}' en {DEVICE}...")
    segments, info = model.transcribe(
        video_path,
        beam_size=5,
        word_timestamps=False,
        language="es",
        initial_prompt=WHISPER_INITIAL_PROMPT,
        vad_filter=True,
        vad_parameters={
            "min_silence_duration_ms": 500,
            "speech_pad_ms": 100,
        },
    )

    transcript: list[dict[str, Any]] = []
    try:
        raw_segments = list(segments)
        print(Fore.YELLOW + f"  Generador materializado: {len(raw_segments)} segmentos raw")
        for segment in raw_segments:
            text = segment.text.strip()
            if not text:
                continue
            transcript.append({
                "start": round(segment.start, 2),
                "end":   round(segment.end, 2),
                "text":  text,
            })
    except Exception as e:
        print(Fore.RED + f"  [WHISPER] Error: {type(e).__name__}: {e}")
        torch.cuda.empty_cache()
        if not transcript:
            raise
        print(Fore.YELLOW + f"  Continuando con {len(transcript)} segmentos recuperados...")

    print(Fore.YELLOW + f"  {len(transcript)} segmentos | duración: {info.duration:.0f}s | idioma: {info.language}")

    return transcript

def export_srt(transcript: list[dict[str, Any]], path: str) -> None:
    blocks = []
    for i, seg in enumerate(transcript, start=1):
        t_in  = seconds_to_srt_time(seg["start"])
        t_out = seconds_to_srt_time(seg["end"])
        blocks.append(f"{i}\n{t_in} --> {t_out}\n{seg['text']}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(blocks) + "\n")
    print(Fore.YELLOW + f"  SRT exportado: {path}  ({len(transcript)} líneas)")


def export_transcript_json(transcript: list[dict[str, Any]], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(transcript, f, ensure_ascii=False, indent=2)
    print(Fore.YELLOW + f"  Transcript JSON exportado: {path}")


def export_energy_map(energy_map: dict[float, str], path: str) -> None:
    serializable = {str(k): v for k, v in energy_map.items()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)
    print(Fore.CYAN + f"  Mapa de energía exportado: {path}")

def main() -> None:
    print(Fore.CYAN + """
==========================================================
  DEXLEXDT TRANSCRIBER — PASO 1 DE 2
  Whisper large-v3 + Mapa de energía
==========================================================""")

    if not os.path.exists(VIDEO_INPUT):
        print(Fore.RED + f"ERROR: no se encontró '{VIDEO_INPUT}'")
        return

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    temp_wav = extract_audio(VIDEO_INPUT)

    try:
        print(Fore.YELLOW + "  [WHISPER] Cargando modelo...")
        whisper_model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
        print(Fore.YELLOW + "  [WHISPER] Modelo cargado")

        transcript = transcribe_video(VIDEO_INPUT, whisper_model)
        if not transcript:
            print(Fore.RED + "Transcripción vacía — verifica el audio del video.")
            return

        print(Fore.CYAN + "  [WHISPER] Transcripción completa, continuando...")

        energy_map = build_audio_energy_map(temp_wav)

        export_srt(transcript, SRT_OUTPUT)
        export_transcript_json(transcript, TRANSCRIPT_JSON)
        export_energy_map(energy_map, ENERGY_MAP_JSON)

        print(Fore.GREEN + f"""
==========================================================
  PASO 1 COMPLETADO
  Archivos listos en: {OUTPUT_FOLDER}/
    - transcript.srt
    - transcript.json
    - energy_map.json

  Ahora ejecuta: python main.py
==========================================================""")

    finally:
        if os.path.exists(temp_wav):
            os.remove(temp_wav)


if __name__ == "__main__":
    main()