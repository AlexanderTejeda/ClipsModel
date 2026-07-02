import os
import re
import json
import math
import subprocess
from dataclasses import dataclass, asdict
from typing import Any
from colorama import Fore, init
import ollama

init(autoreset=True)

VIDEO_INPUT   = "gameplay.mp4"
OUTPUT_FOLDER = "output"
REPORT_FILE   = f"{OUTPUT_FOLDER}/clips_report.json"

TRANSCRIPT_JSON = os.path.join(OUTPUT_FOLDER, "transcript.json")
ENERGY_MAP_JSON = os.path.join(OUTPUT_FOLDER, "energy_map.json")

OLLAMA_MODEL = "qwen2.5:7b"

CREATOR_PROFILE_PATH = "creator_profile.json"

# Tipo de video — CAMBIAR ANTES DE CADA EJECUCIÓN
# "analisis"  → video con guion estructurado, opinión, lore, industria
# "gameplay"  → partida grabada, reacciones en tiempo real, comentario ligero
# "directo"   → stream en vivo, sin guion, más dead air, más caos espontáneo
VIDEO_TYPE = "directo"

TARGET_MIN_DURATION    = 10
TARGET_MAX_DURATION    = 60
TARGET_CENTER_DURATION = 20
HARD_MIN_DURATION      = 5
HARD_MAX_DURATION      = 65

PAD_BEFORE = 2
PAD_AFTER  = 2

MIN_LLM_SCORE   = 6
MIN_FINAL_SCORE = 6.0

CHUNK_SIZE_SEC    = 210
CHUNK_OVERLAP_SEC = 30

AUDIO_MAP_RESOLUTION    = 2
MAX_CANDIDATES_TO_JUDGE = 18
MAX_EXPORT_CLIPS        = 8
MERGE_GAP_SEC           = 2.5
ENERGY_WINDOW_MS        = 300

def load_transcript() -> list[dict]:
    if not os.path.exists(TRANSCRIPT_JSON):
        print(Fore.RED + f"  [ERROR] No se encontró {TRANSCRIPT_JSON}")
        print(Fore.RED + "  Ejecuta primero: python transcribe.py")
        return []
    with open(TRANSCRIPT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(Fore.YELLOW + f"  [TRANSCRIPT] Cargado: {len(data)} segmentos")
    return data


def load_energy_map() -> dict[float, str]:
    if not os.path.exists(ENERGY_MAP_JSON):
        print(Fore.YELLOW + f"  [AUDIO] No se encontró {ENERGY_MAP_JSON} — se usará mapa vacío")
        return {}
    with open(ENERGY_MAP_JSON, "r", encoding="utf-8") as f:
        raw = json.load(f)
    energy_map = {float(k): v for k, v in raw.items()}
    high_count = sum(1 for v in energy_map.values() if v == "ALTO")
    print(Fore.CYAN + f"  [AUDIO] Mapa cargado: {len(energy_map)} puntos | picos ALTO={high_count}")
    return energy_map


# ═══════════════════════════════════════════════════
#  PERFIL DEL CREADOR
# ═══════════════════════════════════════════════════

def load_creator_profile() -> dict:
    if not os.path.exists(CREATOR_PROFILE_PATH):
        print(Fore.YELLOW + f"  [PERFIL] No se encontró {CREATOR_PROFILE_PATH}")
        return {}
    with open(CREATOR_PROFILE_PATH, "r", encoding="utf-8") as f:
        profile = json.load(f)
    print(Fore.CYAN + f"  [PERFIL] Cargado: {profile.get('canal','?')} v{profile.get('version','?')}")
    return profile


def profile_to_prompt_block(profile: dict) -> str:
    if not profile:
        return ""
    lines = []

    if profile.get("nicho"):
        lines.append(f"NICHO: {profile['nicho']}")

    estilo = profile.get("tono_y_estilo", {})
    if estilo.get("caracteristicas"):
        lines.append("ESTILO DEL CREADOR:")
        for c in estilo["caracteristicas"]:
            lines.append(f"  - {c}")

    frases = profile.get("frases_tipicas", [])
    if frases:
        lines.append(f"FRASES CARACTERÍSTICAS: {', '.join(repr(f) for f in frases[:12])}")

    humor = profile.get("humor", {})
    if humor.get("patrones"):
        lines.append("PATRONES DE HUMOR:")
        for p in humor["patrones"]:
            lines.append(f"  - {p}")

    ejemplos = humor.get("ejemplos_reales", [])
    if ejemplos:
        lines.append("EJEMPLOS REALES DE CLIPS QUE FUNCIONAN:")
        for e in ejemplos:
            lines.append(f'  → "{e.get("transcripcion","")[:90]}"')
            lines.append(f'     {e.get("por_que_funciona","")}')

    temas = profile.get("temas_fuertes", [])
    if temas:
        lines.append("TEMAS QUE GENERAN MAYOR ENGAGEMENT: " + " | ".join(temas[:7]))

    anti = profile.get("antipatrones", [])
    if anti:
        lines.append("ESTO NO ES UN CLIP (antipatrones):")
        for a in anti:
            lines.append(f"  ✗ {a}")

    notas = profile.get("notas_transcripcion", {})
    if notas.get("nota"):
        lines.append(f"NOTA TRANSCRIPCIÓN: {notas['nota']}")

    return "\n".join(lines)


def video_type_block(profile: dict, video_type: str) -> str:
    tipos = profile.get("tipos_de_video", {})
    tipo  = tipos.get(video_type)

    if not tipo:
        return f"TIPO DE VIDEO: {video_type}"

    lines = [f"── TIPO DE VIDEO ACTUAL: {tipo.get('nombre', video_type).upper()} ──"]

    if tipo.get("descripcion"):
        lines.append(f"  {tipo['descripcion']}")

    if tipo.get("buscar"):
        lines.append("  PRIORIZA ESTOS MOMENTOS:")
        for b in tipo["buscar"]:
            lines.append(f"    + {b}")

    if tipo.get("ignorar"):
        lines.append("  NO ES UN CLIP EN ESTE TIPO DE VIDEO:")
        for ig in tipo["ignorar"]:
            lines.append(f"    - {ig}")

    if tipo.get("nota_razon"):
        lines.append(f"  AL ESCRIBIR EL REASON: {tipo['nota_razon']}")

    return "\n".join(lines)


# ═══════════════════════════════════════════════════
#  DATACLASS
# ═══════════════════════════════════════════════════

@dataclass
class ClipCandidate:
    start: float
    end: float
    score: float = 0.0
    reason: str = ""
    source: str = "llm"
    confidence: float = 0.0
    audio_peak_db: float = -90.0
    hook_strength: int = 0
    payoff_strength: int = 0
    dead_air_risk: int = 0
    emotion: str = ""
    retention_potential: int = 0
    debate_potential: int = 0
    needs_trimming: bool = False
    exported: bool = False
    filename: str = ""

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["duration"] = round(self.duration, 2)
        return data


# ═══════════════════════════════════════════════════
#  UTILS
# ═══════════════════════════════════════════════════

def run_quiet(cmd: str) -> None:
    subprocess.run(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def safe_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except Exception:
        return default


def safe_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except Exception:
        return default


def extract_json_array(text: str) -> list[Any]:
    start = text.find("[")
    end   = text.rfind("]")
    if start == -1 or end <= start:
        return []
    try:
        data = json.loads(text[start:end + 1])
        return data if isinstance(data, list) else []
    except Exception:
        return []


def extract_json_object(text: str) -> dict[str, Any]:
    start = text.find("{")
    end   = text.rfind("}")
    if start == -1 or end <= start:
        return {}
    try:
        data = json.loads(text[start:end + 1])
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def duration_quality(duration: float) -> float:
    return 1.0 if HARD_MIN_DURATION <= duration <= HARD_MAX_DURATION else 0.0


def fit_window(start: float, end: float, total_duration: float) -> tuple[float, float]:
    total_duration = max(total_duration, 1.0)
    start = clamp(start, 0.0, total_duration)
    end   = clamp(end,   0.0, total_duration)

    if end <= start:
        end = min(total_duration, start + TARGET_MIN_DURATION)

    duration = end - start
    if duration < TARGET_MIN_DURATION:
        grow  = TARGET_MIN_DURATION - duration
        start = max(0.0, start - grow * 0.25)
        end   = min(total_duration, end + grow * 0.75)

    if end - start > HARD_MAX_DURATION:
        start = max(0.0, end - HARD_MAX_DURATION)

    if end - start < HARD_MIN_DURATION:
        end = min(total_duration, start + HARD_MIN_DURATION)

    return round(start, 2), round(end, 2)


# ═══════════════════════════════════════════════════
#  AUDIO — solo contexto, sin generación
# ═══════════════════════════════════════════════════

def energy_map_to_context(energy_map: dict[float, str], chunk_start: float, chunk_end: float) -> str:
    lines = [
        f"  {t:.0f}s → energía {level}"
        for t, level in sorted(energy_map.items())
        if chunk_start <= t < chunk_end and level in ("ALTO", "MEDIO")
    ]
    return "\n".join(lines) if lines else "  (sin picos de energía relevantes en este bloque)"


# ═══════════════════════════════════════════════════
#  PROMPTS
# ═══════════════════════════════════════════════════

def build_discovery_prompt(context_text: str, audio_context: str, profile_block: str, type_block: str) -> str:
    return f"""
Eres un estratega experto en clips de alto impacto para TikTok, YouTube Shorts y Reels.
Tu tarea es detectar MOMENTOS DE ALTA INTENSIDAD EMOCIONAL del creador dexlexdt.
Responde SIEMPRE en español.

OBJETIVO:
No buscas resúmenes ni información útil.
Buscas momentos que provoquen una REACCIÓN FUERTE en quien lo vea.

── PERFIL DEL CREADOR ──────────────────────────────
{profile_block}
────────────────────────────────────────────────────

{type_block}

TIPOS DE MOMENTOS QUE DEBES DETECTAR:
1. Humor fuerte (sarcasmo, ironía, exageración)
2. Rage o frustración auténtica sobre lore, diseño o la industria
3. Sorpresa real o reacción inesperada
4. Opinión polémica o veredicto sin filtro ("no lo compren", "es meh")
5. Análisis brillante resumido en una frase potente
6. Cambio de opinión en tiempo real
7. Momento incómodo pero auténtico
8. Frase que pueda usarse como título o caption
9. Rotura de la cuarta pared
10. Micro-historia con setup y remate (máx 40s)
11. Emoción genuina (decepción, ilusión, hype)
12. Comparación absurda o analogía creativa
13. Predicción fuerte sobre la industria
14. Declaración contundente sobre una compañía o juego

REGLA PRINCIPAL:
El clip debe contener una idea clara y autocontenida.
Debe funcionar aunque el espectador no haya visto nada previo.

USO DEL MAPA DE ENERGÍA:
Señal secundaria — el contenido manda.
- Pico alto + emoción clara = prioridad alta
- Emoción fuerte + energía baja = válido igualmente
- Energía alta sin contenido potente = ignóralo

MAPA DE ENERGÍA:
{audio_context}

TRANSCRIPCIÓN:
{context_text}

DURACIÓN IDEAL: 10 a 60 segundos. Prioriza 12-40s si el impacto es fuerte.

FORMATO DE SALIDA:
Devuelve únicamente un JSON array válido. Sin markdown. Sin texto adicional.

[
  {{
    "start": float,
    "end": float,
    "score": int,
    "confidence": float,
    "emotion_type": "humor | rage | sorpresa | análisis | polémica | hype | decepción | reflexión | predicción | otro",
    "hook_strength": int,
    "reason": "Explicación breve en español del detonante emocional del clip"
  }}
]
"""


def build_judge_prompt(
    candidate: ClipCandidate,
    context_text: str,
    audio_context: str,
    profile_block: str,
    type_block: str,
) -> str:
    return f"""
Eres el DIRECTOR EDITORIAL del canal dexlexdt.
Decides si este clip debe publicarse o descartarse. No eres complaciente.
Responde SIEMPRE en español.

OBJETIVO:
No buscamos clips "correctos". Buscamos clips que provoquen emoción, reacción o conversación.

── PERFIL DEL CREADOR ──────────────────────────────
{profile_block}
────────────────────────────────────────────────────

{type_block}

CRITERIOS OBLIGATORIOS:
1. ¿Funciona sin contexto previo?
2. ¿Engancha en los primeros 2-3 segundos?
3. ¿Tiene un remate claro?
4. ¿Genera al menos una emoción fuerte (risa, indignación, hype)?
5. ¿Puede generar comentarios o debate?
6. ¿Tiene una frase reutilizable como caption?
7. ¿Se siente dinámico o plano?
8. ¿Empieza demasiado tarde? ¿Termina antes del remate real?

DEAD AIR: Solo es riesgo si hay más de 8 segundos sin valor emocional o narrativo.
Las pausas cortas y vacilaciones son el ritmo del creador — NO cuentan.

CANDIDATO:
- inicio: {candidate.start}s  |  fin: {candidate.end}s  |  duración: {candidate.duration:.1f}s
- razón previa: {candidate.reason}

MAPA DE ENERGÍA EN ESTE RANGO:
{audio_context}

TRANSCRIPCIÓN LOCAL:
{context_text}

REGLA DE DECISIÓN:
- score >= 7 → Publicable
- score == 6 → Publicable si se optimiza el corte
- score < 6  → Descartar (keep: false)

Devuelve SOLO JSON object. Sin markdown. Sin texto extra.

{{
  "keep": true,
  "score": int,
  "confidence": float,
  "hook_strength": int,
  "payoff_strength": int,
  "retention_potential": int,
  "debate_potential": int,
  "dead_air_risk": int,
  "needs_trimming": bool,
  "suggested_start": float,
  "suggested_end": float,
  "emotion_detected": "humor | rage | sorpresa | análisis | polémica | hype | decepción | reflexión | predicción | otro",
  "reason": "Explicación clara en español del por qué debe o no publicarse"
}}
"""


# ═══════════════════════════════════════════════════
#  DETECCIÓN LLM
# ═══════════════════════════════════════════════════

def detect_llm_candidates(
    transcript: list[dict[str, Any]],
    energy_map: dict[float, str],
    profile_block: str,
    type_block: str,
) -> list[ClipCandidate]:
    print(Fore.MAGENTA + f"\n[IA] Detectando candidatos con {OLLAMA_MODEL}...")

    if not transcript:
        return []

    total_duration = transcript[-1]["end"]
    step           = max(1, CHUNK_SIZE_SEC - CHUNK_OVERLAP_SEC)
    chunk_starts   = list(range(0, math.ceil(total_duration), step))
    llm_candidates: list[ClipCandidate] = []

    for idx, chunk_start in enumerate(chunk_starts, start=1):
        chunk_end = chunk_start + CHUNK_SIZE_SEC
        block     = [s for s in transcript if chunk_start <= s["start"] < chunk_end]
        if not block:
            continue

        context_text  = "\n".join(f"[{s['start']:.1f}s - {s['end']:.1f}s] {s['text']}" for s in block)
        audio_context = energy_map_to_context(energy_map, chunk_start, chunk_end)

        print(Fore.BLUE + f"  Bloque {idx}/{len(chunk_starts)} ({chunk_start}s-{chunk_end}s) | {len(block)} segmentos")

        try:
            response = ollama.chat(
                model=OLLAMA_MODEL,
                messages=[{"role": "user", "content": build_discovery_prompt(context_text, audio_context, profile_block, type_block)}],
                options={"temperature": 0.25},
            )
            items = extract_json_array(response["message"]["content"].strip())

            for item in items:
                start = safe_float(item.get("start"), -1)
                end   = safe_float(item.get("end"),   -1)
                if start < 0 or end <= start:
                    continue
                score = safe_float(item.get("score"), 0.0)
                if score < (MIN_LLM_SCORE - 1):
                    continue

                start, end = fit_window(start - PAD_BEFORE, end + PAD_AFTER, total_duration)
                llm_candidates.append(ClipCandidate(
                    start      = start,
                    end        = end,
                    score      = round(score, 2),
                    reason     = str(item.get("reason", "Momento destacado")),
                    source     = "llm",
                    confidence = clamp(safe_float(item.get("confidence"), 0.55), 0.0, 1.0),
                    emotion    = str(item.get("emotion_type", "otro")),
                ))
                print(Fore.GREEN + f"    ✓ score={score} | {start:.1f}s-{end:.1f}s | {str(item.get('reason',''))[:70]}")

        except Exception as exc:
            print(Fore.RED + f"    Error en bloque {idx}: {exc}")

    llm_candidates = merge_candidates(llm_candidates, merge_gap=1.5)
    print(Fore.MAGENTA + f"  IA encontró: {len(llm_candidates)} candidatos")
    return llm_candidates


# ═══════════════════════════════════════════════════
#  MERGE
# ═══════════════════════════════════════════════════

def overlap_seconds(a: ClipCandidate, b: ClipCandidate) -> float:
    return max(0.0, min(a.end, b.end) - max(a.start, b.start))


def iou(a: ClipCandidate, b: ClipCandidate) -> float:
    inter = overlap_seconds(a, b)
    if inter <= 0:
        return 0.0
    union = a.duration + b.duration - inter
    return inter / union if union > 0 else 0.0


def merge_candidates(candidates: list[ClipCandidate], merge_gap: float) -> list[ClipCandidate]:
    if not candidates:
        return []
    candidates = sorted(candidates, key=lambda c: c.start)
    merged = [candidates[0]]
    for current in candidates[1:]:
        prev = merged[-1]
        if current.start - prev.end <= merge_gap or iou(prev, current) >= 0.30:
            best = prev if prev.score >= current.score else current
            merged[-1] = ClipCandidate(
                start         = min(prev.start, current.start),
                end           = max(prev.end,   current.end),
                score         = max(prev.score, current.score),
                reason        = best.reason,
                source        = prev.source if prev.source == current.source else "hybrid",
                confidence    = max(prev.confidence, current.confidence),
                audio_peak_db = max(prev.audio_peak_db, current.audio_peak_db),
            )
        else:
            merged.append(current)
    return merged


# ═══════════════════════════════════════════════════
#  JUEZ FINAL
# ═══════════════════════════════════════════════════

def preliminary_rank_score(candidate: ClipCandidate) -> float:
    return (
        candidate.score * 0.55
        + duration_quality(candidate.duration) * 2.5
        + candidate.confidence * 1.8
        + (0.5 if candidate.source == "hybrid" else 0.0)
    )


def build_local_context(transcript: list[dict[str, Any]], start: float, end: float, margin: float = 8.0) -> str:
    left  = max(0.0, start - margin)
    right = end + margin
    block = [s for s in transcript if s["end"] >= left and s["start"] <= right]
    return "\n".join(f"[{s['start']:.1f}s - {s['end']:.1f}s] {s['text']}" for s in block)


def judge_candidates(
    candidates: list[ClipCandidate],
    transcript: list[dict[str, Any]],
    energy_map: dict[float, str],
    profile_block: str,
    type_block: str,
) -> list[ClipCandidate]:
    print(Fore.CYAN + "\n[FILTRO] Validando calidad final de candidatos...")

    if not candidates:
        return []

    total_duration = transcript[-1]["end"] if transcript else 0.0
    ranked  = sorted(candidates, key=preliminary_rank_score, reverse=True)[:MAX_CANDIDATES_TO_JUDGE]
    approved: list[ClipCandidate] = []

    for idx, candidate in enumerate(ranked, start=1):
        context_text  = build_local_context(transcript, candidate.start, candidate.end)
        audio_context = energy_map_to_context(energy_map, candidate.start, candidate.end)
        if not context_text:
            continue

        print(Fore.BLUE + f"  Revisando {idx}/{len(ranked)} | {candidate.start:.1f}s-{candidate.end:.1f}s | {candidate.reason[:60]}")

        try:
            prompt = build_judge_prompt(candidate, context_text, audio_context, profile_block, type_block)

            response = ollama.chat(
                model=OLLAMA_MODEL,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": 0.25},
            )
            raw    = response["message"]["content"].strip()
            result = extract_json_object(raw)

            if not result:
                print(Fore.YELLOW + f"    [JUEZ] Parse falló, reintentando...")
                response = ollama.chat(
                    model=OLLAMA_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    options={"temperature": 0.0},
                )
                result = extract_json_object(response["message"]["content"].strip())

            if not result:
                print(Fore.YELLOW + f"    Sin respuesta del juez tras reintento")
                continue

            keep        = bool(result.get("keep", False))
            judge_score = safe_float(result.get("score"), 0.0)

            if not keep or judge_score < MIN_LLM_SCORE:
                print(Fore.YELLOW + f"    ✗ Rechazado (keep={keep}, score={judge_score}) | {str(result.get('reason',''))[:70]}")
                continue

            s_start = safe_float(result.get("suggested_start"), candidate.start)
            s_end   = safe_float(result.get("suggested_end"),   candidate.end)
            start, end = fit_window(s_start, s_end, total_duration)

            adjusted = ClipCandidate(
                start               = start,
                end                 = end,
                score               = candidate.score,
                reason              = str(result.get("reason", candidate.reason)),
                source              = candidate.source,
                confidence          = clamp(safe_float(result.get("confidence"), candidate.confidence), 0.0, 1.0),
                audio_peak_db       = candidate.audio_peak_db,
                hook_strength       = int(clamp(safe_int(result.get("hook_strength"),      5), 1, 10)),
                payoff_strength     = int(clamp(safe_int(result.get("payoff_strength"),     5), 1, 10)),
                dead_air_risk       = int(clamp(safe_int(result.get("dead_air_risk"),       3), 1, 10)),
                retention_potential = int(clamp(safe_int(result.get("retention_potential"), 5), 1, 10)),
                debate_potential    = int(clamp(safe_int(result.get("debate_potential"),    5), 1, 10)),
                needs_trimming      = bool(result.get("needs_trimming", False)),
                emotion             = str(result.get("emotion_detected", candidate.emotion)),
            )

            final_score = (
                judge_score      * 0.66
                + adjusted.score * 0.16
                + (duration_quality(adjusted.duration) * 10.0) * 0.18
            )
            if adjusted.hook_strength   < 5: final_score -= 0.5
            if adjusted.payoff_strength < 5: final_score -= 0.5
            if adjusted.dead_air_risk  >= 9: final_score -= 0.8
            adjusted.score = round(final_score, 2)

            if adjusted.score >= MIN_FINAL_SCORE:
                approved.append(adjusted)
                print(Fore.GREEN + f"    ✓ Aprobado score={adjusted.score:.2f} | {adjusted.start:.1f}s-{adjusted.end:.1f}s")
                print(Fore.GREEN + f"      {adjusted.reason[:80]}")
            else:
                print(Fore.YELLOW + f"    ✗ Score insuficiente ({adjusted.score:.2f} < {MIN_FINAL_SCORE})")

        except Exception as exc:
            print(Fore.RED + f"    Error en juez: {exc}")

    return merge_candidates(approved, merge_gap=1.0)


# ═══════════════════════════════════════════════════
#  SELECCIÓN DIVERSA
# ═══════════════════════════════════════════════════

def normalize_reason(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-ZáéíóúñÁÉÍÓÚÑ]{4,}", text.lower()))


def reason_similarity(a: str, b: str) -> float:
    sa, sb = normalize_reason(a), normalize_reason(b)
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / union if union else 0.0


def select_diverse_top_clips(clips: list[ClipCandidate], limit: int) -> list[ClipCandidate]:
    ranked   = sorted(clips, key=lambda c: c.score, reverse=True)
    selected: list[ClipCandidate] = []
    for clip in ranked:
        keep = True
        for chosen in selected:
            if overlap_seconds(clip, chosen) > 8.0:
                keep = False; break
            mid_dist = abs((clip.start + clip.end) / 2.0 - (chosen.start + chosen.end) / 2.0)
            if mid_dist < 30 and reason_similarity(clip.reason, chosen.reason) > 0.72:
                keep = False; break
        if keep:
            selected.append(clip)
        if len(selected) >= limit:
            break
    return selected


# ═══════════════════════════════════════════════════
#  EXPORTACIÓN
# ═══════════════════════════════════════════════════

def extract_thumbnail(video_path: str, timestamp: float, output_path: str) -> None:
    run_quiet(f'ffmpeg -ss {timestamp} -i "{video_path}" -vframes 1 -q:v 2 "{output_path}" -y')


def export_clips(video_path: str, clips: list[ClipCandidate]) -> list[ClipCandidate]:
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    thumbs_folder = os.path.join(OUTPUT_FOLDER, "thumbs")
    os.makedirs(thumbs_folder, exist_ok=True)

    exported: list[ClipCandidate] = []
    print(Fore.CYAN + f"\n[EXPORT] Exportando {len(clips)} clips...")

    for idx, clip in enumerate(clips, start=1):
        start    = max(0.0, clip.start)
        duration = clip.duration

        if duration < HARD_MIN_DURATION:
            print(Fore.YELLOW + f"  [{idx}] Omitido — muy corto ({duration:.1f}s)")
            continue

        filename   = f"clip_{idx:02d}_score{int(round(clip.score))}.mp4"
        out_path   = os.path.join(OUTPUT_FOLDER, filename)
        thumb_path = os.path.join(thumbs_folder, filename.replace(".mp4", ".jpg"))

        print(Fore.WHITE + f"  [{idx}] score={clip.score:.2f} | {start:.1f}s → {start+duration:.1f}s ({duration:.1f}s)")
        print(Fore.BLUE  + f"      {clip.reason[:100]}")

        run_quiet(
            f'ffmpeg -ss {start} -i "{video_path}" -t {duration} '
            f'-c:v libx264 -crf 18 -preset fast -c:a aac -b:a 192k '
            f'-movflags +faststart -y "{out_path}"'
        )
        extract_thumbnail(video_path, start + duration * 0.30, thumb_path)

        clip.exported = True
        clip.filename = filename
        exported.append(clip)

    return exported


# ═══════════════════════════════════════════════════
#  REPORTE Y RESUMEN
# ═══════════════════════════════════════════════════

def save_report(clips: list[ClipCandidate]) -> None:
    data = {
        "canal":  "dexlexdt",
        "video":  VIDEO_INPUT,
        "config": {
            "target_duration": [TARGET_MIN_DURATION, TARGET_MAX_DURATION],
            "min_llm_score":   MIN_LLM_SCORE,
            "min_final_score": MIN_FINAL_SCORE,
            "model":           OLLAMA_MODEL,
            "profile":         CREATOR_PROFILE_PATH,
            "video_type":      VIDEO_TYPE,
        },
        "total_clips": len(clips),
        "clips": [c.to_dict() for c in clips],
    }
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def print_summary(clips: list[ClipCandidate]) -> None:
    print(Fore.GREEN + "\n" + "=" * 58)
    print(Fore.GREEN + "  DEXLEXDT CLIPPER v5.9 — PASO 2 DE 2")
    print(Fore.GREEN + "=" * 58)
    print(f"  Clips exportados : {len(clips)}")
    print(f"  Carpeta          : {OUTPUT_FOLDER}/")
    if clips:
        print(Fore.YELLOW + "\n  TOP CLIPS:")
        for i, c in enumerate(clips[:5], 1):
            print(f"    {i}. score={c.score:.2f} | {c.filename}")
            print(f"       {c.reason[:80]}")
    print(Fore.GREEN + "=" * 58 + "\n")


# ═══════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════

def main() -> None:
    print(Fore.CYAN + """
==========================================================
  DEXLEXDT CLIPPER v5.9 — PASO 2 DE 2
  (requiere haber ejecutado transcribe.py primero)
==========================================================""")

    if not os.path.exists(TRANSCRIPT_JSON):
        print(Fore.RED + f"ERROR: no se encontró '{TRANSCRIPT_JSON}'")
        print(Fore.RED + "  Ejecuta primero: python transcribe.py")
        return

    if not os.path.exists(VIDEO_INPUT):
        print(Fore.RED + f"ERROR: no se encontró '{VIDEO_INPUT}' (necesario para exportar clips)")
        return

    profile       = load_creator_profile()
    profile_block = profile_to_prompt_block(profile)
    type_block    = video_type_block(profile, VIDEO_TYPE)
    print(Fore.CYAN + f"  [TIPO]   Modo: {VIDEO_TYPE}")

    transcript = load_transcript()
    if not transcript:
        return

    energy_map = load_energy_map()

    candidates = detect_llm_candidates(transcript, energy_map, profile_block, type_block)
    if not candidates:
        print(Fore.YELLOW + "La IA no encontró candidatos. Prueba bajar MIN_LLM_SCORE.")
        return

    candidates = merge_candidates(candidates, merge_gap=MERGE_GAP_SEC)
    print(Fore.CYAN + f"\n[MERGE] {len(candidates)} candidatos tras fusión")

    final = judge_candidates(candidates, transcript, energy_map, profile_block, type_block)
    final = select_diverse_top_clips(final, MAX_EXPORT_CLIPS)

    if not final:
        print(Fore.YELLOW + f"Ningún candidato pasó el juez. Prueba bajar MIN_FINAL_SCORE (actual: {MIN_FINAL_SCORE})")
        return

    exported = export_clips(VIDEO_INPUT, final)
    save_report(exported)
    print_summary(exported)


if __name__ == "__main__":
    main()