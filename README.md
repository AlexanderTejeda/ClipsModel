# 🎬 ClipsModel

Sistema automatizado de **clipping con IA** que analiza videos largos (gameplays, directos, análisis) y detecta, valida y exporta los mejores momentos como clips verticales listos para **TikTok, YouTube Shorts y Reels** — reduciendo el tiempo de edición manual en un ~70%.

Todo corre **100% local**: transcripción con Whisper y análisis con un LLM vía Ollama. Sin APIs de pago.

## 🧠 Cómo funciona

El pipeline tiene 2 pasos:

### Paso 1 — `transcribe.py`
1. Extrae el audio del video con ffmpeg.
2. Transcribe con **faster-whisper (large-v3, CUDA)**, usando un *initial prompt* calibrado con el vocabulario, slang y nombres propios del creador para minimizar errores fonéticos.
3. Genera un **mapa de energía de audio** (picos ALTO/MEDIO/BAJO por ventana de tiempo) que sirve como señal secundaria de momentos intensos.

### Paso 2 — `main.py`
1. **Descubrimiento:** un LLM local (**qwen2.5:7b** vía Ollama) recorre la transcripción por bloques y propone candidatos a clip, guiado por el **perfil del creador** (`creator_profile.json`): tono, patrones de humor, frases típicas, temas fuertes y antipatrones.
2. **Fusión:** candidatos solapados se combinan (merge por gap e IoU).
3. **Juez editorial:** un segundo pase del LLM evalúa cada candidato con criterios de retención — hook en los primeros segundos, remate claro, funciona sin contexto, potencial de debate — y ajusta los cortes.
4. **Selección diversa:** se eligen los mejores clips evitando duplicados temáticos.
5. **Exportación:** ffmpeg corta los clips (H.264 + AAC, faststart) y genera miniaturas, junto con un reporte JSON con scores y razones.

## ⚙️ Uso

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Descargar ffmpeg y ffprobe (https://ffmpeg.org) y colocarlos en la raíz del proyecto
#    (o tenerlos en el PATH)

# 3. Tener Ollama corriendo con el modelo
ollama pull qwen2.5:7b

# 4. Colocar el video como gameplay.mp4 y ajustar VIDEO_TYPE en main.py
#    ("analisis" | "gameplay" | "directo")

python transcribe.py   # Paso 1: transcripción + mapa de energía
python main.py         # Paso 2: detección, juez y exportación
```

Los clips, miniaturas y el reporte quedan en `output/`.

## 🧩 Personalización

`creator_profile.json` define la identidad del canal: nicho, estilo, frases características, patrones de humor, temas de mayor engagement y antipatrones. El sistema usa este perfil en cada prompt, por lo que puede adaptarse a **cualquier creador** editando ese archivo — sin tocar el código.

## 🛠️ Stack

Python · faster-whisper (CUDA) · Ollama (qwen2.5:7b) · ffmpeg · pydub

---

Hecho por [Alexander Delgado Tejeda](https://github.com/AlexanderTejeda) para el canal [alexdtejeda](https://www.youtube.com/@alexdtejeda).
