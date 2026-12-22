# app/audio/mic_stt.py
import sounddevice as sd
import numpy as np
import threading
import time
import logging
import os
from assemblyai.streaming.v3 import (
    BeginEvent,
    RealTimeError,
    RealTimeEvents,
    RealTimeParameters,
    RealTimeTranscriber,
    RealTimeTranscriberOptions,
    TerminationEvent,
    TurnEvent,
)
from app.shared.state import state

logger = logging.getLogger(__name__)

# ================= dedup state =================
_mic_recognizer = None
_mic_active = False
_on_mic_text_callback = None
_last_final_text = ""
_partial_buffer = ""
_last_partial_time = 0.0
_pending_partials = {}
_sentence_history = []
_last_processed_time = 0.0

# ================= AssemblyAI client =================
_aai_client = None
_stop_streaming = threading.Event()


def _create_aai_client():
    api_key = os.getenv("ASSEMBLYAI_API_KEY")
    if not api_key:
        raise ValueError("ASSEMBLYAI_API_KEY not set")

    client = RealTimeTranscriber(
        RealTimeTranscriberOptions(),
        api_key=api_key
    )

    def on_begin(c, event: BeginEvent):
        logger.info(f"🎤 AssemblyAI mic session started: {event.id}")

    def on_turn(c, event: TurnEvent):
        global _last_final_text, _partial_buffer, _last_partial_time
        global _pending_partials, _sentence_history, _last_processed_time

        if not event.transcript:
            return

        text = event.transcript.strip()
        if not text:
            return

        now = time.monotonic()
        is_final = event.end_of_turn

        if is_final:
            # 1) exact duplicate of the previous final
            if text == _last_final_text and (now - _last_processed_time) < 1.5:
                logger.debug(f"🎤 Skipping exact duplicate final: {text}")
                return

            # 2) word-overlap duplicate check (NOT substring)
            #    "what is rag" vs "what is rag used for" -> overlap ratio 0.75, still a real new question
            #    but "what is rag" vs "what is rag"        -> overlap ratio 1.0  -> drop
            text_words_set = set(text.lower().split())
            skip_duplicate = False
            for past_sentence, past_time in _sentence_history:
                if (now - past_time) >= 2.0:
                    continue
                past_words_set = set(past_sentence.lower().split())
                if not past_words_set or not text_words_set:
                    continue
                overlap = len(text_words_set & past_words_set)
                union = len(text_words_set | past_words_set)
                jaccard = overlap / union if union else 0.0
                if jaccard >= 0.9:
                    skip_duplicate = True
                    break
            if skip_duplicate:
                logger.debug(f"🎤 Skipping near-duplicate final: {text}")
                return

            # 3) partial/final race — ALWAYS let the final through,
            #    just clear the matching partial first
            text_words = text.split()
            for partial_text in list(_pending_partials.keys()):
                partial_words = partial_text.split()
                if (len(text_words) >= len(partial_words)
                        and ' '.join(text_words[:len(partial_words)]) == partial_text):
                    _pending_partials.pop(partial_text, None)
            # fall through — do NOT return

            _last_final_text = text
            _last_processed_time = now
            _sentence_history.append((text, now))
            if len(_sentence_history) > 5:
                _sentence_history.pop(0)
            _pending_partials.clear()
            _partial_buffer = ""

            if _on_mic_text_callback:
                try:
                    _on_mic_text_callback(text, is_final=True)
                except Exception as e:
                    logger.exception(f"🎤 on_mic_text_callback(final) failed: {e}")
                logger.info(f"🎤 Mic final: {text}")

        else:
            # partial path
            if text == _partial_buffer and (now - _last_partial_time) < 0.15:
                return
            if text == _last_final_text:
                return
            _partial_buffer = text
            _last_partial_time = now
            _pending_partials[text] = now

            # prune stale partials
            for key in [k for k, t in _pending_partials.items() if now - t > 1.5]:
                _pending_partials.pop(key, None)

            if _on_mic_text_callback:
                try:
                    _on_mic_text_callback(text, is_final=False)
                except Exception as e:
                    logger.exception(f"🎤 on_mic_text_callback(partial) failed: {e}")

    def on_terminated(c, event: TerminationEvent):
        logger.info(f"🎤 Mic session terminated: {event.audio_duration_seconds}s")

    def on_error(c, error: RealTimeError):
        logger.error(f"🎤 AssemblyAI mic error: {error}")

    client.on(RealTimeEvents.Begin, on_begin)
    client.on(RealTimeEvents.Turn, on_turn)
    client.on(RealTimeEvents.Termination, on_terminated)
    client.on(RealTimeEvents.Error, on_error)

    return client


def _audio_capture_loop(client: RealTimeTranscriber):
    sample_rate = 16000
    blocksize = 800  # 50 ms

    def callback(indata, frames, time_info, status):
        if status:
            logger.warning(f"🎤 sounddevice status: {status}")
        if _stop_streaming.is_set():
            return
        if state.mute_mic:
            return
        pcm = np.clip(indata, -1.0, 1.0)
        pcm_int16 = (pcm * 32767).astype(np.int16)
        client.stream(pcm_int16.tobytes())

    with sd.InputStream(
        samplerate=sample_rate,
        blocksize=blocksize,
        channels=1,
        dtype='float32',
        callback=callback
    ):
        logger.info("🎤 Microphone capture started")
        while not _stop_streaming.is_set():
            time.sleep(0.1)
    logger.info("🎤 Microphone capture stopped")


# ==================================================================
# ✅ NEW: reset dedup state without tearing down the WebSocket
# ==================================================================
def reset_mic_stt_dedup():
    """Clear all dedup state so the next utterance is treated as new.
    Called by /api/clear-and-reset. Does NOT touch the WebSocket."""
    global _last_final_text, _partial_buffer, _last_partial_time
    global _last_processed_time

    _last_final_text = ""
    _partial_buffer = ""
    _last_partial_time = 0.0
    _last_processed_time = 0.0
    _pending_partials.clear()
    _sentence_history.clear()
    logger.info("🎤 Mic STT dedup state reset")


def start_mic_stt(callback=None):
    global _mic_recognizer, _mic_active, _on_mic_text_callback

    _on_mic_text_callback = callback
    reset_mic_stt_dedup()
    _stop_streaming.clear()

    logger.info("🎤 Starting mic STT (AssemblyAI)...")

    try:
        client = _create_aai_client()
        client.connect(RealTimeParameters(
            speech_model="universal-streaming-english",
            sample_rate=16000,
            format_turns=True,
            language_code="en",
            language_detection=False,
        ))
        _mic_recognizer = client
        _mic_active = True

        threading.Thread(
            target=_audio_capture_loop,
            args=(client,),
            daemon=True,
            name="MicAudioCapture"
        ).start()

        logger.info("✅ Mic STT started successfully")

    except Exception as e:
        logger.error(f"❌ Failed to start mic STT: {e}")
        threading.Timer(5.0, lambda: start_mic_stt(callback)).start()


def stop_mic_stt():
    global _mic_recognizer, _mic_active
    _stop_streaming.set()

    if _mic_recognizer:
        try:
            _mic_recognizer.disconnect(terminate=True)
        except Exception:
            pass
        _mic_recognizer = None
    _mic_active = False
    logger.info("✅ Mic STT stopped")


def get_mic_status():
    return {
        "active": _mic_active,
        "recognizer_exists": _mic_recognizer is not None,
        "last_final_text": _last_final_text,
        "partial_buffer": _partial_buffer,
        "pending_partials_count": len(_pending_partials),
        "sentence_history_count": len(_sentence_history),
    }