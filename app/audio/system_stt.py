# app/audio/system_stt.py
import soundcard as sc
import numpy as np
import threading
import time
import logging
import traceback
import os
import re
import queue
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

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ================= CONFIGURATION =================
SAMPLE_RATE = 16000
CHUNK_SIZE = 1024
MIN_AUDIO_LEVEL = 0.0005
LANGUAGE_CODE = "en"

# ✅ ENGLISH ONLY: the Pro streaming models auto-detect the spoken language and can
# code-switch (Tamil / Hindi / etc.), and language_code is ignored for streaming.
# The English model below only transcribes English (same model the mic uses).
SYSTEM_SPEECH_MODEL = "universal-streaming-english"

# ✅ Turn-debounce: wait after end_of_turn before firing, to merge mid-question pauses
DEBOUNCE_MS = 350

# ================= GLOBAL STATE =================
_system_recognizer = None
_system_stream = None
_system_active = False
_system_audio_thread = None
_stop_system_audio = False
_system_lock = threading.RLock()
_current_speaker = None
_last_audio_time = time.time()
_device_recovery_count = 0
_health_monitor_thread = None
_is_streaming = False
_recognizer_ready = False
_stream_closed = False
_forced_restart = False

# ✅ Restart guard
_is_restarting = False
_restart_lock = threading.Lock()

# Dedup state
_system_last_final_text = ""
_system_partial_buffer = ""
_system_last_partial_time = 0
_system_final_history = []
_system_partial_history = []
_system_processing_lock = threading.RLock()

# ✅ Turn debounce state
_debounce_lock = threading.Lock()
_debounce_timer = None
_debounce_pending = None  # (cleaned, cb, gen_at_schedule)

# AssemblyAI client
_aai_client = None

# ✅ Async dispatch queue
_on_text_queue = queue.Queue(maxsize=256)
_dispatch_thread = None
_dispatch_running = False
_dispatch_lock = threading.Lock()
_current_on_text = None

# ✅ Debug word log
_last_word_time = 0.0
_debug_word_count = 0

# ✅ Clear-during-speech guard
_clear_generation = 0
_clear_generation_lock = threading.Lock()


def _bump_clear_generation() -> int:
    global _clear_generation
    with _clear_generation_lock:
        _clear_generation += 1
        return _clear_generation


def _get_clear_generation() -> int:
    with _clear_generation_lock:
        return _clear_generation


# ================= Dedup =================
def _is_system_duplicate(text, is_final, current_time):
    global _system_last_final_text, _system_partial_buffer, _system_last_partial_time
    global _system_final_history, _system_partial_history

    with _system_processing_lock:
        if is_final:
            if text == _system_last_final_text and (current_time - _system_last_partial_time) < 0.05:
                return True
            if text in _system_final_history:
                return True

            clean_text = re.sub(r'[.,;!?]+$', '', text)
            for history_text in _system_final_history:
                clean_history = re.sub(r'[.,;!?]+$', '', history_text)
                if clean_text == clean_history:
                    return True

            _system_final_history.append(text)
            if len(_system_final_history) > 5:
                _system_final_history.pop(0)
            _system_last_final_text = text
        else:
            if text == _system_partial_buffer and (current_time - _system_last_partial_time) < 0.03:
                return True
            if _system_last_final_text and text in _system_last_final_text:
                return True
            if text in _system_partial_history:
                return True
            _system_partial_buffer = text
            _system_last_partial_time = current_time
            _system_partial_history.append(text)
            if len(_system_partial_history) > 3:
                _system_partial_history.pop(0)
        return False


def _clean_system_text(text, is_final=False):
    text = re.sub(r'\s+', ' ', text).strip()
    text = text.replace('_', ' ')

    trailing = ''
    if is_final and text and text[-1] in '?!':
        trailing = text[-1]

    text = re.sub(r'[.,;!?]+$', '', text)

    words = text.split()
    if len(words) > 1:
        cleaned_words = []
        for i, word in enumerate(words):
            if i == 0 or word.lower() != words[i - 1].lower():
                cleaned_words.append(word)
        text = ' '.join(cleaned_words)

    if trailing:
        text = text + trailing
    return text


# ================= Debug word log =================
def _debug_log_word(text, is_final, words_meta=None):
    """Print each STT word/segment with timestamp, status, delta, gen."""
    global _last_word_time, _debug_word_count
    now = time.time()
    delta = (now - _last_word_time) if _last_word_time else 0.0
    _last_word_time = now
    _debug_word_count += 1
    status = "FINAL  " if is_final else "PARTIAL"
    print(
        f"[STT-WORD #{_debug_word_count:04d}] "
        f"{time.strftime('%H:%M:%S', time.localtime(now))}.{int((now%1)*1000):03d} "
        f"| {status} | Δ{delta:5.2f}s | gen={_get_clear_generation()} | "
        f"{text!r}"
    )

    # ✅ Optional: per-word confidence if SDK exposes it
    if words_meta:
        try:
            parts = []
            for w in words_meta:
                wtext = getattr(w, 'text', None) or getattr(w, 'word', None)
                wconf = getattr(w, 'confidence', None)
                if wtext is not None and wconf is not None:
                    parts.append(f"{wtext}({float(wconf):.2f})")
            if parts:
                print(f"           └─ words: {' '.join(parts)}")
        except Exception:
            pass


# ================= Async dispatch worker =================
def _dispatch_worker():
    global _dispatch_running
    logger.info("📤 STT dispatch worker started")
    while _dispatch_running or not _on_text_queue.empty():
        try:
            item = _on_text_queue.get(timeout=0.5)
        except queue.Empty:
            continue
        if item is None:
            break
        try:
            cleaned, is_final, cb, gen = item
        except Exception:
            try:
                cleaned, is_final, cb = item
                gen = _get_clear_generation()
            except Exception:
                logger.error(f"📤 Malformed dispatch item: {item!r}")
                continue

        # ✅ Drop if Clear happened after this was enqueued
        if _get_clear_generation() != gen:
            logger.info(f"🧹 Dropping stale dispatch: {cleaned[:60]}")
            continue

        try:
            if cb:
                cb(cleaned, is_final=is_final)
        except Exception as e:
            logger.error(f"📤 on_text callback error: {e}")
    logger.info("📤 STT dispatch worker stopped")


def _ensure_dispatch_worker():
    global _dispatch_thread, _dispatch_running
    with _dispatch_lock:
        if _dispatch_thread is None or not _dispatch_thread.is_alive():
            _dispatch_running = True
            _dispatch_thread = threading.Thread(
                target=_dispatch_worker, daemon=True, name="SystemSTTDispatch"
            )
            _dispatch_thread.start()


def _enqueue_on_text(cleaned, is_final, cb):
    try:
        _on_text_queue.put_nowait((cleaned, is_final, cb, _get_clear_generation()))
    except queue.Full:
        logger.warning("📤 Dispatch queue full — dropping transcript")


# ================= Turn debounce =================
def _fire_pending_on_text():
    global _debounce_pending, _debounce_timer
    with _debounce_lock:
        pending = _debounce_pending
        _debounce_pending = None
        _debounce_timer = None
    if not pending:
        return

    cleaned, cb, gen_at_schedule = pending

    # ✅ If Clear happened after schedule, drop it
    if _get_clear_generation() != gen_at_schedule:
        logger.info(
            f"🧹 Dropping debounced final (cleared during speech): {cleaned[:60]}"
        )
        return

    logger.info(f"💻 Debounced final fired: {cleaned[:80]}")
    _enqueue_on_text(cleaned, True, cb)


def reset_dedup_state():
    global _system_last_final_text, _system_partial_buffer
    global _debounce_pending, _debounce_timer, _last_word_time
    _bump_clear_generation()
    with _system_processing_lock:
        _system_last_final_text = ""
        _system_partial_buffer = ""
        _system_final_history.clear()
        _system_partial_history.clear()
    with _debounce_lock:
        if _debounce_timer:
            _debounce_timer.cancel()
        _debounce_timer = None
        _debounce_pending = None
    _last_word_time = 0.0
    logger.info(
        f"🧹 System STT dedup state cleared (generation={_get_clear_generation()})"
    )


# ================= AssemblyAI client =================
def _create_aai_client(on_text):
    global _current_on_text
    api_key = os.getenv("ASSEMBLYAI_API_KEY")
    if not api_key:
        raise ValueError("ASSEMBLYAI_API_KEY not set")

    _current_on_text = on_text

    client = RealTimeTranscriber(RealTimeTranscriberOptions(), api_key=api_key)

    def on_begin(c, event: BeginEvent):
        logger.info(f"💻 AssemblyAI system session started: {event.id}")

    def on_turn(c, event: TurnEvent):
        global _debounce_timer, _debounce_pending

        if not event.transcript:
            return
        if state.mute_system:
            return

        text = event.transcript.strip()
        is_final = event.end_of_turn
        cleaned = _clean_system_text(text, is_final=is_final)
        current_time = time.time()

        # ✅ Debug log — every partial/final printed with timestamp + delta + gen
        words_meta = getattr(event, 'words', None) or getattr(event, 'word_timings', None)
        _debug_log_word(cleaned, is_final, words_meta=words_meta)

        gen = _get_clear_generation()

        if _is_system_duplicate(cleaned, is_final, current_time):
            logger.debug(f"💻 Skipping duplicate system: {cleaned}")
            return

        if not is_final:
            _enqueue_on_text(cleaned, False, on_text)
            return

        # Debounce final with gen_at_schedule
        with _debounce_lock:
            _debounce_pending = (cleaned, on_text, gen)
            if _debounce_timer:
                _debounce_timer.cancel()
            _debounce_timer = threading.Timer(
                DEBOUNCE_MS / 1000.0, _fire_pending_on_text
            )
            _debounce_timer.daemon = True
            _debounce_timer.start()

    def on_terminated(c, event: TerminationEvent):
        logger.info(f"💻 System session terminated: {event.audio_duration_seconds}s")

    def on_error(c, error: RealTimeError):
        logger.error(f"💻 AssemblyAI system error: {error}")
        if not state.mute_system and not _stop_system_audio:
            _schedule_restart(on_text, delay=2.0)

    client.on(RealTimeEvents.Begin, on_begin)
    client.on(RealTimeEvents.Turn, on_turn)
    client.on(RealTimeEvents.Termination, on_terminated)
    client.on(RealTimeEvents.Error, on_error)
    return client


# ================= Device management =================
def _find_best_speaker():
    try:
        speaker = sc.default_speaker()
        if speaker:
            return speaker
        speakers = sc.all_speakers()
        if speakers:
            return speakers[0]
        return None
    except Exception as e:
        logger.error(f"❌ Error finding speaker: {e}")
        return None


def _setup_loopback_microphone(speaker):
    try:
        if not speaker:
            return None
        methods = [
            lambda: sc.get_microphone(id=str(speaker.id), include_loopback=True),
            lambda: sc.get_microphone(id=speaker.name, include_loopback=True),
            lambda: sc.default_microphone(include_loopback=True),
            lambda: next((m for m in sc.all_microphones(include_loopback=True)
                          if "loopback" in m.name.lower()), None)
        ]
        for method in methods:
            try:
                mic = method()
                if mic:
                    logger.info(f"✅ Found loopback: {mic.name}")
                    return mic
            except Exception:
                continue
        return None
    except Exception as e:
        logger.error(f"❌ Loopback setup failed: {e}")
        return None


# ================= Audio capture engine =================
def _audio_capture_engine():
    global _current_speaker, _last_audio_time, _device_recovery_count, _is_streaming
    global _stream_closed, _forced_restart, _aai_client

    logger.info("🚀 Starting system audio capture engine...")

    while not _stop_system_audio:
        try:
            speaker = _find_best_speaker()
            if not speaker:
                time.sleep(2.0)
                continue
            _current_speaker = speaker

            mic = _setup_loopback_microphone(speaker)
            if not mic:
                time.sleep(3.0)
                continue

            logger.info(f"🎧 Capturing from: {speaker.name}")

            with mic.recorder(samplerate=SAMPLE_RATE, channels=2) as recorder:
                _is_streaming = True
                _stream_closed = False
                logger.info("✅ Audio stream started")

                while not _stop_system_audio and _is_streaming:
                    try:
                        try:
                            audio_data = recorder.record(numframes=CHUNK_SIZE)
                        except Exception as e:
                            logger.error(f"🎤 Capture error: {e}")
                            time.sleep(0.1)
                            continue

                        if audio_data is None or len(audio_data) == 0:
                            audio_data = np.zeros((CHUNK_SIZE, 2), dtype=np.float32)

                        audio_level = float(np.abs(audio_data).mean())
                        if audio_level > MIN_AUDIO_LEVEL:
                            _last_audio_time = time.time()

                        if state.mute_system:
                            time.sleep(0.01)
                            continue

                        mono = np.mean(audio_data, axis=1) if audio_data.ndim > 1 else audio_data
                        pcm = np.clip(mono, -1.0, 1.0)
                        pcm_int16 = (pcm * 32767).astype(np.int16)

                        if _aai_client:
                            try:
                                _aai_client.stream(pcm_int16.tobytes())
                            except Exception as e:
                                logger.error(f"❌ AssemblyAI stream write failed: {e}")
                                _stream_closed = True
                                break

                        time.sleep(0.001)

                    except Exception as e:
                        logger.error(f"🎧 Inner capture error: {e}")
                        time.sleep(0.1)
                        break

                _is_streaming = False
                if not _stop_system_audio and _stream_closed:
                    logger.info("🔄 Stream closed, restarting...")
                    _forced_restart = True
                    break

        except Exception as e:
            logger.error(f"🎧 Outer capture error: {e}")
            _is_streaming = False
            _device_recovery_count += 1
            if _device_recovery_count > 10:
                break
            wait_time = min(1.0 * (2 ** _device_recovery_count), 10.0)
            logger.info(f"🔄 Recovery attempt {_device_recovery_count} in {wait_time:.1f}s...")
            time.sleep(wait_time)

    logger.info("🎧 Audio capture engine stopped")


def _schedule_restart(on_text, delay=2.0):
    global _is_restarting
    with _restart_lock:
        if _is_restarting:
            logger.debug("🔧 Restart already scheduled — skipping")
            return
        _is_restarting = True
    threading.Timer(delay, _restart_wrapper, args=[on_text]).start()


def _restart_wrapper(on_text):
    global _is_restarting
    try:
        _restart_system_session(on_text)
    finally:
        with _restart_lock:
            _is_restarting = False


def _restart_system_session(on_text):
    global _aai_client
    if state.mute_system or _stop_system_audio:
        return
    logger.info("🔧 Restarting system session...")
    try:
        if _aai_client:
            try:
                _aai_client.disconnect(terminate=True)
            except Exception:
                pass
        with _system_processing_lock:
            _system_last_final_text = ""
            _system_partial_buffer = ""
            _system_final_history.clear()
            _system_partial_history.clear()

        time.sleep(0.5)
        _aai_client = _create_aai_client(on_text)
        _aai_client.connect(RealTimeParameters(
            speech_model=SYSTEM_SPEECH_MODEL,      # ✅ English-only (was "universal-3-6-pro")
            sample_rate=SAMPLE_RATE,
            format_turns=True,
            language_code=LANGUAGE_CODE,
            language_detection=False,
        ))
        logger.info("✅ System session restarted")
    except Exception as e:
        logger.error(f"❌ Failed to restart system session: {e}")
        if not state.mute_system and not _stop_system_audio:
            _schedule_restart(on_text, delay=3.0)


def _health_monitor():
    logger.info("❤️ Starting health monitor...")
    while not _stop_system_audio:
        try:
            time.sleep(10.0)
            with _system_lock:
                capture_alive = _is_streaming
                time_since_audio = time.time() - _last_audio_time
            if not state.mute_system and not _stop_system_audio:
                if not capture_alive:
                    logger.warning(f"⚠️ Capture stopped")
                elif time_since_audio > 60.0:
                    logger.warning(f"⚠️ No audio for {time_since_audio:.0f}s")
        except Exception as e:
            logger.error(f"❤️ Health monitor error: {e}")
            time.sleep(10.0)
    logger.info("❤️ Health monitor stopped")


# ================= PUBLIC API =================
def start_system_stt(speech_config, on_text):
    global _aai_client, _system_active, _system_audio_thread, _health_monitor_thread
    global _stop_system_audio, _system_last_final_text, _system_partial_buffer
    global _system_final_history, _system_partial_history
    global _dispatch_running, _dispatch_thread

    logger.info("🚀 Starting system audio STT (AssemblyAI)...")
    _stop_system_audio = False

    with _system_processing_lock:
        _system_last_final_text = ""
        _system_partial_buffer = ""
        _system_final_history.clear()
        _system_partial_history.clear()

    _ensure_dispatch_worker()

    try:
        _aai_client = _create_aai_client(on_text)
        _aai_client.connect(RealTimeParameters(
            speech_model=SYSTEM_SPEECH_MODEL,      # ✅ English-only (was "universal-3-6-pro")
            sample_rate=SAMPLE_RATE,
            format_turns=True,
            language_code=LANGUAGE_CODE,
            language_detection=False,
        ))
        with _system_lock:
            _system_active = True
        logger.info(f"✅ System Speech recognizer started (model={SYSTEM_SPEECH_MODEL})")

        if _system_audio_thread is None or not _system_audio_thread.is_alive():
            _system_audio_thread = threading.Thread(
                target=_audio_capture_engine, daemon=True, name="SystemAudioCapture"
            )
            _system_audio_thread.start()
            logger.info("✅ Audio capture engine started")

        if _health_monitor_thread is None or not _health_monitor_thread.is_alive():
            _health_monitor_thread = threading.Thread(
                target=_health_monitor, daemon=True, name="SystemHealthMonitor"
            )
            _health_monitor_thread.start()
            logger.info("✅ Health monitor started")

        return _aai_client

    except Exception as e:
        logger.error(f"❌ Failed to start system STT: {e}")
        if not state.mute_system:
            threading.Timer(5.0, lambda: start_system_stt(speech_config, on_text)).start()
        raise e


def stop_system_recognition():
    global _aai_client, _system_active, _system_audio_thread, _stop_system_audio
    global _health_monitor_thread, _system_last_final_text, _system_partial_buffer
    global _system_final_history, _system_partial_history
    global _dispatch_running

    logger.info("🛑 Stopping system audio...")
    _stop_system_audio = True

    if _aai_client:
        try:
            _aai_client.disconnect(terminate=True)
        except Exception:
            pass
        _aai_client = None

    with _system_processing_lock:
        _system_last_final_text = ""
        _system_partial_buffer = ""
        _system_final_history.clear()
        _system_partial_history.clear()

    with _system_lock:
        _system_active = False

    try:
        _on_text_queue.put_nowait(None)
    except queue.Full:
        pass
    with _dispatch_lock:
        _dispatch_running = False

    logger.info("✅ System audio stopped")


def get_system_status():
    with _system_lock:
        current_time = time.time()
        time_since_audio = current_time - _last_audio_time
        with _system_processing_lock:
            return {
                "active": _system_active,
                "recognizer_exists": _aai_client is not None,
                "capture_running": _is_streaming,
                "current_speaker": _current_speaker.name if _current_speaker else None,
                "muted": state.mute_system,
                "seconds_since_audio": time_since_audio,
                "recovery_count": _device_recovery_count,
                "stop_requested": _stop_system_audio,
                "stream_closed": _stream_closed,
                "last_final_text": _system_last_final_text,
                "partial_buffer": _system_partial_buffer,
                "final_history_count": len(_system_final_history),
                "partial_history_count": len(_system_partial_history),
                "timestamp": current_time,
                "language": LANGUAGE_CODE,
                "speech_model": SYSTEM_SPEECH_MODEL,
                "min_audio_level": MIN_AUDIO_LEVEL,
                "dispatch_queue_size": _on_text_queue.qsize(),
                "debounce_ms": DEBOUNCE_MS,
                "clear_generation": _get_clear_generation(),
                "debug_word_count": _debug_word_count,
            }


def force_refresh():
    if state.mute_system:
        return False
    logger.info("🔧 Force refreshing system audio...")
    if _aai_client:
        try:
            _aai_client.disconnect(terminate=True)
            return True
        except Exception as e:
            logger.error(f"❌ Failed to trigger refresh: {e}")
    return False


def send_keepalive():
    return True


def test_system_audio():
    try:
        speaker = _find_best_speaker()
        if speaker:
            return {"success": True, "speaker": speaker.name}
        return {"success": False, "error": "No speaker found"}
    except Exception as e:
        return {"success": False, "error": str(e)}