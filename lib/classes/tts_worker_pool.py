import queue
import threading

from typing import Any, Callable
from concurrent.futures import ThreadPoolExecutor, as_completed

from lib.classes.tts_manager import TTSManager
from lib.conf import devices, max_tts_workers
from lib.conf_models import TTS_ENGINES

# Engines whose loaded_tts cache key stays derived from session['model_cache']
# (so a per-worker key suffix yields an independent model copy per worker) AND
# whose per-sentence path touches no shared mutable files. Bark is excluded
# because it lazily writes a shared speaker-prompt .npz on the first tts()
# call; yourtts is excluded until its cloning path is audited the same way.
# The remaining engines override tts_key with the model path, which would make
# all workers share one (non thread-safe) model instance.
PARALLEL_SAFE_ENGINES = (TTS_ENGINES['XTTS'],)

class WorkerSessionView:
    # Read/write proxy to the real session dict with a few per-worker
    # overridden keys (model_cache), so each extra worker loads its own
    # model copy without touching the shared session state.

    def __init__(self, session:Any, overrides:dict):
        self._session = session
        self._overrides = overrides

    def __getitem__(self, key:str)->Any:
        if key in self._overrides:
            return self._overrides[key]
        return self._session[key]

    def __setitem__(self, key:str, value:Any)->None:
        if key in self._overrides:
            self._overrides[key] = value
        else:
            self._session[key] = value

    def __contains__(self, key:str)->bool:
        return key in self._overrides or key in self._session

    def get(self, key:str, default:Any=None)->Any:
        if key in self._overrides:
            return self._overrides[key]
        return self._session.get(key, default)

class TTSWorkerPool:
    # Pool of TTSManager instances converting sentences concurrently.
    # Worker 0 always exists and behaves exactly like the historical single
    # TTSManager; extra workers are only created when the engine supports it
    # and memory allows.

    def __init__(self, session:Any, requested_workers:int=1):
        self.session = session
        self.workers = [TTSManager(session)]
        requested_workers = max(1, min(int(requested_workers or 1), max_tts_workers))
        if requested_workers > 1:
            reason = self._parallel_unsupported_reason()
            if reason:
                print(f'--workers {requested_workers} ignored: {reason}. Falling back to sequential mode.')
            else:
                allowed = self._clamp_by_memory(requested_workers)
                if allowed < requested_workers:
                    print(f'--workers reduced from {requested_workers} to {allowed} to fit available memory.')
                for n in range(1, allowed):
                    try:
                        view = WorkerSessionView(session, {'model_cache': f"{session['model_cache']}~w{n}"})
                        self.workers.append(TTSManager(view))
                    except Exception as e:
                        print(f'TTSWorkerPool: could not create worker {n} ({e}), continuing with {len(self.workers)}.')
                        break
                if len(self.workers) > 1:
                    print(f'TTSWorkerPool: {len(self.workers)} parallel TTS workers ready.')
        # let cleanup_models_cache() know which extra cache keys are in use
        try:
            session['model_worker_caches'] = [f"{session['model_cache']}~w{n}" for n in range(1, len(self.workers))]
        except Exception:
            pass

    def _parallel_unsupported_reason(self)->str|None:
        if self.session.get('tts_engine') not in PARALLEL_SAFE_ENGINES:
            return f"engine {self.session.get('tts_engine')} does not support parallel workers yet"
        if self.session.get('custom_model') is not None:
            return 'custom models do not support parallel workers yet'
        return None

    def _model_size_gb(self)->float:
        try:
            engine_wrapper = self.workers[0].engine
            model = getattr(engine_wrapper, 'engine', None)
            if model is None:
                return 0.0
            return engine_wrapper._model_size_bytes(model) / (1024 ** 3)
        except Exception:
            return 0.0

    def _free_memory_gb(self)->float:
        gb = 0.0
        if self.session.get('device') != devices['CPU']['proc']:
            try:
                from lib.classes.vram_detector import VRAMDetector
                vram_dict = VRAMDetector().detect_vram(self.session['device'], self.session['script_mode'])
                gb = float(vram_dict.get('free_vram_gb', 0) or 0)
            except Exception:
                gb = 0.0
        if gb <= 0:
            # CPU device, unified memory (mps) or a backend the detector
            # cannot read: fall back to available system RAM
            try:
                import psutil
                gb = psutil.virtual_memory().available / (1024 ** 3)
            except Exception:
                gb = 0.0
        return gb

    def _clamp_by_memory(self, requested:int)->int:
        model_gb = self._model_size_gb()
        if model_gb <= 0:
            # engine size not measurable (e.g. non-torch model): assume a
            # conservative size instead of skipping the clamp
            model_gb = 2.0
        free_gb = self._free_memory_gb()
        if free_gb <= 0:
            # memory state unknown: fail closed, no extra workers
            print('TTSWorkerPool: cannot determine available memory, parallel workers disabled.')
            return 1
        # each extra worker needs a model copy plus activation headroom
        per_worker_gb = model_gb + 0.5
        extra = int(max(0.0, free_gb - 1.0) // per_worker_gb)
        return max(1, min(requested, 1 + extra))

    @property
    def num_workers(self)->int:
        return len(self.workers)

    def set_voice(self, block_voice:str|None)->tuple:
        return self.workers[0].set_voice(block_voice)

    def convert_sentence2audio(self, sentence_file:str, sentence:str, **kwargs)->tuple:
        return self.workers[0].convert_sentence2audio(sentence_file, sentence, **kwargs)

    def convert_batch(self, jobs:list, block_voice:str|None, should_cancel:Callable[[], bool], on_done:Callable[[int, str], None], sequential:bool=False)->tuple:
        # jobs: list of (idx, sentence, sentence_file), any order of completion.
        # on_done(idx, sentence) is called from this (caller's) thread only.
        # sequential=True forces in-order conversion on worker 0 (needed when
        # inline [voice:] spans make sentence order significant).
        # Returns (success, error).
        if not jobs:
            return True, None
        if sequential or self.num_workers == 1 or len(jobs) == 1:
            for idx, sentence, sentence_file in jobs:
                if should_cancel():
                    return False, 'Conversion Cancelled'
                run, error = self.convert_sentence2audio(sentence_file, sentence, block_voice=block_voice)
                if not run:
                    return False, error
                on_done(idx, sentence)
            return True, None
        # prewarm the block voice on each worker sequentially: the first
        # _set_voice() call may create files on disk and mutate shared caches
        # (even for a None voice, which resolves to the engine default), so it
        # must not race
        for worker in self.workers:
            voice, error = worker.set_voice(block_voice)
            if voice is None and error is not None:
                return False, error
        idle = queue.Queue()
        for worker in self.workers:
            idle.put(worker)
        abort = threading.Event()

        def _job(idx:int, sentence:str, sentence_file:str)->tuple:
            if abort.is_set() or should_cancel():
                return idx, sentence, False, 'Conversion Cancelled'
            worker = idle.get()
            try:
                run, error = worker.convert_sentence2audio(sentence_file, sentence, block_voice=block_voice)
                return idx, sentence, run, error
            except Exception as e:
                return idx, sentence, False, f'convert_batch() worker error: {e}'
            finally:
                idle.put(worker)

        first_error = None
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            futures = [executor.submit(_job, *job) for job in jobs]
            for future in as_completed(futures):
                idx, sentence, run, error = future.result()
                if not run:
                    if first_error is None:
                        first_error = error or 'convert_batch() unknown error'
                    abort.set()
                    continue
                # successful sentences are credited even after an abort:
                # their audio files are complete and must count for resume
                on_done(idx, sentence)
        if first_error:
            return False, first_error
        return True, None
