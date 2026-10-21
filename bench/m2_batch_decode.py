"""Cross-file CUDA batches with the frozen M2 greedy decoding/segmentation rules."""
from __future__ import annotations

from bench.asr_ct2 import OPTIONS


class BatchDecoder:
    def __init__(self, model):
        import numpy as np
        from faster_whisper.tokenizer import Tokenizer
        self.model = model
        self.tokenizer = Tokenizer(model.hf_tokenizer, model.model.is_multilingual,
                                   task="transcribe", language="vi")
        # Resolve library defaults exactly as the single-file path does. The lazy
        # generator is NOT consumed, so no encoder/decoder inference occurs here.
        _, info = model.transcribe(np.zeros(1600, dtype=np.float32), **OPTIONS)
        self.options = info.transcription_options
        if (self.options.temperatures != [0] or not self.options.without_timestamps
                or self.options.condition_on_previous_text or self.options.max_new_tokens is not None):
            raise RuntimeError("Batch implementation requires the frozen independent greedy protocol")
        self.prompt = model.get_prompt(self.tokenizer, [], without_timestamps=True)

    def decode(self, chunks):
        import numpy as np
        from faster_whisper.audio import pad_or_trim
        model, options = self.model, self.options
        features = []
        for audio in chunks:
            if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all() or len(audio) > 28 * 16000:
                raise ValueError("Expected finite mono 16 kHz windows of at most 28 seconds")
            mel = model.feature_extractor(audio)
            # generate_segments uses content_frames = features.shape[-1] - 1.
            features.append(pad_or_trim(mel[:, :mel.shape[-1] - 1]))
        encoded = model.encode(np.stack(features))
        results = model.model.generate(
            encoded, [self.prompt.copy() for _ in chunks],
            beam_size=options.beam_size, patience=options.patience,
            length_penalty=options.length_penalty, repetition_penalty=options.repetition_penalty,
            no_repeat_ngram_size=options.no_repeat_ngram_size, max_length=model.max_length,
            return_scores=True, return_no_speech_prob=True,
            suppress_blank=options.suppress_blank, suppress_tokens=options.suppress_tokens,
            max_initial_timestamp_index=int(round(options.max_initial_timestamp / model.time_precision)),
        )
        if len(results) != len(chunks):
            raise RuntimeError("Batch output count mismatch")
        output = []
        for audio, result in zip(chunks, results):
            tokens = result.sequences_ids[0]
            avg_logprob = result.scores[0] * len(tokens)**options.length_penalty / (len(tokens) + 1)
            skip = (result.no_speech_prob > options.no_speech_threshold
                    and not avg_logprob > options.log_prob_threshold)
            text = "" if skip else self.tokenizer.decode(tokens).strip()
            output.append({"seconds": len(audio) / 16000, "text": text,
                           "tokens": len(tokens) if text else 0})
        return output


def windows(path):
    import numpy as np
    import soundfile as sf
    import soxr
    from bench.metrics import asr_segments
    wav, sr = sf.read(path, dtype="float32")
    if sr != 16000:
        wav = soxr.resample(wav, sr, 16000).astype(np.float32)
    if wav.ndim != 1 or not wav.size or not np.isfinite(wav).all():
        raise ValueError("Expected finite nonempty mono WAV")
    return list(asr_segments(wav, 16000, max_seconds=28))


def probe():
    """Measure batch 1 versus batch 4 on fixed, already scored Adam examples."""
    import time
    from bench import m2, m2_resume
    from bench.metrics import atomic_json
    from bench.m2_metrics import score
    m2.environment()
    handles = m2_resume.asr_environment()
    model = m2_resume.asr_model()
    decoder = BatchDecoder(model)
    cases = m2.load(m2.OUT / "corpus.json")["cases"]
    selected = [cases[0]] + [c for c in cases[1:] if c["id"] in
                            ("short_01", "short_05", "short_15", "questions_01", "questions_15",
                             "long_sentence_01", "long_sentence_05", "long_sentence_15")]
    items = []
    for case in selected:
        path = m2.OUT / "adam_turbo/audio" / f"{case['id']}.wav"
        parts = windows(path)
        items.append((case, parts))
    chunks = [part for _, parts in items for part in parts]
    decoder.decode(chunks[:1])
    measurements = []
    for batch_size in (1, 4):
        started = time.perf_counter()
        predictions = []
        for i in range(0, len(chunks), batch_size):
            predictions.extend(decoder.decode(chunks[i:i + batch_size]))
        elapsed = time.perf_counter() - started
        offset, comparisons = 0, []
        for case, parts in items:
            text = " ".join(p["text"] for p in predictions[offset:offset + len(parts)]).strip()
            offset += len(parts)
            previous = m2.load(m2_resume.OUT / "adam_turbo" / f"{case['id']}.json")
            comparisons.append({"id": case["id"], "same_text": text == previous["prediction"]["text"],
                                "text": text, "old_text": previous["prediction"]["text"],
                                "cer": score(case["reference"], text)["characters"]["rate"],
                                "old_cer": previous["characters"]["rate"]})
        measurements.append({"batch_size": batch_size, "seconds": elapsed, "comparisons": comparisons})
        print(f"PROBE batch={batch_size} windows={len(chunks)} seconds={elapsed:.2f} "
              f"exact={sum(c['same_text'] for c in comparisons)}/{len(comparisons)}", flush=True)
    result = {"measurements": measurements, "speedup": measurements[0]["seconds"] / measurements[1]["seconds"],
              "note": "Exploratory probe only; production batch requires a separate identity/cache."}
    atomic_json(m2.ROOT / "bench/results/m2_batch_probe.json", result)
    print(f"PROBE speedup={result['speedup']:.2f}x", flush=True)


if __name__ == "__main__":
    probe()
