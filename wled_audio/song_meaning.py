"""Optional local sentence embeddings for interpreting groups of lyric lines.

Compare passages to short descriptions of situations. Return the scores and
the evidence so a listener can check a reading, including ambiguous matches.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

_DIR = Path(__file__).resolve().parents[1] / "models" / "lyric-meaning"
_SITUATIONS = {
    "love and connection": "Two people are falling in love and want to stay together.",
    "loss and separation": "Someone is missing a person who has left and is struggling with the separation.",
    "hope and renewal": "The speaker is overcoming a difficult time and looking forward to a fresh start.",
    "celebration": "Friends dance and celebrate together, enjoying a night out.",
    "conflict": "Two sides are in conflict, fighting and blaming one another.",
    "escape and freedom": "Someone feels trapped and wants to get away and live freely.",
    "memory": "The speaker looks back on the past and wishes those days could return.",
    "fear and pain": "The speaker is frightened, overwhelmed and hurting.",
    "home and belonging": "Someone longs to return home and feel a sense of belonging.",
    "self-discovery": "The speaker questions who they are and tries to find their identity.",
    "resistance": "People stand up to injustice and demand social change.",
    "betrayal": "Someone has been lied to and can no longer trust the other person.",
    "grief": "A loved one has died and the speaker is grieving.",
    "ambition": "The speaker is determined to succeed despite others doubting them.",
}


def _encode(model, tokenizer, texts):
    rows = tokenizer.encode_batch(texts)
    mask = np.array([r.attention_mask for r in rows], np.int64)
    inputs = dict(input_ids=np.array([r.ids for r in rows], np.int64),
                  attention_mask=mask, token_type_ids=np.zeros_like(mask))
    features = model.run(None, inputs)[0]
    vectors = (features * mask[:, :, None]).sum(axis=1)
    return vectors / np.maximum(1e-8, np.linalg.norm(vectors, axis=1, keepdims=True))


@lru_cache(maxsize=1)
def _load():
    from tokenizers import Tokenizer
    import onnxruntime as ort
    tokenizer = Tokenizer.from_file(str(_DIR / "tokenizer.json"))
    tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
    tokenizer.enable_truncation(max_length=128)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    model = ort.InferenceSession(str(_DIR / "onnx/model_quint8_avx2.onnx"), opts,
                                 providers=["CPUExecutionProvider"])
    return model, tokenizer, _encode(model, tokenizer, list(_SITUATIONS.values()))


def enrich(events, lyrics):
    if not events or not (_DIR / "tokenizer.json").exists():
        return
    model, tokenizer, topics = _load()
    for event in events:
        lines = [r["label"] for r in lyrics if event["start"] <= r["start"] < event["end"]]
        # Bound work for long imported text, and keep repeated refrains from
        # overwhelming passages with different words.
        unique = list(dict.fromkeys(lines))
        if not unique:
            continue
        samples = [unique[i][:512] for i in np.linspace(0, len(unique)-1, min(32, len(unique)), dtype=int)]
        if sum(len(s) for s in samples) < 18:
            continue
        passages = [" ".join(samples[i:i+3]) for i in range(0, len(samples), 3)]
        matches = _encode(model, tokenizer, passages) @ topics.T
        scores = .6 * matches.mean(axis=0) + .4 * matches.max(axis=0)
        i, j = scores.argsort()[-2:][::-1]
        name = list(_SITUATIONS)[i]
        event["similarities"] = dict(zip(_SITUATIONS, scores.round(4).tolist()))
        if scores[i] < .38 or scores[i] - scores[j] < .025:
            continue
        event["method"] = "Multilingual MiniLM topic similarity and keyword sentiment"
        event["themes"] = [name] + [t for t in event["themes"] if t != name][:1]
        event["label"] = f'{event["stage"]} · {name} · {event["sentiment"]}'
        event["interpretation"] = "Possible reading — " + _SITUATIONS[name]
        event["supporting_passage"] = passages[int(matches[:, i].argmax())]
