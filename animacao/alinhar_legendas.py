#!/usr/bin/env python3
"""Refaz legendas.json alinhando o texto das legendas aos horários reais das palavras.

Pré-requisito: transcrição do áudio (já cortado) com horários por palavra, em JSON:
    [[inicio, fim, "palavra"], ...]
Gerada com faster-whisper (modelo "small", language="pt", word_timestamps=True).

Uso:  python3 alinhar_legendas.py palavras.json
Mantém textos, ordem, "cena" e "falante" do legendas.json atual; só troca inicio/fim.
Depois disso você ainda pode ajustar qualquer tempo à mão.
"""
import difflib
import json
import os
import re
import subprocess
import sys
import unicodedata

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SUBS = os.path.join(HERE, "legendas.json")
AUDIO = os.path.join(HERE, "audio", "ep01_audio.m4a")


def norm(w):
    w = unicodedata.normalize("NFD", w.lower())
    w = "".join(c for c in w if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9]", "", w).replace("k", "c")


def rms_track():
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", AUDIO, "-ac", "1", "-ar", "16000",
                          "-f", "s16le", "-"], capture_output=True).stdout
    a = np.frombuffer(raw, dtype=np.int16).astype(np.float64)
    n = 160   # 10 ms
    m = len(a) // n
    return np.sqrt((a[:m * n].reshape(m, n) ** 2).mean(axis=1))


def snap(r, t, kind, lo=0.45, hi=0.35):
    """Ajusta t ao começo (kind='on') ou ao fim (kind='off') mais próximo da voz."""
    best = None
    for i in range(max(20, int((t - lo) * 100)), min(len(r) - 40, int((t + hi) * 100))):
        if kind == "on":
            ok = r[i:i + 6].mean() > 300 and r[i - 20:i].mean() < 60
        else:
            ok = r[i - 6:i].mean() > 300 and r[i:i + 20].mean() < 60
        if ok and (best is None or abs(i / 100 - t) < abs(best / 100 - t)):
            best = i
    return None if best is None else best / 100


def main():
    words = json.load(open(sys.argv[1], encoding="utf-8"))
    rows = json.load(open(SUBS, encoding="utf-8"))
    script = []                       # (índice da legenda, palavra normalizada)
    for k, row in enumerate(rows):
        for w in row["texto"].split():
            if norm(w):
                script.append((k, norm(w)))
    heard = [norm(w[2]) for w in words]
    sm = difflib.SequenceMatcher(None, [s[1] for s in script], heard, autojunk=False)
    ws = [None] * len(script)
    we = [None] * len(script)
    for a, b, size in sm.get_matching_blocks():
        for j in range(size):
            ws[a + j], we[a + j] = words[b + j][0], words[b + j][1]
    # palavras sem par (ex.: "quinze" x "15"): interpola entre as vizinhas
    known = [i for i, v in enumerate(ws) if v is not None]
    for i in range(len(script)):
        if ws[i] is None:
            p = max((k for k in known if k < i), default=None)
            q = min((k for k in known if k > i), default=None)
            if p is None:
                ws[i], we[i] = ws[q], ws[q]
            elif q is None:
                ws[i], we[i] = we[p], we[p]
            else:
                f = (i - p) / (q - p)
                ws[i] = we[p] + (ws[q] - we[p]) * f
                we[i] = ws[i]
    r = rms_track()
    prev_end = 0.0
    for k, row in enumerate(rows):
        idx = [i for i, s in enumerate(script) if s[0] == k]
        s0, e0 = ws[idx[0]], we[idx[-1]]
        on = snap(r, s0, "on")
        off = snap(r, e0, "off")
        s = (on if on is not None else s0) - 0.05
        e = (off if off is not None else e0) + 0.25
        s = max(s, prev_end)
        e = max(e, s + 0.8)
        row["inicio"], row["fim"] = round(s, 2), round(e, 2)
        prev_end = e
    # evita sobreposição com a legenda seguinte
    for a, b in zip(rows, rows[1:]):
        if a["fim"] > b["inicio"] - 0.02:
            a["fim"] = round(max(a["inicio"] + 0.5, b["inicio"] - 0.02), 2)
    json.dump(rows, open(SUBS, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{len(rows)} legendas alinhadas ({len(known)}/{len(script)} palavras casadas)")


if __name__ == "__main__":
    main()
