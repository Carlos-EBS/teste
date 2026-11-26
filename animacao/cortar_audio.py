#!/usr/bin/env python3
"""Gera audio/ep01_audio.m4a a partir de audio/ep01_audio_original.m4a, removendo trechos ruins.

CORTES = lista de (inicio, fim) em segundos, no tempo do áudio ORIGINAL.
Tudo o que vem depois de um corte "sobe" no tempo (fica mais cedo) pela duração removida.
"""
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ORIG = os.path.join(HERE, "audio", "ep01_audio_original.m4a")
DEST = os.path.join(HERE, "audio", "ep01_audio.m4a")

# 119.55 -> 120.85: tira o "PODE FALAR" que o narrador diz depois de "declarou:"
# (a fala dele fica entre ~119.90 e ~120.65; o corte pega um pouco de silêncio dos dois lados,
#  e sobra uma pausa de ~0,6 s antes da fala do Kael).
CORTES = [(119.55, 120.85)]

FADE = 0.02


def main():
    parts, prev = [], 0.0
    for a, b in sorted(CORTES):
        parts.append((prev, a))
        prev = b
    parts.append((prev, None))
    filt, labels = [], []
    for i, (a, b) in enumerate(parts):
        trim = f"atrim=start={a}" + (f":end={b}" if b is not None else "") + ",asetpts=PTS-STARTPTS"
        fades = []
        if i > 0:
            fades.append(f"afade=t=in:d={FADE}")
        if b is not None:
            fades.append(f"afade=t=out:st={b - a - FADE}:d={FADE}")
        filt.append(f"[0:a]{trim}" + ("," + ",".join(fades) if fades else "") + f"[a{i}]")
        labels.append(f"[a{i}]")
    filt.append("".join(labels) + f"concat=n={len(parts)}:v=0:a=1[out]")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", ORIG, "-filter_complex", ";".join(filt),
                    "-map", "[out]", "-c:a", "aac", "-b:a", "192k", DEST], check=True)
    print("Gerado:", DEST, "| removido:", round(sum(b - a for a, b in CORTES), 2), "s")


if __name__ == "__main__":
    main()
