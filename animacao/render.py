#!/usr/bin/env python3
"""
O Último Filho do Ferro — Ep. 01 "O Garoto Sem Brasão"
Animação 100% gerada por código, em estilo anime simples (formas chapadas,
olhos grandes, contorno escuro, luz dourada), no formato 9:16 para Reels.

Tudo é desenhado com Pillow + NumPy e codificado com ffmpeg.

Uso:
    python3 render.py                       # renderiza o episódio completo
    python3 render.py --preview 10 50 100   # gera PNGs desses instantes (s)
    python3 render.py --start 70 --end 90   # renderiza só um trecho
"""
import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 1080, 1920          # quadro final (9:16)
WW, WH = 1220, 2168        # "mundo" de cada cena (margem para zoom/pan)
FPS = 30
SS = 2                     # supersampling para bordas suaves
XFADE = 0.6                # duração da transição entre cenas (s)

FONT_SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_SERIF = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"

# Início de cada cena (troca de imagem), no tempo do áudio JÁ CORTADO (veja cortar_audio.py).
# Cada início fica na pausa entre a última fala da cena anterior e a primeira da cena nova.
SCENE_STARTS = [0.0, 37.80, 73.19, 121.70, 163.43, 197.10]

OUT = (40, 28, 24, 255)    # cor do contorno "anime"
SUBS_FILE = os.path.join(HERE, "legendas.json")   # tempos das legendas (editável)


# --------------------------------------------------------------------------
# Utilidades de desenho
# --------------------------------------------------------------------------
def rgba(c, a=255):
    return (c[0], c[1], c[2], a)


def mix(c1, c2, t):
    n = min(len(c1), len(c2))
    return tuple(int(round(c1[i] + (c2[i] - c1[i]) * t)) for i in range(n))


def lerp(a, b, t):
    return a + (b - a) * t


def ease(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


class Pen:
    """ImageDraw com coordenadas em 'unidades base', escala e supersampling."""

    def __init__(self, w, h, scale=1.0, ss=SS):
        self.w, self.h, self.k = w, h, scale * ss
        self.out_size = (max(1, int(w * scale)), max(1, int(h * scale)))
        self.img = Image.new("RGBA", (int(w * self.k), int(h * self.k)), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.img)

    def P(self, pts):
        return [(x * self.k, y * self.k) for x, y in pts]

    def B(self, box):
        x0, y0, x1, y1 = box
        return [x0 * self.k, y0 * self.k, x1 * self.k, y1 * self.k]

    def W(self, w):
        return max(1, int(round(w * self.k)))

    def poly(self, pts, fill, outline=OUT, width=3):
        self.d.polygon(self.P(pts), fill=fill)
        if outline and width:
            p = self.P(pts)
            self.d.line(p + [p[0]], fill=outline, width=self.W(width), joint="curve")

    def ell(self, box, fill, outline=OUT, width=3):
        self.d.ellipse(self.B(box), fill=fill,
                       outline=outline if width else None, width=self.W(width) if width else 0)

    def rect(self, box, fill, outline=OUT, width=3, r=0):
        if r:
            self.d.rounded_rectangle(self.B(box), radius=r * self.k, fill=fill,
                                     outline=outline if width else None,
                                     width=self.W(width) if width else 0)
        else:
            self.d.rectangle(self.B(box), fill=fill,
                             outline=outline if width else None,
                             width=self.W(width) if width else 0)

    def line(self, pts, fill, width=3):
        self.d.line(self.P(pts), fill=fill, width=self.W(width), joint="curve")
        r = width / 2
        for x, y in (pts[0], pts[-1]):
            self.d.ellipse(self.B((x - r, y - r, x + r, y + r)), fill=fill)

    def capsule(self, a, b, width, fill, outline=OUT, ow=3):
        if outline:
            self.line([a, b], outline, width + 2 * ow)
        self.line([a, b], fill, width)

    def done(self):
        return self.img.resize(self.out_size, Image.LANCZOS)


def vgrad(w, h, stops):
    ys = np.linspace(0, 1, h)
    col = np.zeros((h, 3))
    pos = [s[0] for s in stops]
    for c in range(3):
        col[:, c] = np.interp(ys, pos, [s[1][c] for s in stops])
    arr = np.repeat(col[:, None, :], w, axis=1).astype(np.uint8)
    return Image.fromarray(arr, "RGB").convert("RGBA")


def radial(w, h, cx, cy, r, color, strength=1.0, power=2.0):
    y, x = np.ogrid[0:h, 0:w]
    d = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) / r
    a = (np.clip(1 - d, 0, 1) ** power) * strength * 255
    arr = np.zeros((h, w, 4), np.uint8)
    arr[..., 0], arr[..., 1], arr[..., 2] = color[0], color[1], color[2]
    arr[..., 3] = np.clip(a, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


def vignette(w, h, strength=0.55):
    y, x = np.ogrid[0:h, 0:w]
    d = np.sqrt(((x - w / 2) / (w / 2)) ** 2 + ((y - h / 2) / (h / 2)) ** 2) / 1.42
    a = np.clip((d - 0.45) / 0.55, 0, 1) ** 1.6 * strength * 255
    arr = np.zeros((h, w, 4), np.uint8)
    arr[..., 3] = a.astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


def with_alpha(img, a):
    if a >= 0.999:
        return img
    img = img.copy()
    alpha = img.getchannel("A").point(lambda v: int(v * a))
    img.putalpha(alpha)
    return img


def tint(img, color, amount):
    """Mistura a cor de um sprite com 'color' (perspectiva atmosférica, silhueta)."""
    arr = np.asarray(img).astype(np.float32)
    arr[..., :3] = arr[..., :3] * (1 - amount) + np.array(color[:3]) * amount
    return Image.fromarray(arr.astype(np.uint8), "RGBA")


def paste(base, spr, x, y, alpha=1.0):
    """Cola sprite RGBA com o canto superior esquerdo em (x, y), com recorte."""
    x, y = int(round(x)), int(round(y))
    if alpha < 0.999:
        spr = with_alpha(spr, alpha)
    sx0, sy0 = max(0, -x), max(0, -y)
    sx1 = min(spr.width, base.width - x)
    sy1 = min(spr.height, base.height - y)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    if (sx0, sy0, sx1, sy1) != (0, 0, spr.width, spr.height):
        spr = spr.crop((sx0, sy0, sx1, sy1))
    base.alpha_composite(spr, (x + sx0, y + sy0))


def soft_dot(r, color, core=0.35):
    size = int(r * 2 + 2)
    return radial(size, size, size / 2, size / 2, r, color, 1.0, power=1.2 + core)


# --------------------------------------------------------------------------
# Personagens
# --------------------------------------------------------------------------
SKIN = (244, 212, 180)
SKIN_SH = (222, 178, 146)


def draw_head(p, cx, cy, hair, iris, expr="neutral", blink=False, look=(0, 0),
              style="messy", seed=1, skin=SKIN):
    """Cabeça anime. cy = centro do rosto. Tamanho base ~ 180 x 250."""
    rnd = random.Random(seed)
    hair_dk = mix(hair, (20, 10, 8), 0.45)
    hair_lt = mix(hair, (255, 230, 190), 0.25)

    # cabelo de trás
    p.ell((cx - 98, cy - 140, cx + 98, cy + 40), rgba(hair_dk))
    # orelhas
    p.ell((cx - 94, cy - 15, cx - 72, cy + 35), rgba(skin))
    p.ell((cx + 72, cy - 15, cx + 94, cy + 35), rgba(skin))
    # rosto (oval + queixo fino)
    face = [(cx - 84, cy - 40), (cx - 86, cy - 90), (cx - 60, cy - 120), (cx, cy - 128),
            (cx + 60, cy - 120), (cx + 86, cy - 90), (cx + 84, cy - 40), (cx + 78, cy + 10),
            (cx + 44, cy + 78), (cx, cy + 102), (cx - 44, cy + 78), (cx - 78, cy + 10)]
    p.poly(face, rgba(skin))
    # sombra do cabelo sobre a testa
    p.poly([(cx - 82, cy - 60), (cx + 82, cy - 60), (cx + 80, cy - 40), (cx - 80, cy - 40)],
           rgba(SKIN_SH if skin == SKIN else mix(skin, (0, 0, 0), 0.15)), outline=None)

    # olhos
    ey = cy + 4
    for side in (-1, 1):
        ex = cx + side * 40
        if blink or expr == "laugh":
            if expr == "laugh":   # olhos fechados ^ ^
                p.line([(ex - 20, ey + 6), (ex, ey - 10), (ex + 20, ey + 6)], OUT, 5)
            else:
                p.line([(ex - 22, ey + 4), (ex, ey + 10), (ex + 22, ey + 4)], OUT, 5)
            continue
        h_top = -24 if expr != "stern" else -10
        p.ell((ex - 23, ey + h_top, ex + 23, ey + 26), (255, 255, 255, 255), outline=None)
        ix, iy = ex + look[0] * 5, ey + look[1] * 6
        p.ell((ix - 16, iy - 20, ix + 16, iy + 26), rgba(iris), outline=None)
        p.ell((ix - 12, iy - 6, ix + 12, iy + 24), rgba(mix(iris, (255, 240, 200), 0.35)), outline=None)
        p.ell((ix - 7, iy - 8, ix + 7, iy + 10), (25, 15, 12, 255), outline=None)
        p.ell((ix - 12, iy - 16, ix - 2, iy - 6), (255, 255, 255, 255), outline=None)
        p.ell((ix + 4, iy + 10, ix + 9, iy + 15), (255, 255, 255, 255), outline=None)
        if expr in ("shout", "admire"):     # brilho extra
            p.ell((ix + 3, iy - 14, ix + 10, iy - 7), (255, 255, 255, 255), outline=None)
        # pálpebra superior grossa + cílio
        p.line([(ex - 26, ey + h_top + 6),
                (ex, ey + h_top - 2), (ex + 26, ey + h_top + 4)], OUT, 6)
        p.line([(ex + side * 24, ey + h_top + 4), (ex + side * 31, ey + h_top - 2)], OUT, 4)
        if expr == "stern":
            p.poly([(ex - 27, ey + h_top - 4), (ex + 27, ey + h_top - 4),
                    (ex + 27, ey + h_top + 6), (ex - 27, ey + h_top + 6)], rgba(skin), outline=None)
            p.line([(ex - 26, ey + h_top + 4), (ex + 26, ey + h_top + 4)], OUT, 6)

    # sobrancelhas
    for side in (-1, 1):
        bx = cx + side * 40
        if expr in ("determined", "stern"):
            p.line([(bx - side * 26, cy - 42), (bx + side * 22, cy - 30)], rgba(hair_dk), 7)
        elif expr in ("shout", "admire", "dream", "laugh"):
            p.line([(bx - 22, cy - 46), (bx, cy - 52), (bx + 22, cy - 46)], rgba(hair_dk), 6)
        else:
            p.line([(bx - 22, cy - 40), (bx + 22, cy - 42)], rgba(hair_dk), 6)

    # nariz
    p.line([(cx + 2, cy + 34), (cx - 3, cy + 46)], mix(skin, (120, 70, 50), 0.6) + (255,), 3)
    # bochechas
    blush = mix(skin, (240, 120, 120), 0.35)
    if expr in ("dream", "admire", "shout", "laugh"):
        p.ell((cx - 66, cy + 30, cx - 40, cy + 42), rgba(blush), outline=None)
        p.ell((cx + 40, cy + 30, cx + 66, cy + 42), rgba(blush), outline=None)

    # boca
    my = cy + 66
    if expr in ("shout", "laugh"):
        p.poly([(cx - 24, my - 8), (cx + 24, my - 8), (cx + 14, my + 18), (cx, my + 24),
                (cx - 14, my + 18)], (110, 30, 35, 255), width=3)
        p.ell((cx - 11, my + 6, cx + 11, my + 20), (225, 105, 110, 255), outline=None)
        p.rect((cx - 20, my - 8, cx + 20, my - 2), (255, 255, 255, 255), outline=None)
    elif expr in ("smile", "dream", "admire"):
        p.line([(cx - 14, my - 2), (cx, my + 5), (cx + 14, my - 2)], OUT, 3)
    elif expr == "determined":
        p.line([(cx - 14, my + 2), (cx + 14, my + 2)], OUT, 4)
    elif expr == "stern":
        pass
    else:
        p.line([(cx - 10, my), (cx + 10, my)], OUT, 3)

    if style == "none":
        return
    # franja espetada
    top = [(cx - 96, cy + 14), (cx - 98, cy - 70), (cx - 60, cy - 128), (cx, cy - 145),
           (cx + 60, cy - 128), (cx + 98, cy - 70), (cx + 96, cy + 14)]
    zig = []
    n = 9
    for i in range(n + 1):
        t = i / n
        x = cx + 92 - t * 184
        base = cy - 36 + (abs(t - 0.5) * 2) ** 2 * 40
        dy = (rnd.uniform(18, 34) if i % 2 == 0 else rnd.uniform(-34, -18))
        if style == "short":
            dy *= 0.55
        zig.append((x, base + dy))
    p.poly(top + zig, rgba(hair))
    # pontas no topo
    spikes = [(-50, -126, -78, -158, -18, -140), (-8, -144, 22, -176, 38, -138),
              (40, -134, 82, -148, 70, -112)]
    if style == "messy":
        for a, b, c, d, e, f in spikes:
            p.poly([(cx + a, cy + b), (cx + c + rnd.uniform(-6, 6), cy + d), (cx + e, cy + f)],
                   rgba(hair))
    # brilho do cabelo
    p.poly([(cx - 52, cy - 106), (cx, cy - 122), (cx + 52, cy - 106), (cx + 46, cy - 96),
            (cx, cy - 110), (cx - 46, cy - 94)], rgba(hair_lt), outline=None)


def person(scale=1.0, expr="neutral", blink=False, pose="down", hair=(108, 66, 38),
           tunic=(200, 178, 136), pants=(96, 100, 112), iris=(150, 96, 52), style="messy",
           seed=1, look=(0, 0), flip=False):
    """Personagem de pé, base 400x900 (pés em y≈880)."""
    p = Pen(400, 900, scale)
    cx = 200
    tun_dk = mix(tunic, (60, 40, 30), 0.35)
    # sombra no chão
    p.ell((105, 858, 295, 894), (0, 0, 0, 70), outline=None)

    # pernas e botas
    p.rect((152, 560, 196, 830), rgba(pants))
    p.rect((204, 560, 248, 830), rgba(pants))
    p.rect((144, 800, 198, 872), (92, 62, 40, 255), r=12)
    p.rect((202, 800, 256, 872), (92, 62, 40, 255), r=12)

    def sleeve(a, b, w=34):
        p.capsule(a, b, w, rgba(tunic))

    def hand(x, y, r=17):
        p.ell((x - r, y - r, x + r, y + r), rgba(SKIN))

    # braço de trás (antes do tronco)
    if pose == "point":
        sleeve((150, 345), (175, 470))
        hand(185, 488)

    # tronco
    body = [(128, 330), (272, 330), (292, 610), (108, 610)]
    p.poly(body, rgba(tunic))
    p.poly([(200, 330), (272, 330), (292, 610), (230, 610)], rgba(mix(tunic, (0, 0, 0), 0.08)),
           outline=None)
    p.line([(128, 330), (108, 610), (292, 610), (272, 330)], OUT, 3)
    # remendos
    p.rect((146, 548, 178, 582), rgba(tun_dk), width=2)
    p.line([(150, 552), (174, 578)], rgba(mix(tun_dk, (0, 0, 0), 0.3)), 2)
    p.rect((236, 400, 262, 428), rgba(mix(tunic, (120, 90, 60), 0.4)), width=2)
    # gola
    p.poly([(172, 330), (228, 330), (200, 380)], rgba(SKIN_SH), width=2)
    # cinto
    p.rect((112, 500, 288, 526), (100, 64, 40, 255))
    p.rect((188, 498, 212, 528), (190, 160, 90, 255), width=2)

    # pescoço
    p.rect((180, 290, 220, 338), rgba(SKIN_SH), width=2)

    # braços
    if pose == "down":
        sleeve((138, 345), (112, 540))
        sleeve((262, 345), (288, 540))
        hand(110, 560)
        hand(290, 560)
    elif pose == "wood":
        sleeve((138, 345), (118, 450))
        sleeve((262, 345), (282, 450))
        for i, y in enumerate((432, 462, 492)):
            x0 = 78 + (i % 2) * 14
            p.rect((x0, y, x0 + 250, y + 30), (128, 84, 50, 255), r=14)
            p.ell((x0 + 232, y + 1, x0 + 258, y + 29), (200, 160, 110, 255), width=2)
            p.line([(x0 + 40, y + 12), (x0 + 120, y + 14)], (90, 58, 36, 255), 2)
        hand(126, 468)
        hand(276, 468)
    elif pose == "sword":
        sleeve((138, 345), (112, 540))
        hand(110, 560)
        sleeve((262, 345), (276, 470))
        # espada de madeira apontada para cima
        p.capsule((262, 500), (350, 120), 26, (176, 132, 82, 255))
        p.line([(268, 470), (345, 140)], (206, 166, 112, 255), 4)
        p.capsule((226, 478), (306, 500), 14, (120, 80, 48, 255))
        hand(268, 486, 19)
    elif pose == "point":
        sleeve((262, 345), (360, 395))
        hand(374, 400)
        p.capsule((384, 398), (410, 396), 10, rgba(SKIN))

    draw_head(p, cx, 190, hair, iris, expr, blink, look, style, seed)
    img = p.done()
    return img.transpose(Image.FLIP_LEFT_RIGHT) if flip else img


def old_master(scale=1.0, blink=False, glint=False):
    """O velho espadachim: manto escuro, cabelo e barba brancos, cicatriz."""
    p = Pen(460, 980, scale)
    cx = 230
    cloak = (46, 42, 50)
    cloak_lt = (72, 66, 78)
    p.ell((90, 930, 370, 975), (0, 0, 0, 80), outline=None)
    # manto
    p.poly([(120, 300), (340, 300), (420, 955), (40, 955)], rgba(cloak))
    p.poly([(120, 300), (200, 300), (150, 955), (40, 955)], rgba(cloak_lt), outline=None)
    p.line([(120, 300), (40, 955)], OUT, 3)
    # rasgos na barra
    for x in range(60, 400, 48):
        p.poly([(x, 955), (x + 24, 925), (x + 48, 955)], (30, 26, 32, 255), outline=None)
    # túnica interna
    p.poly([(190, 330), (270, 330), (290, 950), (170, 950)], (70, 58, 50, 255))
    p.rect((168, 560, 292, 590), (90, 60, 38, 255))
    # espada embainhada ao lado
    p.rect((338, 520, 362, 930), (60, 40, 30, 255), r=6)
    p.rect((300, 500, 400, 520), (120, 110, 100, 255), r=4)
    p.rect((340, 430, 360, 502), (90, 60, 40, 255))
    p.ell((334, 410, 366, 440), (150, 140, 120, 255))
    # mão no pomo
    p.ell((322, 450, 378, 504), (214, 176, 140, 255))
    p.capsule((300, 340), (340, 460), 40, rgba(cloak))
    # pescoço / capuz caído
    p.ell((130, 260, 330, 360), rgba(cloak))
    # cabelo comprido branco atrás
    p.poly([(132, 130), (328, 130), (346, 250), (330, 330), (302, 300), (280, 342), (252, 312),
            (208, 340), (180, 300), (152, 336), (114, 250)], (206, 206, 210, 255))
    skin = (218, 182, 146)
    draw_head(p, cx, 190, (220, 220, 224), (120, 130, 140), "stern", blink, (0, 0),
              "none", 3, skin)
    # cabelo branco por cima (penteado para trás)
    p.poly([(132, 170), (138, 90), (180, 58), (230, 50), (280, 58), (322, 90), (328, 170),
            (310, 120), (270, 92), (230, 86), (190, 92), (150, 120)], (226, 226, 230, 255))
    # barba
    p.poly([(146, 205), (160, 260), (196, 300), (230, 330), (264, 300), (300, 260), (314, 205),
            (290, 250), (262, 262), (230, 258), (198, 262), (170, 250)], (222, 222, 226, 255))
    p.line([(204, 252), (230, 246), (256, 252)], (180, 180, 186, 255), 5)   # bigode
    # rugas e cicatriz
    p.line([(160, 150), (180, 148)], (150, 110, 90, 255), 2)
    p.line([(280, 148), (300, 150)], (150, 110, 90, 255), 2)
    p.line([(166, 160), (210, 236)], (150, 70, 60, 255), 5)
    p.line([(168, 164), (208, 232)], (220, 140, 130, 255), 2)
    if glint:
        for ex in (190, 270):
            p.poly([(ex, 182), (ex + 6, 194), (ex, 206), (ex - 6, 194)], (255, 240, 200, 255),
                   outline=None)
    return p.done()


def knight_on_horse(phase=0.0, scale=1.0, horse=(236, 230, 220), cloth=(40, 62, 120),
                    plume=(190, 40, 40)):
    """Cavaleiro de perfil virado para a esquerda. phase em [0,1) = ciclo da marcha."""
    p = Pen(700, 720, scale)
    a = phase * 2 * math.pi
    gold = (214, 172, 72, 255)
    steel = (176, 182, 196, 255)
    steel_dk = (112, 118, 136, 255)
    horse_dk = mix(horse, (60, 50, 50), 0.35)
    p.ell((150, 660, 560, 700), (0, 0, 0, 70), outline=None)

    def leg(x, y, ang, col):
        kx, ky = x + math.sin(ang) * 95, y + math.cos(ang) * 95
        ang2 = ang - abs(math.sin(ang)) * 0.9 if ang > 0 else ang * 0.5
        fx, fy = kx + math.sin(ang2) * 120, ky + math.cos(ang2) * 120
        p.capsule((x, y), (kx, ky), 34, rgba(col))
        p.capsule((kx, ky), (fx, fy), 24, rgba(col))
        p.rect((fx - 16, fy - 6, fx + 18, fy + 16), (50, 40, 36, 255), r=4)

    # patas do fundo (mais escuras)
    leg(250, 440, 0.45 * math.sin(a + math.pi), horse_dk)
    leg(470, 440, 0.45 * math.sin(a), horse_dk)
    # cauda
    sw = math.sin(a * 2) * 10
    p.poly([(520, 330), (590 + sw, 380), (600 + sw, 500), (560 + sw, 470), (530, 400)],
           (180, 170, 160, 255))
    # corpo
    p.ell((180, 300, 540, 470), rgba(horse))
    # pescoço e cabeça
    p.poly([(250, 350), (180, 210), (150, 170), (190, 150), (250, 210), (300, 330)], rgba(horse))
    p.poly([(150, 170), (120, 160), (70, 230), (64, 262), (96, 272), (150, 230), (200, 196)],
           rgba(horse))
    p.ell((122, 188, 138, 204), (30, 20, 20, 255), outline=None)
    p.poly([(160, 160), (172, 120), (186, 158)], rgba(horse))
    # crina
    p.poly([(186, 150), (260, 200), (300, 300), (284, 300), (236, 214), (176, 168)],
           (150, 140, 130, 255), width=2)
    # rédea
    p.line([(110, 230), (300, 250)], (90, 50, 30, 255), 4)
    # patas da frente
    leg(270, 440, 0.45 * math.sin(a), horse)
    leg(490, 440, 0.45 * math.sin(a + math.pi), horse)
    # manta real
    p.poly([(230, 300), (500, 300), (520, 470), (440, 500), (300, 500), (220, 470)],
           rgba(cloth))
    p.line([(220, 470), (300, 500), (440, 500), (520, 470)], gold, 8)
    p.ell((340, 360, 400, 430), gold, width=3)
    p.poly([(370, 372), (388, 395), (370, 418), (352, 395)], rgba(cloth), outline=None)

    # cavaleiro
    p.capsule((380, 330), (360, 470), 40, steel)                       # perna
    p.rect((340, 450, 384, 486), steel_dk, r=6)
    p.poly([(330, 170), (410, 170), (420, 330), (320, 330)], steel)   # tronco
    p.poly([(370, 170), (410, 170), (420, 330), (376, 330)], steel_dk, outline=None)
    p.line([(342, 180), (336, 320)], (240, 244, 255, 255), 6)         # reflexo
    p.rect((316, 300, 424, 330), (90, 60, 40, 255))
    # capa
    p.poly([(400, 175), (470, 200), (500 + sw, 380), (430, 360)], (150, 30, 40, 255))
    # escudo
    p.poly([(402, 220), (470, 220), (466, 300), (436, 340), (406, 300)], rgba(cloth))
    p.line([(402, 220), (470, 220), (466, 300), (436, 340), (406, 300), (402, 220)], gold, 5)
    p.poly([(436, 240), (450, 270), (436, 300), (422, 270)], gold, outline=None)
    # elmo
    p.rect((328, 82, 400, 176), steel, r=26)
    p.rect((328, 118, 368, 130), (30, 30, 40, 255), outline=None)
    p.line([(344, 92), (340, 160)], (240, 244, 255, 255), 5)
    p.poly([(372, 84), (420, 40 + sw), (470, 70 + sw), (430, 90), (396, 96)], rgba(plume))
    # braço + lança com flâmula
    p.capsule((350, 200), (300, 270), 32, steel)
    p.line([(330, 300), (60, 10)], (120, 90, 60, 255), 8)
    p.poly([(60, 10), (48, -4), (74, 4)], steel)
    fl = math.sin(a * 2) * 8
    p.poly([(84, 40), (150, 52 + fl), (126, 72 + fl), (156, 92 + fl), (104, 86)], gold, width=2)
    return p.done()


# --------------------------------------------------------------------------
# Cenários
# --------------------------------------------------------------------------
def castle(p, cx, base, s, col, roof, light, lit_windows=True):
    """Castelo medieval simples, iluminado pela esquerda."""
    dk = mix(col, (0, 0, 0), 0.25)
    w = 2 if s > 0.6 else 1

    def tower(x, wdt, hgt, cone=True):
        p.rect((x - wdt / 2, base - hgt, x + wdt / 2, base), rgba(col), width=w)
        p.rect((x - wdt / 2, base - hgt, x - wdt / 2 + wdt * 0.28, base), rgba(light),
               outline=None)
        p.rect((x + wdt * 0.2, base - hgt, x + wdt / 2, base), rgba(dk), outline=None)
        if cone:
            p.poly([(x - wdt * 0.62, base - hgt), (x, base - hgt - wdt * 1.25),
                    (x + wdt * 0.62, base - hgt)], rgba(roof), width=w)
        else:
            for i in range(3):
                bx = x - wdt / 2 + i * wdt / 2.5
                p.rect((bx, base - hgt - wdt * 0.18, bx + wdt / 5, base - hgt), rgba(col),
                       width=w)
        for j in range(2):
            wy = base - hgt * (0.35 + 0.3 * j)
            p.rect((x - wdt * 0.08, wy, x + wdt * 0.08, wy + wdt * 0.22),
                   (255, 200, 120, 255) if (lit_windows and j == 0) else (40, 30, 30, 255),
                   outline=None)

    # muralha
    p.rect((cx - 240 * s, base - 170 * s, cx + 240 * s, base), rgba(col), width=w)
    p.rect((cx - 240 * s, base - 170 * s, cx - 150 * s, base), rgba(light), outline=None)
    for i in range(12):
        bx = cx - 240 * s + i * 40 * s
        p.rect((bx, base - 196 * s, bx + 22 * s, base - 170 * s), rgba(col), width=w)
    p.rect((cx - 30 * s, base - 90 * s, cx + 30 * s, base), (30, 24, 26, 255), outline=None,
           r=28 * s)
    # torres
    tower(cx - 120 * s, 70 * s, 300 * s)
    tower(cx + 120 * s, 70 * s, 280 * s)
    tower(cx, 120 * s, 380 * s, cone=False)
    tower(cx, 56 * s, 560 * s)
    tower(cx - 250 * s, 86 * s, 250 * s)
    tower(cx + 250 * s, 86 * s, 240 * s)
    # bandeira
    p.line([(cx, base - 630 * s), (cx, base - 700 * s)], (60, 50, 50, 255), max(1, 4 * s))
    p.poly([(cx, base - 700 * s), (cx + 50 * s, base - 688 * s), (cx, base - 672 * s)],
           (170, 40, 40, 255), outline=None)


def house(p, x, base, w, h, fog=(0, 0, 0), f=0.0, lit=True, seed=0):
    rnd = random.Random(seed)
    wall = mix((150, 112, 78), fog, f)
    wall_dk = mix((110, 80, 56), fog, f)
    roof = mix((168, 136, 80), fog, f)
    roof_dk = mix((120, 94, 56), fog, f)
    lw = max(1, 3 * (1 - f))
    p.rect((x, base - h, x + w, base), rgba(wall), width=lw)
    p.rect((x + w * 0.7, base - h, x + w, base), rgba(wall_dk), outline=None)
    for i in range(1, 4):
        p.line([(x + w * i / 4, base - h + 4), (x + w * i / 4, base - 2)], rgba(wall_dk), 2)
    # porta e janela
    p.rect((x + w * 0.15, base - h * 0.62, x + w * 0.38, base), rgba(mix((60, 40, 30), fog, f)),
           width=lw)
    win = (255, 196, 110) if lit and rnd.random() < 0.7 else (50, 40, 36)
    p.rect((x + w * 0.55, base - h * 0.7, x + w * 0.78, base - h * 0.4), rgba(mix(win, fog, f * 0.6)),
           width=lw)
    # telhado de palha
    pts = [(x - w * 0.14, base - h + 6), (x + w * 0.22, base - h - h * 0.75),
           (x + w * 0.78, base - h - h * 0.75), (x + w * 1.14, base - h + 6)]
    p.poly(pts, rgba(roof), width=lw)
    p.poly([(x + w * 0.5, base - h - h * 0.75), (x + w * 0.78, base - h - h * 0.75),
            (x + w * 1.14, base - h + 6), (x + w * 0.62, base - h + 6)], rgba(roof_dk),
           outline=None)
    for i in range(6):
        t = (i + 0.5) / 6
        p.line([(x - w * 0.1 + t * w * 1.2, base - h), (x + w * 0.25 + t * w * 0.5,
                base - h - h * 0.7)], rgba(mix(roof_dk, (0, 0, 0), 0.1)), 2)


def hills(p, y, amp, col, seed, step=60, outline=None):
    rnd = random.Random(seed)
    pts = [(0, WH)]
    ph = rnd.uniform(0, 6)
    for x in range(0, WW + step, step):
        yy = y + math.sin(x / 260 + ph) * amp + math.sin(x / 97 + ph * 2) * amp * 0.3
        pts.append((x, yy))
    pts.append((WW, WH))
    p.poly(pts, rgba(col), outline=outline, width=2 if outline else 0)


def clouds(img, color, seed, n=7, ymin=100, ymax=700, alpha=170):
    rnd = random.Random(seed)
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for _ in range(n):
        cx, cy = rnd.uniform(-100, WW + 100), rnd.uniform(ymin, ymax)
        for _ in range(6):
            rx, ry = rnd.uniform(80, 200), rnd.uniform(30, 60)
            ox, oy = rnd.uniform(-150, 150), rnd.uniform(-25, 25)
            d.ellipse((cx + ox - rx, cy + oy - ry, cx + ox + rx, cy + oy + ry),
                      fill=rgba(color, alpha))
    layer = layer.filter(ImageFilter.GaussianBlur(14))
    img.alpha_composite(layer)


def light_rays(w, h, cx, cy, color, n=9, seed=4, alpha=40):
    rnd = random.Random(seed)
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for i in range(n):
        ang = math.radians(rnd.uniform(40, 140))
        spread = math.radians(rnd.uniform(2, 5))
        L = 2600
        pts = [(cx, cy), (cx + math.cos(ang - spread) * L, cy + math.sin(ang - spread) * L),
               (cx + math.cos(ang + spread) * L, cy + math.sin(ang + spread) * L)]
        d.polygon(pts, fill=rgba(color, alpha))
    return layer.filter(ImageFilter.GaussianBlur(18))


def mist_strip(seed, color=(240, 232, 225), alpha=110, height=420):
    rnd = random.Random(seed)
    w = W * 2
    layer = Image.new("RGBA", (w, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for _ in range(26):
        cx, cy = rnd.uniform(0, w), rnd.uniform(height * 0.3, height * 0.7)
        rx, ry = rnd.uniform(150, 320), rnd.uniform(30, 70)
        for dx in (-w, 0, w):
            d.ellipse((cx + dx - rx, cy - ry, cx + dx + rx, cy + ry), fill=rgba(color, alpha))
    return layer.filter(ImageFilter.GaussianBlur(30))


def street_bg(sky_stops, sun, sun_col, castle_cfg, fog, seed=1, lit=True, road_col=(150, 122, 90)):
    """Rua de vila em perspectiva com castelo ao fundo."""
    bg = vgrad(WW, WH, sky_stops)
    bg.alpha_composite(radial(WW, WH, sun[0], sun[1], 700, sun_col, 0.85))
    clouds(bg, mix(sun_col, (255, 255, 255), 0.4), seed, n=6, ymin=150, ymax=650, alpha=120)
    p = Pen(WW, WH)
    hills(p, 980, 40, mix((110, 120, 140), fog, 0.5), seed + 1)
    cx, base, s = castle_cfg
    p.poly([(cx - 420, base + 250), (cx - 260, base - 10), (cx + 260, base - 10),
            (cx + 420, base + 250)], rgba(mix((90, 100, 90), fog, 0.55)), outline=None)
    castle(p, cx, base, s, mix((150, 146, 150), fog, 0.45), mix((90, 70, 80), fog, 0.4),
           mix((215, 200, 185), fog, 0.3), lit)
    hills(p, 1180, 30, mix((96, 110, 80), fog, 0.35), seed + 2)
    bg.alpha_composite(p.done())

    p = Pen(WW, WH)
    # estrada
    p.poly([(WW / 2 - 40, 1200), (WW / 2 + 40, 1200), (WW + 200, WH), (-200, WH)],
           rgba(road_col), outline=None)
    p.poly([(WW / 2, 1200), (WW / 2 + 40, 1200), (WW + 200, WH), (WW / 2 + 260, WH)],
           rgba(mix(road_col, (60, 40, 30), 0.2)), outline=None)
    rnd = random.Random(seed)
    for _ in range(60):
        y = rnd.uniform(1260, WH)
        t = (y - 1200) / (WH - 1200)
        x = WW / 2 + rnd.uniform(-1, 1) * (40 + t * 600)
        r = 3 + t * 10
        p.ell((x - r * 1.6, y - r, x + r * 1.6, y + r), rgba(mix(road_col, (80, 60, 45), 0.5)),
              outline=None)
    # casas dos dois lados, de trás para a frente
    rows = [(1230, 0.25, 0.75), (1300, 0.40, 0.55), (1420, 0.62, 0.32), (1620, 0.95, 0.12),
            (1900, 1.35, 0.0)]
    for i, (base_y, sc, f) in enumerate(rows):
        w, h = 260 * sc, 200 * sc
        off = (1 - (base_y - 1200) / (WH - 1200)) * 0 + (base_y - 1200) * 0.62
        house(p, WW / 2 - 90 - off - w, base_y, w, h, fog, f, lit, seed * 10 + i)
        house(p, WW / 2 + 90 + off, base_y + 20 * sc, w, h, fog, f, lit, seed * 10 + i + 50)
    bg.alpha_composite(p.done())
    return bg


# --------------------------------------------------------------------------
# Partículas
# --------------------------------------------------------------------------
class Particles:
    def __init__(self, n, kind, color, seed, area=(0, 0, W, H), size=(3, 8)):
        rnd = random.Random(seed)
        self.kind, self.area = kind, area
        self.items = []
        sprites = {}
        for _ in range(n):
            r = rnd.uniform(*size)
            key = round(r)
            if key not in sprites:
                if kind == "leaf":
                    lp = Pen(40, 40)
                    lp.ell((6, 14, 34, 26), rgba(color), width=1)
                    lp.line([(8, 20), (32, 20)], rgba(mix(color, (0, 0, 0), 0.3)), 1)
                    base = lp.done().resize((int(r * 4), int(r * 4)), Image.LANCZOS)
                    sprites[key] = [base.rotate(a, expand=True) for a in range(0, 360, 30)]
                else:
                    sprites[key] = [soft_dot(r, color)]
            self.items.append(dict(x=rnd.uniform(0, 1), y=rnd.uniform(0, 1),
                                   vx=rnd.uniform(-0.01, 0.01), vy=rnd.uniform(0.01, 0.04),
                                   ph=rnd.uniform(0, 6.28), sp=sprites[key],
                                   fl=rnd.uniform(0.5, 1.5)))

    def draw(self, img, t, alpha=1.0):
        x0, y0, x1, y1 = self.area
        for it in self.items:
            if self.kind == "leaf":
                x = (it["x"] + t * (0.035 + it["vx"]) + 0.03 * math.sin(t * it["fl"] + it["ph"])) % 1
                y = (it["y"] + t * it["vy"] * 1.4) % 1
                spr = it["sp"][int((t * 3 * it["fl"] + it["ph"]) * 2) % len(it["sp"])]
                a = alpha
            elif self.kind == "ember":     # sobem
                x = (it["x"] + 0.02 * math.sin(t * it["fl"] + it["ph"])) % 1
                y = (it["y"] - t * it["vy"] * 0.8) % 1
                spr = it["sp"][0]
                a = alpha * (0.5 + 0.5 * math.sin(t * 3 * it["fl"] + it["ph"]))
            else:                           # poeira flutuante / vagalumes
                x = (it["x"] + t * it["vx"] + 0.02 * math.sin(t * 0.5 * it["fl"] + it["ph"])) % 1
                y = (it["y"] - t * it["vy"] * 0.25) % 1
                spr = it["sp"][0]
                a = alpha * (0.45 + 0.55 * math.sin(t * 1.5 * it["fl"] + it["ph"]) ** 2)
            paste(img, spr, x0 + x * (x1 - x0), y0 + y * (y1 - y0), a)


# --------------------------------------------------------------------------
# Cenas
# --------------------------------------------------------------------------
class Scene:
    kb = (1.0, 1.08, (0.5, 0.5), (0.5, 0.48))   # zoom inicial/final, centro inicial/final

    def __init__(self, dur):
        self.dur = dur
        self.vig = vignette(W, H, 0.5)

    def camera(self, t):
        z0, z1, c0, c1 = self.kb
        u = ease(t / self.dur)
        z = lerp(z0, z1, u)
        cx = lerp(c0[0], c1[0], u) * WW
        cy = lerp(c0[1], c1[1], u) * WH
        cw, ch = W / z, H / z
        x0 = min(max(cx - cw / 2, 0), WW - cw)
        y0 = min(max(cy - ch / 2, 0), WH - ch)
        return (x0, y0, x0 + cw, y0 + ch)

    def world(self, t):
        raise NotImplementedError

    def screen(self, img, t):
        pass

    def render(self, t):
        world = self.world(t)
        frame = world.resize((W, H), Image.BILINEAR, box=self.camera(t))
        self.screen(frame, t)
        frame.alpha_composite(self.vig)
        return frame


def blink_at(t, seed=0, every=3.7):
    ph = (t + seed * 1.3) % every
    return ph < 0.13


class Scene1(Scene):
    """Um mundo de desigualdade: castelo ao nascer do sol sobre a vila pobre."""
    kb = (1.0, 1.1, (0.5, 0.62), (0.5, 0.45))

    def __init__(self, dur):
        super().__init__(dur)
        fog = (226, 190, 170)
        bg = vgrad(WW, WH, [(0, (52, 60, 104)), (0.22, (150, 120, 160)), (0.38, (246, 180, 150)),
                            (0.48, (255, 214, 160)), (0.6, (226, 196, 176)), (1, (190, 170, 150))])
        bg.alpha_composite(radial(WW, WH, 610, 900, 760, (255, 220, 150), 0.95))
        clouds(bg, (250, 196, 190), 11, n=8, ymin=200, ymax=760, alpha=150)
        p = Pen(WW, WH)
        hills(p, 930, 50, mix((120, 120, 160), fog, 0.45), 3)
        p.poly([(140, 1280), (380, 960), (520, 900), (720, 900), (880, 980), (1120, 1280)],
               rgba(mix((92, 104, 92), fog, 0.35)), outline=None)
        castle(p, 620, 940, 1.15, mix((150, 146, 152), fog, 0.3), mix((96, 74, 86), fog, 0.3),
               mix((236, 214, 196), fog, 0.2))
        hills(p, 1240, 34, mix((100, 112, 86), fog, 0.4), 5)
        bg.alpha_composite(p.done())
        self.rays = light_rays(WW, WH, 610, 860, (255, 230, 170), n=11, alpha=46)

        p = Pen(WW, WH)
        # estrada sinuosa
        road = [(560, 1260), (640, 1260), (700, 1420), (600, 1600), (760, 1800), (900, WH),
                (420, WH), (420, 1800), (300, 1600), (480, 1420)]
        p.poly(road, (166, 136, 104, 255), outline=None)
        rnd = random.Random(2)
        rows = [(1300, 0.28, 0.65), (1380, 0.4, 0.5), (1480, 0.55, 0.35), (1620, 0.78, 0.2),
                (1820, 1.05, 0.08), (2080, 1.4, 0.0)]
        for ri, (by, sc, f) in enumerate(rows):
            x = -120 + rnd.uniform(0, 80)
            while x < WW:
                w = 230 * sc * rnd.uniform(0.85, 1.15)
                h = 180 * sc * rnd.uniform(0.85, 1.1)
                # deixa a estrada livre
                road_x = {0: (530, 670), 1: (480, 700), 2: (430, 720), 3: (330, 690),
                          4: (380, 820), 5: (400, 920)}[ri]
                if not (x + w > road_x[0] and x < road_x[1]):
                    house(p, x, by + rnd.uniform(-10, 10) * sc, w, h, fog, f, True,
                          rnd.randint(0, 999))
                x += w * rnd.uniform(1.35, 1.7)
        bg.alpha_composite(p.done())
        self.bg = bg
        self.mist = mist_strip(7, (250, 236, 230), 70)
        self.mist2 = mist_strip(8, (250, 236, 230), 50)
        self.dust = Particles(40, "dust", (255, 230, 170), 1, size=(2, 5))
        bp = Pen(60, 30)
        bp.line([(4, 18), (30, 10), (56, 18)], (50, 40, 50, 255), 3)
        bp2 = Pen(60, 30)
        bp2.line([(4, 8), (30, 14), (56, 8)], (50, 40, 50, 255), 3)
        self.bird = [bp.done(), bp2.done()]

    def world(self, t):
        img = self.bg.copy()
        img.alpha_composite(with_alpha(self.rays, 0.7 + 0.3 * math.sin(t * 0.6)))
        for i in range(5):
            bx = (200 + i * 60 + t * 40) % (WW + 300) - 150
            by = 560 + i * 25 + math.sin(t * 2 + i) * 8
            paste(img, self.bird[int(t * 4 + i) % 2], bx, by)
        paste(img, self.mist, -(t * 18) % W - W * 0.5, 1120)
        paste(img, self.mist2, -(t * 30 + 400) % W - W * 0.5, 1500)
        return img

    def screen(self, img, t):
        self.dust.draw(img, t, 0.7)


class Scene2(Scene):
    """O garoto sem brasão: Kael carrega lenha e sonha acordado."""
    kb = (1.0, 1.12, (0.5, 0.5), (0.56, 0.5))

    def __init__(self, dur):
        super().__init__(dur)
        bg = vgrad(WW, WH, [(0, (120, 150, 190)), (0.35, (236, 210, 170)), (0.5, (250, 226, 180)),
                            (1, (200, 180, 140))])
        bg.alpha_composite(radial(WW, WH, 950, 700, 600, (255, 230, 170), 0.9))
        clouds(bg, (255, 240, 230), 21, n=6, ymin=150, ymax=600)
        p = Pen(WW, WH)
        fog = (230, 214, 190)
        hills(p, 1050, 40, mix((120, 130, 150), fog, 0.5), 9)
        p.poly([(700, 1140), (860, 960), (1100, 960), (1260, 1140)],
               rgba(mix((100, 110, 100), fog, 0.5)), outline=None)
        castle(p, 980, 990, 0.45, mix((150, 146, 152), fog, 0.5), mix((96, 74, 86), fog, 0.5),
               mix((236, 214, 196), fog, 0.3))
        hills(p, 1180, 26, (120, 140, 90), 12)
        p.rect((0, 1300, WW, WH), (126, 146, 86, 255), outline=None)
        # casa grande do Kael
        house(p, -60, 1560, 560, 420, seed=3)
        # cerca
        for x in range(520, WW, 70):
            p.rect((x, 1500, x + 16, 1640), (130, 96, 64, 255), width=2)
        p.rect((500, 1530, WW, 1546), (130, 96, 64, 255), width=2)
        p.rect((500, 1590, WW, 1606), (130, 96, 64, 255), width=2)
        # tina de lavar roupa da mãe + varal
        p.ell((80, 1700, 300, 1760), (110, 80, 56, 255))
        p.ell((96, 1704, 284, 1740), (170, 200, 220, 255), width=2)
        p.line([(40, 1250), (520, 1290)], (90, 70, 60, 255), 3)
        for i, c in enumerate([(230, 220, 200), (180, 190, 210), (210, 180, 160)]):
            x = 90 + i * 140
            p.poly([(x, 1256 + i * 11), (x + 90, 1263 + i * 11), (x + 80, 1380 + i * 11),
                    (x + 10, 1374 + i * 11)], rgba(c), width=2)
        rnd = random.Random(5)
        for _ in range(140):
            x, y = rnd.uniform(0, WW), rnd.uniform(1320, WH)
            h = 10 + (y - 1300) / 30
            p.line([(x, y), (x + rnd.uniform(-4, 4), y - h)], (96, 120, 66, 255), 2)
        bg.alpha_composite(p.done())
        self.bg = bg
        self.kael = {b: person(1.22, "dream", b, "wood", look=(0.6, -1)) for b in (False, True)}
        gk = knight_on_horse(0.2, 0.9)
        gk = tint(gk, (255, 226, 150), 0.75)
        self.ghost = gk.filter(ImageFilter.GaussianBlur(2))
        self.ghost_glow = radial(700, 700, 350, 350, 340, (255, 230, 160), 0.6)
        self.leaves = Particles(14, "leaf", (190, 140, 60), 3, size=(5, 9))
        self.dust = Particles(30, "dust", (255, 240, 190), 4, size=(2, 4))

    def world(self, t):
        img = self.bg.copy()
        # "sonho": o cavaleiro aparece no céu no final da cena
        dream = ease((t - (self.dur - 9)) / 3) * (1 - ease((t - self.dur + 0.3) / 0.6))
        if dream > 0:
            paste(img, self.ghost_glow, 380, 220, dream)
            paste(img, self.ghost, 380, 220 + math.sin(t) * 10, dream * 0.55)
        bob = math.sin(t * 2.2) * 3
        spr = self.kael[blink_at(t)]
        paste(img, spr, 600, 1880 - spr.height + bob)
        return img

    def screen(self, img, t):
        self.leaves.draw(img, t)
        self.dust.draw(img, t, 0.6)


class Scene3(Scene):
    """O sonho impossível: cavaleiros atravessam a vila; Kael os admira."""
    kb = (1.0, 1.06, (0.5, 0.52), (0.5, 0.5))

    def __init__(self, dur, fala_win, laugh_t):
        super().__init__(dur)
        self.fala_win, self.laugh_t = fala_win, laugh_t
        self.bg = street_bg([(0, (110, 140, 180)), (0.35, (240, 206, 150)), (0.5, (250, 220, 170)),
                             (1, (190, 160, 120))], (610, 820), (255, 220, 150),
                            (610, 1000, 0.7), (230, 205, 170), seed=3)
        self.rays = light_rays(WW, WH, 610, 800, (255, 230, 170), n=8, alpha=40)
        cloths = [(40, 62, 120), (120, 30, 40), (40, 62, 120), (30, 90, 70), (120, 30, 40)]
        self.knights = [[knight_on_horse(i / 12, 0.78, cloth=c) for i in range(12)] for c in cloths]
        self.kael = {b: person(1.55, "admire", b, "down", look=(-1, -0.5)) for b in (False, True)}
        # close-up do grito
        self.kael_cu = person(2.7, "shout", False, "down", look=(0, 0))
        self.kael_cu_b = person(2.7, "shout", True, "down", look=(0, 0))
        self.cu_bg = self._speed_bg()
        self.dust = Particles(40, "dust", (255, 230, 170), 5, size=(2, 5))
        self.sparkle = self._sparkle()
        f = ImageFont.truetype(FONT_SANS, 120)
        self.haha = []
        for txt in ("HA", "HA HA", "HAHA!"):
            l, tt, r, b = f.getbbox(txt, stroke_width=8)
            im = Image.new("RGBA", (r + 20, b + 20), (0, 0, 0, 0))
            ImageDraw.Draw(im).text((10, 10), txt, font=f, fill=(255, 236, 120, 255),
                                    stroke_width=8, stroke_fill=(60, 20, 20, 255))
            self.haha.append(im)

    def _speed_bg(self):
        bg = vgrad(W, H, [(0, (255, 196, 90)), (0.5, (255, 236, 170)), (1, (240, 150, 70))])
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        rnd = random.Random(9)
        cx, cy = W / 2, 760
        for i in range(120):
            a = rnd.uniform(0, 2 * math.pi)
            r0 = rnd.uniform(380, 520)
            sp = rnd.uniform(0.004, 0.014)
            pts = [(cx + math.cos(a) * r0, cy + math.sin(a) * r0),
                   (cx + math.cos(a - sp) * 2400, cy + math.sin(a - sp) * 2400),
                   (cx + math.cos(a + sp) * 2400, cy + math.sin(a + sp) * 2400)]
            d.polygon(pts, fill=(255, 255, 255, rnd.randint(90, 200)))
        bg.alpha_composite(layer)
        return bg

    def _sparkle(self):
        p = Pen(80, 80)
        p.poly([(40, 0), (48, 32), (80, 40), (48, 48), (40, 80), (32, 48), (0, 40), (32, 32)],
               (255, 255, 255, 255), outline=None)
        return p.done()

    def in_closeup(self, t):
        a, b = self.fala_win
        return a - 0.15 <= t <= b + 0.6

    def world(self, t):
        img = self.bg.copy()
        img.alpha_composite(with_alpha(self.rays, 0.7 + 0.3 * math.sin(t * 0.5)))
        # procissão de cavaleiros (da direita para a esquerda), em loop
        speed, gap = 95, 470
        span = len(self.knights) * gap
        for i, frames in enumerate(self.knights):
            x = WW + 100 - ((t * speed + i * gap) % span)
            if -600 < x < WW + 50:
                ph = (t * 1.4 + i * 0.3) % 1
                spr = frames[int(ph * 12) % 12]
                bob = abs(math.sin(ph * 2 * math.pi)) * 8
                paste(img, spr, x, 1520 - spr.height - bob)
        spr = self.kael[blink_at(t, 1)]
        paste(img, spr, 620, WH - spr.height + 260 + math.sin(t * 2) * 3)
        return img

    def render(self, t):
        if not self.in_closeup(t):
            frame = super().render(t)
        else:
            a = self.fala_win[0]
            u = t - a
            frame = self.cu_bg.copy()
            rot = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            shake = math.sin(u * 40) * 6 * max(0, 1 - u / 1.0)
            spr = self.kael_cu_b if blink_at(t, 2, 4.4) else self.kael_cu
            paste(rot, spr, (W - spr.width) / 2 + shake, 160 + shake * 0.5)
            frame.alpha_composite(rot)
            for i, (sx, sy) in enumerate([(220, 330), (840, 430), (300, 900), (880, 820)]):
                s = 0.5 + 0.5 * math.sin(t * 6 + i * 1.7)
                sp = self.sparkle.resize((int(40 + 50 * s), int(40 + 50 * s)))
                paste(frame, sp, sx - sp.width / 2, sy - sp.height / 2, s)
            frame.alpha_composite(self.vig)
            # flash branco na entrada
            fl = max(0.0, 1 - (t - (a - 0.15)) / 0.35)
            if fl > 0:
                frame.alpha_composite(Image.new("RGBA", (W, H), (255, 255, 255, int(fl * 230))))
        # gargalhadas no fim da cena
        if t >= self.laugh_t:
            for i, (x, y, k) in enumerate([(80, 520, 0), (640, 700, 1), (180, 960, 2),
                                           (620, 380, 0)]):
                u = t - self.laugh_t - i * 0.35
                if u > 0:
                    pop = min(1.0, u / 0.18)
                    im = self.haha[k]
                    s = 0.6 + 0.4 * pop + 0.04 * math.sin(u * 14)
                    im = im.resize((int(im.width * s), int(im.height * s)))
                    paste(frame, im, x, y + math.sin(u * 9) * 6, min(1.0, pop))
        return frame

    def screen(self, img, t):
        self.dust.draw(img, t, 0.6)


class Scene4(Scene):
    """A realidade: os garotos riem; Kael aperta a espada de madeira."""
    kb = (1.02, 1.14, (0.47, 0.55), (0.6, 0.5))

    def __init__(self, dur, fala_end):
        super().__init__(dur)
        self.fala_end = fala_end
        self.bg = street_bg([(0, (120, 130, 160)), (0.35, (226, 190, 150)), (0.5, (236, 206, 170)),
                             (1, (170, 150, 120))], (900, 860), (255, 210, 140),
                            (900, 1010, 0.5), (220, 196, 170), seed=6, road_col=(140, 116, 90))
        self.castle_glow = radial(500, 500, 250, 250, 240, (255, 226, 150), 0.8)
        b1 = dict(hair=(160, 110, 50), tunic=(170, 160, 120), pants=(110, 96, 80),
                  iris=(90, 110, 60), style="short", seed=7)
        b2 = dict(hair=(60, 44, 36), tunic=(150, 140, 110), pants=(90, 90, 100),
                  iris=(80, 60, 40), style="messy", seed=11)
        self.boy1 = person(1.25, "laugh", False, "point", **b1)
        self.boy2 = person(1.1, "laugh", False, "down", **b2)
        self.kael = {(e, b): person(1.35, e, b, "sword", look=(-1, 0) if e == "neutral" else (0.4, -0.8))
                     for e in ("neutral", "determined") for b in (False, True)}
        self.dust = Particles(30, "dust", (255, 230, 170), 8, size=(2, 5))
        self.leaves = Particles(8, "leaf", (170, 120, 60), 9, size=(5, 8))

    def world(self, t):
        img = self.bg.copy()
        glow = ease((t - self.fala_end - 6) / 3)
        if glow > 0:
            paste(img, self.castle_glow, 650, 650, glow * (0.7 + 0.3 * math.sin(t * 2)))
        laugh = t < self.fala_end + 1.5
        j = math.sin(t * 18) * 6 if laugh else 0
        paste(img, self.boy2, 20, 1960 - self.boy2.height + abs(j))
        paste(img, self.boy1, 170, 2010 - self.boy1.height - abs(j))
        expr = "neutral" if t < self.fala_end else "determined"
        grip = self.fala_end <= t <= self.fala_end + 3
        shake = math.sin(t * 50) * 3 if grip else 0
        spr = self.kael[(expr, blink_at(t, 3))]
        paste(img, spr, 640 + shake, 2080 - spr.height)
        return img

    def screen(self, img, t):
        self.dust.draw(img, t, 0.5)
        self.leaves.draw(img, t)


class Scene5A(Scene):
    """O destino bate à porta: o velho espadachim chega ao entardecer."""
    kb = (1.0, 1.13, (0.5, 0.56), (0.5, 0.42))

    def __init__(self, dur):
        super().__init__(dur)
        self.vig = vignette(W, H, 0.75)
        self.bg = street_bg([(0, (40, 34, 70)), (0.3, (120, 70, 100)), (0.45, (230, 120, 80)),
                             (0.52, (250, 170, 100)), (1, (70, 50, 50))], (610, 1000),
                            (255, 150, 80), (880, 1020, 0.5), (120, 70, 80), seed=9,
                            road_col=(96, 74, 64))
        # escurece os primeiros planos (silhueta)
        shade = vgrad(WW, WH, [(0, (0, 0, 0)), (1, (0, 0, 0))])
        a = np.zeros((WH, WW), np.uint8)
        a[1150:, :] = np.linspace(0, 120, WH - 1150).astype(np.uint8)[:, None]
        shade.putalpha(Image.fromarray(a))
        self.bg.alpha_composite(shade)
        self.rim = radial(900, 1500, 450, 750, 600, (255, 150, 90), 0.35)
        self.master = {(b, g): tint(old_master(1.5, b, g), (60, 30, 40), 0.18)
                       for b in (False, True) for g in (False, True)}
        self.mist = mist_strip(12, (150, 100, 120), 120)
        self.fire = Particles(36, "ember", (255, 170, 80), 12, size=(2, 5))
        self.wind = Particles(10, "leaf", (110, 70, 50), 13, size=(5, 8))

    def world(self, t):
        img = self.bg.copy()
        paste(img, self.rim, 160, 500)
        g = 0.62 * self.dur < t < 0.62 * self.dur + 0.6
        spr = self.master[(blink_at(t, 5, 5.1), g)]
        paste(img, spr, (WW - spr.width) / 2, 2060 - spr.height)
        paste(img, self.mist, -(t * 25) % W - W * 0.5, 1750)
        return img

    def screen(self, img, t):
        self.fire.draw(img, t, 0.8)
        self.wind.draw(img, t)


class Scene5B(Scene):
    """O gancho: close na mão cheia de cicatrizes segurando a espada antiga."""
    kb = (1.0, 1.16, (0.5, 0.55), (0.5, 0.5))

    def __init__(self, dur):
        super().__init__(dur)
        self.vig = vignette(W, H, 0.85)
        bg = vgrad(WW, WH, [(0, (20, 18, 24)), (0.5, (50, 40, 34)), (1, (16, 14, 18))])
        bokeh = Image.new("RGBA", (WW, WH), (0, 0, 0, 0))
        d = ImageDraw.Draw(bokeh)
        rnd = random.Random(14)
        for _ in range(26):
            x, y, r = rnd.uniform(0, WW), rnd.uniform(0, WH), rnd.uniform(30, 110)
            c = rnd.choice([(255, 170, 80), (220, 120, 60), (255, 210, 140)])
            d.ellipse((x - r, y - r, x + r, y + r), fill=rgba(c, rnd.randint(30, 80)))
        bg.alpha_composite(bokeh.filter(ImageFilter.GaussianBlur(10)))
        bg.alpha_composite(radial(WW, WH, 610, 1150, 800, (255, 170, 90), 0.35))
        p = Pen(WW, WH)
        cx = 610
        # lâmina
        p.poly([(cx - 62, 1010), (cx - 50, 260), (cx, 80), (cx + 50, 260), (cx + 62, 1010)],
               (170, 176, 186, 255), width=4)
        p.poly([(cx, 80), (cx + 50, 260), (cx + 62, 1010), (cx, 1010)], (118, 124, 138, 255),
               outline=None)
        p.line([(cx, 160), (cx, 990)], (80, 84, 96, 255), 8)
        p.line([(cx - 30, 300), (cx - 38, 980)], (226, 232, 240, 255), 5)
        for y in (420, 640, 820):   # dentes / marcas de batalha
            p.poly([(cx + 52, y), (cx + 40, y + 10), (cx + 54, y + 20)], (40, 34, 40, 255),
                   outline=None)
        # guarda
        p.rect((cx - 300, 1000, cx + 300, 1056), (70, 62, 58, 255), r=20, width=4)
        p.ell((cx - 340, 990, cx - 270, 1066), (90, 80, 72, 255), width=4)
        p.ell((cx + 270, 990, cx + 340, 1066), (90, 80, 72, 255), width=4)
        for i in range(-4, 5):
            x = cx + i * 58
            p.line([(x - 18, 1012), (x + 18, 1044)], (140, 126, 110, 255), 3)
            p.line([(x - 18, 1044), (x + 18, 1012)], (140, 126, 110, 255), 3)
        # empunhadura
        p.rect((cx - 46, 1056, cx + 46, 1560), (96, 54, 36, 255), width=4)
        for y in range(1070, 1560, 34):
            p.line([(cx - 44, y), (cx + 44, y + 22)], (60, 34, 24, 255), 4)
        p.ell((cx - 70, 1540, cx + 70, 1680), (110, 98, 86, 255), width=5)
        p.ell((cx - 34, 1576, cx + 34, 1644), (70, 62, 58, 255), width=4)
        # mão (punho fechado)
        skin, sh, hl = (206, 150, 112, 255), (156, 102, 74, 255), (232, 182, 142, 255)
        p.poly([(690, 1060), (860, 1110), (980, 1400), (1120, 1700), (WW + 20, 1760),
                (WW + 20, 2000), (980, 2000), (800, 1520), (690, 1460)], skin, width=5)
        p.poly([(860, 1110), (980, 1400), (1120, 1700), (WW + 20, 1760), (WW + 20, 1850),
                (1060, 1760), (900, 1420)], sh, outline=None)
        p.poly([(980, 1800), (WW + 20, 1690), (WW + 20, WH), (1060, WH)], (50, 44, 52, 255),
               width=4)   # manga
        for i, y in enumerate((1090, 1180, 1270, 1360)):
            p.rect((470 + i * 8, y, 760, y + 92), skin, r=42, width=5)
            p.rect((476 + i * 8, y + 56, 740, y + 88), sh, r=30, outline=None)
            p.rect((486 + i * 8, y + 14, 548 + i * 8, y + 50), hl, r=16, width=3)   # unha
            p.line([(640, y + 20), (650, y + 70)], (150, 96, 70, 255), 3)        # dobra
        # polegar por cima
        p.capsule((800, 1110), (560, 1060), 84, skin, ow=5)
        p.rect((560, 1036, 630, 1084), hl, r=20, width=3)
        # cicatrizes
        p.line([(760, 1230), (900, 1420)], (140, 70, 60, 255), 6)
        p.line([(764, 1234), (896, 1414)], (240, 170, 150, 255), 2)
        p.line([(830, 1600), (940, 1520)], (140, 70, 60, 255), 6)
        p.line([(560, 1300), (690, 1340)], (150, 86, 70, 255), 4)
        bg.alpha_composite(p.done())
        self.bg = bg
        gl = Image.new("RGBA", (300, 120), (0, 0, 0, 0))
        ImageDraw.Draw(gl).ellipse((0, 30, 300, 90), fill=(255, 255, 255, 200))
        self.gleam = gl.filter(ImageFilter.GaussianBlur(14))
        self.star = Scene3._sparkle(self)
        self.fire = Particles(40, "ember", (255, 160, 70), 15, size=(2, 6))
        self.mask = Image.new("L", (WW, WH), 0)
        ImageDraw.Draw(self.mask).polygon([(548, 1010), (560, 260), (610, 80), (660, 260),
                                           (672, 1010)], fill=255)

    def world(self, t):
        img = self.bg.copy()
        # brilho que percorre a lâmina
        u = (t % 5) / 1.4
        if u <= 1:
            y = lerp(1000, 80, u)
            layer = Image.new("RGBA", (WW, WH), (0, 0, 0, 0))
            paste(layer, self.gleam, 460, y - 60)
            layer.putalpha(Image.composite(layer.getchannel("A"), Image.new("L", (WW, WH), 0),
                                           self.mask))
            img.alpha_composite(layer)
            if u > 0.85:
                s = (u - 0.85) / 0.15
                st = self.star.resize((int(60 + 120 * s),) * 2)
                paste(img, st, 610 - st.width / 2, 80 - st.height / 2, 1 - s * 0.5)
        return img

    def screen(self, img, t):
        self.fire.draw(img, t, 0.9)


# --------------------------------------------------------------------------
# Legendas e timeline
# --------------------------------------------------------------------------
def split_chunks(text, maxc=78):
    sents = [s.strip() for s in re.split(r"(?<=[.!?:])\s+", text) if s.strip()]
    out = []
    for s in sents:
        if len(s) <= maxc:
            out.append(s)
            continue
        parts = re.split(r"(?<=,)\s+", s)
        cur = ""
        for part in parts:
            if cur and len(cur) + 1 + len(part) > maxc:
                out.append(cur)
                cur = part
            else:
                cur = (cur + " " + part).strip()
        if cur:
            out.append(cur)
    final = []
    for c in out:   # quebra extra por palavras se ainda longo
        while len(c) > maxc + 20:
            cut = c.rfind(" ", 0, maxc)
            final.append(c[:cut])
            c = c[cut + 1:]
        final.append(c)
    return final


def detect_silences(audio):
    try:
        r = subprocess.run(["ffmpeg", "-i", audio, "-af", "silencedetect=n=-35dB:d=0.35",
                            "-f", "null", "-"], capture_output=True, text=True)
        st = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", r.stderr)]
        en = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", r.stderr)]
        return [(a + b) / 2 for a, b in zip(st, en)]
    except Exception:
        return []


def build_timeline(data, total, silences):
    """Retorna lista de cenas e de legendas (t0, t1, texto, falante)."""
    starts = SCENE_STARTS + [total]
    scenes, subs = [], []
    for i, c in enumerate(data["cenas"]):
        s0, s1 = starts[i], starts[i + 1]
        segs = [(x, None) for x in split_chunks(c["narracao"])]
        if "fala" in c:
            segs.append((c["fala"]["texto"], c["fala"]["personagem"]))
            segs += [(x, None) for x in split_chunks(c.get("narracao_final", ""))]
        a, b = s0 + 0.15, s1 - 0.7
        weights = [len(x) + 14 for x, _ in segs]
        tot = sum(weights)
        bounds = [a]
        acc = 0
        for wgt in weights[:-1]:
            acc += wgt
            guess = a + (b - a) * acc / tot
            near = [s for s in silences if abs(s - guess) < 1.4 and bounds[-1] + 0.8 < s < b - 0.8]
            bounds.append(min(near, key=lambda s: abs(s - guess)) if near else guess)
        bounds.append(b)
        info = dict(start=s0, end=s1, id=c["id"], titulo=c["titulo"], first=len(subs))
        for k, (txt, who) in enumerate(segs):
            subs.append((bounds[k], bounds[k + 1], txt, who))
            if who:
                info["fala"] = (bounds[k] - s0, bounds[k + 1] - s0)
                info["after_fala"] = bounds[k + 1] - s0
        if "fala" in c:
            info["last_seg"] = bounds[-2] - s0
        info["count"] = len(subs) - info["first"]
        scenes.append(info)
    return scenes, subs


def export_subs(info, subs, path):
    """Grava os tempos atuais num JSON fácil de editar à mão."""
    rows = []
    for n, (t0, t1, txt, who) in enumerate(subs):
        cena = next(i["id"] for i in info if i["first"] <= n < i["first"] + i["count"])
        row = {"n": n, "cena": cena, "inicio": round(t0, 2), "fim": round(t1, 2), "texto": txt}
        if who:
            row["falante"] = who
        rows.append(row)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False, indent=1)


def apply_subs_file(info, subs, path):
    """Se existir legendas.json, usa os tempos dele (e recalcula o que depende das falas)."""
    if not os.path.exists(path):
        return subs
    with open(path, encoding="utf-8") as fh:
        rows = json.load(fh)
    if len(rows) != len(subs):
        print(f"AVISO: {path} tem {len(rows)} legendas e o roteiro gera {len(subs)}; "
              "ignorando o arquivo. Apague-o e rode com --gerar-legendas.")
        return subs
    new = [(r["inicio"], r["fim"], r["texto"], r.get("falante")) for r in rows]
    for i in info:
        s0 = i["start"]
        mine = range(i["first"], i["first"] + i["count"])
        for n in mine:
            if new[n][3]:
                i["fala"] = (new[n][0] - s0, new[n][1] - s0)
                i["after_fala"] = new[n][1] - s0
                i["last_seg"] = new[mine[-1]][0] - s0
    return new


class SubtitleRenderer:
    def __init__(self):
        self.font = ImageFont.truetype(FONT_SANS, 50)
        self.font_fala = ImageFont.truetype(FONT_SANS, 58)
        self.font_who = ImageFont.truetype(FONT_SANS, 34)
        self.cache = {}

    def wrap(self, text, font, maxw=900):
        words, lines, cur = text.split(), [], ""
        for w_ in words:
            test = (cur + " " + w_).strip()
            if font.getlength(test) > maxw and cur:
                lines.append(cur)
                cur = w_
            else:
                cur = test
        lines.append(cur)
        return lines

    def image(self, text, who):
        key = (text, who)
        if key in self.cache:
            return self.cache[key]
        font = self.font_fala if who else self.font
        lines = self.wrap(text, font)
        lh = font.size + 16
        hh = lh * len(lines) + (54 if who else 0) + 20
        im = Image.new("RGBA", (W, hh), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        y = 10
        if who:
            tw = self.font_who.getlength(who)
            d.rounded_rectangle(((W - tw) / 2 - 20, y - 4, (W + tw) / 2 + 20, y + 44), 22,
                                fill=(170, 40, 40, 235))
            d.text((W / 2, y + 20), who, font=self.font_who, fill=(255, 255, 255, 255), anchor="mm")
            y += 54
        col = (255, 226, 110, 255) if who else (255, 255, 255, 255)
        for ln in lines:
            d.text((W / 2, y + lh / 2), ln, font=font, fill=col, anchor="mm",
                   stroke_width=6, stroke_fill=(20, 14, 12, 255))
            y += lh
        self.cache[key] = im
        return im

    def draw(self, frame, t, subs, center_y=1330):
        for t0, t1, txt, who in subs:
            if t0 - 0.05 <= t <= t1:
                a = min(1.0, (t - t0 + 0.05) / 0.2, (t1 - t) / 0.15)
                im = self.image(txt, who)
                pop = 1.0
                if who:   # fala "salta" na tela
                    pop = 0.85 + 0.15 * min(1.0, (t - t0) / 0.2)
                    im = im.resize((int(W * pop), int(im.height * pop)))
                paste(frame, im, (W - im.width) / 2, center_y - im.height / 2, max(0, a))


def title_card(frame, t, data):
    a = min(ease(t / 0.8), 1 - ease((t - 5.2) / 0.8))
    if a <= 0:
        return
    f1 = ImageFont.truetype(FONT_SERIF, 76)
    f2 = ImageFont.truetype(FONT_SANS, 40)
    im = Image.new("RGBA", (W, 300), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    title = data["projeto"].upper()
    lines = ["O ÚLTIMO FILHO", "DO FERRO"] if len(title) > 18 else [title]
    y = 50
    for ln in lines:
        d.text((W / 2, y), ln, font=f1, fill=(255, 214, 120, 255), anchor="mm", stroke_width=6,
               stroke_fill=(40, 20, 10, 255))
        y += 92
    d.text((W / 2, y + 10), "Episódio " + data["episodio"].replace(" - ", " — "), font=f2,
           fill=(255, 255, 255, 255), anchor="mm", stroke_width=4, stroke_fill=(20, 14, 12, 255))
    paste(frame, im, 0, 240 + (1 - a) * 30, a)


def end_card(frame, t, total):
    a = ease((t - (total - 3.2)) / 0.8)
    if a <= 0:
        return
    frame.alpha_composite(Image.new("RGBA", (W, H), (0, 0, 0, int(a * 150))))
    f = ImageFont.truetype(FONT_SERIF, 84)
    im = Image.new("RGBA", (W, 160), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((W / 2, 80), "Continua...", font=f, fill=(255, 214, 120, 255),
                            anchor="mm", stroke_width=6, stroke_fill=(30, 14, 8, 255))
    paste(frame, im, 0, 700, a)


# --------------------------------------------------------------------------
# Render
# --------------------------------------------------------------------------
class Episode:
    def __init__(self, data, total, silences):
        self.data, self.total = data, total
        self.info, self.subs = build_timeline(data, total, silences)
        self.subs = apply_subs_file(self.info, self.subs, SUBS_FILE)
        self.objs = {}
        self.subr = SubtitleRenderer()

    def scene(self, i):
        if i not in self.objs:
            inf = self.info[i]
            dur = inf["end"] - inf["start"] + XFADE
            if i == 0:
                o = Scene1(dur)
            elif i == 1:
                o = Scene2(dur)
            elif i == 2:
                o = Scene3(dur, inf["fala"], inf["last_seg"])
            elif i == 3:
                o = Scene4(dur, inf["after_fala"])
            elif i == 4:
                o = Scene5A(dur)
            else:
                o = Scene5B(dur)
            self.objs[i] = o
        return self.objs[i]

    def frame(self, t):
        idx = max(i for i, s in enumerate(self.info) if s["start"] <= t or i == 0)
        img = self.scene(idx).render(t - self.info[idx]["start"])
        # transição suave (cross-fade) a partir da cena anterior
        if idx > 0 and t < self.info[idx]["start"] + XFADE:
            a = ease((t - self.info[idx]["start"]) / XFADE)
            prev = self.scene(idx - 1).render(t - self.info[idx - 1]["start"])
            img = Image.blend(prev, img, a)
        title_card(img, t, self.data)
        self.subr.draw(img, t, self.subs)
        end_card(img, t, self.total)
        if t < 0.5:
            img = Image.blend(Image.new("RGBA", (W, H), (0, 0, 0, 255)), img, ease(t / 0.5))
        return img.convert("RGB")


_EP = None


def _init_worker(data, total, silences):
    global _EP
    _EP = Episode(data, total, silences)


def _render_chunk(args):
    f0, f1, path = args
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium",
           "-crf", "20", "-pix_fmt", "yuv420p", path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in range(f0, f1):
        proc.stdin.write(_EP.frame(f / FPS).tobytes())
    proc.stdin.close()
    proc.wait()
    return path


def audio_duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                        "csv=p=0", path], capture_output=True, text=True)
    return float(r.stdout.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roteiro", default=os.path.join(HERE, "ep01_cenas.json"))
    ap.add_argument("--audio", default=os.path.join(HERE, "audio", "ep01_audio.m4a"))
    ap.add_argument("--out", default=os.path.join(HERE, "saida", "ep01_animacao.mp4"))
    ap.add_argument("--preview", nargs="*", type=float)
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--end", type=float)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--gerar-legendas", action="store_true",
                    help="grava legendas.json com os tempos automáticos e sai")
    args = ap.parse_args()

    with open(args.roteiro, encoding="utf-8") as fh:
        data = json.load(fh)
    total = audio_duration(args.audio)
    silences = detect_silences(args.audio)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    if args.gerar_legendas:
        info, subs = build_timeline(data, total, silences)
        export_subs(info, subs, SUBS_FILE)
        print("Gravado:", SUBS_FILE)
        return

    if args.preview:
        ep = Episode(data, total, silences)
        for t in args.preview:
            out = os.path.join(os.path.dirname(args.out), f"preview_{t:06.2f}.png")
            ep.frame(t).save(out)
            print(out)
        return

    end = args.end if args.end else total
    f0, f1 = int(args.start * FPS), int(end * FPS)
    n = max(1, args.jobs)
    tmp = os.path.join(os.path.dirname(args.out), "_partes")
    os.makedirs(tmp, exist_ok=True)
    step = math.ceil((f1 - f0) / (n * 3))
    chunks = [(a, min(a + step, f1), os.path.join(tmp, f"parte_{k:03d}.mp4"))
              for k, a in enumerate(range(f0, f1, step))]
    print(f"Renderizando {f1 - f0} quadros em {len(chunks)} partes com {n} processos...")
    with Pool(n, initializer=_init_worker, initargs=(data, total, silences)) as pool:
        for k, _ in enumerate(pool.imap(_render_chunk, chunks)):
            print(f"  parte {k + 1}/{len(chunks)} pronta", flush=True)
    lst = os.path.join(tmp, "lista.txt")
    with open(lst, "w") as fh:
        for _, _, pth in chunks:
            fh.write(f"file '{os.path.abspath(pth)}'\n")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst,
                    "-ss", str(args.start), "-t", str(end - args.start), "-i", args.audio,
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                    "-shortest", "-movflags", "+faststart", args.out], check=True)
    for _, _, pth in chunks:
        os.remove(pth)
    os.remove(lst)
    os.rmdir(tmp)
    print("Pronto:", args.out)


if __name__ == "__main__":
    main()
