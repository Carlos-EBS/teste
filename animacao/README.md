# O Último Filho do Ferro — Ep. 01 (animação por código)

Animação em estilo anime simples, gerada 100% por código (Python + Pillow + NumPy + ffmpeg)
a partir do roteiro `ep01_cenas.json`. Formato 1080x1920 (9:16, Reels), 30 fps.

## Como gerar

```bash
pip install pillow numpy          # ffmpeg também precisa estar instalado
python3 render.py                 # vídeo completo -> saida/ep01_animacao.mp4
python3 render.py --preview 20 120 210   # só alguns quadros em PNG, para conferir
python3 render.py --start 78 --end 128   # só um trecho
```

## O que tem

| Cena | Conteúdo animado |
|---|---|
| 1 | Castelo ao nascer do sol sobre a vila, raios de luz, névoa, pássaros, título do episódio |
| 2 | Kael carregando lenha, piscando; folhas caindo; o "sonho" (cavaleiro dourado no céu) |
| 3 | Procissão de cavaleiros a cavalo; close de Kael com linhas de velocidade na fala; "HA HA" |
| 4 | Garotos rindo e apontando; Kael aperta a espada de madeira e olha o castelo |
| 5A | O velho espadachim ao entardecer, brasas e névoa, brilho nos olhos |
| 5B | Close na mão com cicatrizes segurando a espada, brilho na lâmina, "Continua..." |

- Câmera com zoom lento e deslocamento em cada cena, transição suave entre cenas.
- Legendas no terço central (longe das bordas da interface do Reels); falas em amarelo com o nome do personagem.
- O tempo das legendas é distribuído pelo tamanho do texto e ajustado às pausas detectadas no áudio.
- Áudio (narração + trilha) em `audio/ep01_audio.m4a`, extraído do vídeo de referência.
  Os inícios de cena ficam em `SCENE_STARTS`, no topo de `render.py`.
