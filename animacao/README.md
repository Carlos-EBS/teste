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

## Ajustando as legendas à mão

Os tempos das legendas ficam em `legendas.json` (`inicio` e `fim`, em segundos, contados
desde o começo do vídeo). Edite o arquivo e rode o render de novo — ele lê esse arquivo
automaticamente.

```bash
python3 render.py --gerar-legendas          # recria legendas.json com os tempos automáticos
python3 render.py --preview 45 46.5 120     # confere quadros nos segundos escolhidos
python3 render.py --start 40 --end 80 --out saida/teste.mp4   # renderiza só um trecho
python3 render.py                           # vídeo completo
```

- Não mude a quantidade de itens (nem a ordem); mude só `inicio`/`fim` e, se quiser, o `texto`.
- Itens com `falante` são as falas: a cena 3 e a cena 4 usam o tempo delas para o close e a
  risada, então ajustar esses itens também ajusta esses efeitos.
- O início de cada cena (troca de imagem) está em `SCENE_STARTS`, no topo de `render.py`.

## Cortando trechos ruins do áudio

`audio/ep01_audio_original.m4a` é o áudio como veio do vídeo de referência. O
`audio/ep01_audio.m4a` (usado no render) é gerado por `python3 cortar_audio.py`, que remove os
trechos listados em `CORTES`. Hoje são dois, achados por transcrição (Whisper):

- 37,80–43,40 s: o início da cena 2 repetia "Em um mundo onde a força determinava o destino dos homens,";
- 118,55–119,45 s: o "pode falar" depois de "Kael declarou:".

Os tempos de `legendas.json` e `SCENE_STARTS` estão no tempo do áudio **cortado**. Se mudar `CORTES`,
refaça os tempos: transcreva o áudio novo com horários por palavra (faster-whisper, modelo `small`,
`language="pt"`, `word_timestamps=True`) e rode `python3 alinhar_legendas.py palavras.json`, que
realinha as legendas (você ainda pode ajustar à mão depois).
