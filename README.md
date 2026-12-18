<div align="center">

<img src="docs/images/hero-banner.jpg" alt="OtakuCam — Hand-Tracking Anime & Meme Effects for Online Meetings" width="100%" />

# OtakuCam

**Hand-tracking em tempo real para soltar jutsus, poses de anime e memes direto na sua webcam durante reuniões online (Teams, Meet, Zoom e Discord).**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](#como-instalar-e-rodar)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand%20%26%20Face%20Tracking-00B0FF)](#arquitetura)
[![OpenCV](https://img.shields.io/badge/OpenCV-Real--Time%20VFX-5C3EE8?logo=opencv&logoColor=white)](#gestos--efeitos)
[![Virtual Camera](https://img.shields.io/badge/OBS%20Virtual%20Camera-Clean%20Feed-302E31?logo=obsstudio&logoColor=white)](#como-usar-na-call-teams--meet--zoom--discord)

</div>

---

## O que é o OtakuCam?

O **OtakuCam** processa sua webcam localmente (`MediaPipe` + `OpenCV` + `NumPy`) a mais de 30 FPS e separa a saída em **dois canais**:

1. **Saída Limpa (`OBS Virtual Camera`):** envia apenas você + os efeitos visuais para o Microsoft Teams, Google Meet, Zoom ou Discord — **zero menus, zero HUD, zero texto de debug** na chamada.
2. **Janela de Controle Local (`OtakuCam - Preview Local`):** mostra uma coluna lateral fora do vídeo com **Cola de Gestos**, **Calibrador Ao Vivo** (esqueleto 21 pontos, zonas do rosto, barras de confiança em tempo real e gravação do seu próprio jeito de fazer cada gesto) e atalhos rápidos.

> Tudo roda **100% offline na sua máquina** — nenhum frame é gravado ou enviado para servidores externos. Por padrão o sistema inicia **silencioso** para não vazar som no microfone durante reuniões (você pode ligar SFX e músicas temáticas a qualquer momento com `M` e `N`).

---

## Guia Visual de Gestos & Memes

<p align="center">
  <img src="docs/images/gestures-guide.jpg" alt="Guia Visual de Gestos do OtakuCam" width="100%" />
</p>

| Atalho | Efeito / Anime | Como fazer o gesto na webcam | O que acontece na câmera |
| :---: | :--- | :--- | :--- |
| **`1`** | **Expansão de Domínio** *(Jujutsu Kaisen — Muryokusho)* | 1 mão vertical na frente do peito com **indicador + médio cruzados** (Gojo) ou as 2 mãos unidas no selo do Sukuna | Flash de energia amaldiçoada + buraco negro cósmico do *Unlimited Void*, aura ciano/violeta na sua silhueta e `領域展開「無量空処」` |
| **`2`** | **Óculos de Anime Brilhando** | Encoste **apenas a ponta do indicador na ponte do nariz** (ou pinça na lateral do olho) | Vinheta dramática de gênio/vilão de anime + lentes brancas opacas brilhando com reflexo diagonal `*SHING*` (permanece ~2,3s após abaixar a mão) |
| **`3`** | **Kage Bunshin no Jutsu** *(Naruto)* | Cruze indicador + médio das **2 mãos formando um `+`** na frente do peito | Explosão de fumaça ninja + **4 clones das sombras** ao vivo que acompanham seus movimentos com atraso natural + selo `影分身の術` |
| **`5`** | **JoJo "Menacing" (`ゴゴゴゴ`)** | Pose dramática com **1 mão aberta espalmada** ao lado/sobre o rosto | Paleta dramática estilo Hirohiko Araki, contorno de nanquim de mangá, speedlines radiais, `◀ To Be Continued` e `ゴゴゴゴ` roxo vibrando |
| **`6`** | **Absolute Cinema** | Levante as **2 mãos abertas** nas laterais | Barras letterbox `2.39:1`, filtro P&B 35mm de alto contraste com granulação de película e legenda `ABSOLUTE CINEMA` |
| **`7`** | **Teletransporte do Goku** *(Shunkan Ido)* | Segure **indicador + médio juntos na testa** por ~0,4s | Linhas verticais clássicas de teletransporte de DBZ + **você desaparece instantaneamente da cadeira**! Repita o gesto na testa (ou aperte **`R`**) para reaparecer |

---

## Calibrador Lateral Ao Vivo (`K`)

<p align="center">
  <img src="docs/images/calibrator-demo.png" alt="Preview do Motor e Calibrador Lateral Ao Vivo" width="100%" />
</p>

Para evitar que gestos parecidos se confundam durante uma conversa normal, aperte **`K`** na janela local para abrir o **Calibrador Lateral** *(fica fora da imagem da câmera e nunca vai para a call)*:

- **Inspeção de dedos `[P I M A m]`:** pontas **verdes** indicam dedos detectados como esticados e **vermelhas** como dobrados, além das zonas-alvo na testa e ponte do nariz.
- **Barras de confiança + dicas em tempo real:** mostra exatamente o que falta para ativar cada efeito (ex.: *"Dobre o dedo médio (só indicador)"*, *"Cruze indicador sobre médio"*).
- **Modo Treino (`P`):** teste e calibre seus gestos vendo as barras reagirem **sem disparar nenhum efeito para a reunião**.
- **Gravação Personalizada (`G` + `1..7`):** grave por 1,8s o **seu jeito natural** de fazer qualquer gesto (salvo automaticamente em `calibration.json`).

---

## Como Instalar e Rodar

### Pré-requisitos
- **Python 3.11+** (testado até Python 3.14 no macOS Apple Silicon)
- **[OBS Studio](https://obsproject.com/)** instalado *(necessário apenas pelo driver de sistema `OBS Virtual Camera`; **não** precisa deixar o OBS aberto)*

### Passo a passo

```bash
git clone https://github.com/marcosaquinojr/otaku-cam.git
cd otaku-cam

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python main.py
```

No **macOS**, você também pode iniciar direto pelo terminal ou com duplo-clique em:

```zsh
./otaku-cam.command
```

---

## Como usar na Call (Teams / Meet / Zoom / Discord)

1. Inicie o **OtakuCam** (`./otaku-cam.command` ou `python main.py`).
2. No **Microsoft Teams**, **Google Meet**, **Zoom** ou **Discord**, vá nas configurações de vídeo e escolha **`OBS Virtual Camera`**.
3. **Dica sobre espelhamento no Teams/Meet:** esses apps costumam espelhar *apenas a sua própria miniatura* ("Espelhar meu vídeo"), enquanto os outros participantes já recebem os textos (`ABSOLUTE CINEMA`, `領域展開「無量空処」`, `ゴゴゴゴ`) na direção correta. Se quiser enxergar na direção certa na sua própria miniatura também, desmarque *"Espelhar meu vídeo"* no app da reunião ou aperte **`V`** no OtakuCam.

---

## Atalhos de Teclado (Janela Local)

| Tecla | Ação |
| :---: | :--- |
| **`K`** | Abrir / fechar a coluna lateral do **Calibrador Ao Vivo** |
| **`P`** | Ligar / desligar **Modo Treino** (testa poses sem enviar efeito para a câmera virtual) |
| **`-` / `=`** | Alternar sensibilidade (`Estrito` / `Padrão` / `Sensível`) |
| **`G` + `1..7`** | Gravar sua pose personalizada (1,8s) para um efeito |
| **`X`** | Limpar poses personalizadas gravadas |
| **`1..3`, `5..7`** | Disparar qualquer efeito manualmente pelo teclado |
| **`R` ou `0`** | Resetar efeito ativo / reaparecer do Teletransporte do Goku |
| **`B` ou `Espaço`** | Capturar fundo real vazio (3s) para o Teletransporte do Goku *(se não capturar, usa inpainting automático)* |
| **`M`** | Ligar / desligar **SFX** (efeitos sonoros curtos — desligado por padrão) |
| **`N`** | Ligar / desligar **Músicas Temáticas** dos efeitos (desligado por padrão) |
| **`D`** | Mostrar / ocultar linhas de guia das mãos e zonas do rosto no preview local |
| **`C`** | Abrir / fechar a coluna lateral de **Cola Rápida** |
| **`T`** | Fixar / desafixar a janela local sempre no topo |
| **`V`** | Inverter espelhamento horizontal da `OBS Virtual Camera` |
| **`H`** | Ocultar todo o HUD local (deixa a janela local 100% limpa para captura de janela) |
| **`Q` / `ESC`** | Sair e liberar a webcam |

---

## Áudio e Músicas Customizadas (Opcional)

Quando ativados com **`M`** (SFX) ou **`N`** (Música), o OtakuCam sintetiza automaticamente efeitos e trilhas sonoras procedurais em `assets/sfx/*.wav` e `assets/music/*.wav`.

Para usar **MP3s próprios** dos animes, basta colocar o arquivo com o nome do efeito em `assets/music/` ou `assets/sfx/`:
- `domain_expansion.mp3`
- `anime_glasses.mp3`
- `kage_bunshin.mp3`
- `jojo_menacing.mp3`
- `absolute_cinema.mp3`
- `goku_teleport.mp3`

---

## Arquitetura & Testes

```text
otaku-cam/
├── main.py                  # Entrypoint CLI
├── otaku-cam.command        # Launcher rápido p/ macOS
├── models/                  # Modelos MediaPipe locais (Hands, FaceMesh, SelfieSegmenter)
├── otaku_cam/
│   ├── app.py               # Loop principal, Virtual Cam e preview lateral
│   ├── tracker.py           # Wrapper MediaPipe VIDEO mode + segmentação lazy
│   ├── gestures.py          # Geometria anti-colisão + histerese temporal
│   ├── calibration.py       # Presets de sensibilidade + gravação vetorial 14-D
│   ├── calibrator_ui.py     # Painel lateral de telemetria em tempo real
│   ├── audio.py             # Sintetizador procedural e player duplo (SFX + BGM)
│   └── effects/
│       ├── memes.py         # Shaders CPU/NumPy + tipografia japonesa nativa
│       └── utils.py         # Alpha-blitting rotacionado e Telea background inpainting
└── tests/
    └── test_otaku_cam.py    # Suíte automatizada de geometria, áudio e benchmark de FPS
```

Para rodar os testes unitários e o self-test headless:

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python main.py --self-test
```
