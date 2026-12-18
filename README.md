# OtakuCam — Memes e Jutsus por Hand-Tracking na Reunião Online

Hand-tracking em tempo real (`MediaPipe` + `OpenCV` + `pyvirtualcam`) que envia o vídeo **limpo** (sem menus nem HUD) direto para a **OBS Virtual Camera** no Google Meet, Zoom, Teams ou Discord, enquanto mantém uma janela local com HUD e atalhos rápidos.

## Como rodar

Pelo terminal ou dando dois cliques em `otaku-cam.command`:

```zsh
cd ~/Code/otaku-cam
./otaku-cam.command
```

Para usar na call:
1. Tenha o **OBS Studio** instalado no Mac (deixe a câmera virtual **desligada** dentro do OBS para o `OtakuCam` assumir o driver).
2. No Meet / Zoom / Teams / Discord, escolha **OBS Virtual Camera** como sua câmera.
3. Alternativa sem câmera virtual: aperte **`H`** para ocultar o HUD da janela `OtakuCam - Preview Local` e capture a janela no OBS.

## Gestos & Memes Inclusos

| # | Meme / Anime | Como fazer o gesto na câmera | Atalho manual |
|---|---|---|---|
| **1** | **Expansão de Domínio** (*Jujutsu Kaisen — Muryokusho*) | Mão vertical na altura do peito/queixo com **indicador e médio cruzados** (Gojo) ou as duas mãos unidas no selo do Sukuna | `1` |
| **2** | **Óculos de Anime Brilhando** | Empurre a **ponte do nariz** com a ponta do indicador (ou ajuste a lateral do olho com pinça) — o brilho branco dramático permanece por ~2.2s após abaixar a mão | `2` |
| **3** | **Kage Bunshin no Jutsu** (*Naruto*) | Cruze indicador + médio das **duas mãos formando um `+`** na frente do peito — fumaça ninja + 4 clones das sombras que acompanham seu movimento com atraso natural | `3` |
| **4** | **Rasengan** (*Naruto*) | Segure uma **palma aberta na horizontal/concha** (ou carregue com a outra mão por cima) — a esfera de chakra trava na sua palma e acompanha sua mão pela tela | `4` |
| **5** | **JoJo "Menacing" (`ゴゴゴゴ`)** | Pose dramática com **uma mão aberta espalmada ao lado/sobre o rosto** — paleta Araki, traços de nanquim, speedlines, `To Be Continued` e `ゴゴゴゴ` vibrando | `5` |
| **6** | **Absolute Cinema** | **Duas mãos abertas levantadas** nas laterais — barras letterbox 2.39:1, P&B 35mm contrastado e legenda `ABSOLUTE CINEMA` | `6` |
| **7** | **Teletransporte do Goku** (*Shunkan Ido*) | Encoste **indicador + médio juntos na testa** por ~0.4s — linhas verticais clássicas de DBZ + sumiço instantâneo! Repita o gesto na testa (ou aperte `R`) para reaparecer | `7` |

## Atalhos Rápidos (na janela de preview)

- **`K`**: Abrir / Fechar o **Calibrador Ao Vivo** (mostra esqueleto, dedos esticados `[P I M A m]`, zonas do rosto, barras de confiança dos 7 gestos e dicas em tempo real — nunca aparece no Teams!)
- **`P`**: Ativar / Desativar **Modo Treino** (testa poses no calibrador sem enviar efeito pro Teams)
- **`-` e `=`**: Ajustar sensibilidade (`Estrito` / `Padrão` / `Sensível` — salvo em `calibration.json`)
- **`G` + `1..7`**: **Gravar seu jeito pessoal** de fazer qualquer gesto (1,8s de captura salvo em `calibration.json`)
- **`X`**: Limpar poses gravadas e restaurar padrão
- **`M`**: Ativar / Desativar **SFX** (efeitos sonoros curtos)
- **`N`**: Ativar / Desativar **MÚSICA** dos efeitos (para na hora ao desativar ou encerrar o efeito)
- **`1` a `7`**: Disparar qualquer meme manualmente pelo teclado
- **`R` ou `0`**: Resetar efeito ativo / parar música / reaparecer do teletransporte
- **`B` ou `Espaço`**: Capturar fundo real vazio (contagem de 3s) para o Teletransporte do Goku
- **`C`**: Mostrar / Ocultar Cola rápida de gestos
- **`T`**: Fixar janela sempre no topo
- **`V`**: Inverter espelhamento da Virtual Cam
- **`H`**: Mostrar / Ocultar todo o HUD na janela local
- **`Q` ou `ESC`**: Fechar e liberar câmera

## Sons e Músicas Customizadas (Opcional)

- **Efeitos curtos (SFX):** gerados automaticamente em `assets/sfx/*.wav`.
- **Músicas temáticas:** geradas automaticamente em `assets/music/*.wav` (tocam em loop enquanto o efeito está ativo e param assim que ele acaba; desative quando quiser com **`N`** ou `--no-music`).
- Para usar um `.mp3` real do anime em qualquer efeito, basta salvar o arquivo com o nome do efeito dentro de `assets/music/` (ou `assets/sfx/`):
  `domain_expansion.mp3`, `anime_glasses.mp3`, `kage_bunshin.mp3`, `rasengan.mp3`, `jojo_menacing.mp3`, `absolute_cinema.mp3` ou `goku_teleport.mp3`.
