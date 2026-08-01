# Explicação das Mudanças

## Problemas encontrados

- Vários módulos do ZIP não executavam por indentação inválida em classes e métodos.
- Havia imports para pacotes inexistentes no projeto, como `vision.face_data`, `config.settings` e `gestures.*`.
- Os arquivos misturavam nomes em português com acentos, nomes divergentes e typos, dificultando imports no Windows.
- `geometriafacial.py` e `segIiris.py` tinham placeholders `[...]` em índices críticos de olhos e íris.
- O `manager.py` misturava enum de eventos, detectores de gestos e chamadas de mouse no mesmo arquivo, além de conter métodos sobrescritos com o mesmo nome.
- A estimação de olhar usava centro absoluto da íris, mas não normalizava pela caixa do olho, o que prejudicava a precisão.
- Havia riscos de divisão por zero em EAR, normalização da íris, white balance e calibração.
- A confiança não considerava de forma consistente íris, piscada, velocidade e pose da cabeça.
- A calibração armazenava pontos, mas não treinava um mapeamento real.
- O controle do mouse não limitava todos os saltos bruscos e não era opcional por configuração.

## O que foi corrigido

- Foi criado um pacote executável `eye_tracker`, com módulos ASCII e responsabilidades separadas.
- O detector facial passou a usar `MediaPipe FaceMesh` com `refine_landmarks=True`, necessário para landmarks de íris.
- `FaceData` centraliza landmarks, olhos, pose da cabeça, confiança, posição de tela e gestos.
- O EAR foi implementado com os índices corretos do MediaPipe e proteção contra divisão por zero.
- O head pose foi refeito com `cv2.solvePnP`, matriz de câmera coerente e suavização EMA.
- O rastreamento da íris agora calcula centro, raio, posição normalizada no olho, velocidade e confiança.
- A estimação do olhar combina a posição normalizada dos dois olhos e compensa yaw/pitch.
- A calibração agora treina homografia com RANSAC e salva/carrega JSON.
- O mouse recebeu dead zone, suavização adaptativa, limite de velocidade e flag para ficar desligado por padrão.
- O pipeline lida com frame inválido, face ausente, landmarks insuficientes e câmera indisponível sem quebrar.

## Melhorias implementadas

- Arquitetura modular no fluxo: câmera, preprocessamento, detecção, geometria, head pose, íris, gaze, confiança, gestos, mouse e HUD.
- Redução de jitter via suavização temporal na pose, íris, confiança e cursor.
- Métrica de confiança entre 0 e 1 baseada em face, íris, head pose, piscada e velocidade.
- Separação clara entre cálculo visual e ações de sistema.
- Ponto de entrada `run_eye_tracker.py` com HUD de debug.
- O detector usa a API nova do MediaPipe Tasks. Para rastreamento real, coloque o arquivo `face_landmarker.task` em `models/face_landmarker.task` ou ajuste `mediapipe.model_path` em `settings.json`.

## Novas funcionalidades

- Gestos básicos de piscada, piscada longa e piscada dupla.
- HUD com FPS, yaw, pitch, roll, confiança, EAR, posição do olhar e últimos gestos.
- Calibração persistente por homografia.
- Reconexão defensiva da câmera.
- Mapeamento alternativo por caixa do rosto, inspirado no projeto `EyeMouse`, para mover o cursor de forma mais imediata.
- Clique esquerdo com piscada do olho direito, clique direito com piscada do olho esquerdo, arrasto segurando o olho direito e duplo clique por sobrancelha levantada.
- Teclas de runtime: espaço alterna controle ocular/físico, `c` recalibra, `+/-` ajusta piscada e `[/]` ajusta sobrancelha.

## Comparação com o EyeMouse de referência

O `EyeMouse.py` é melhor no uso imediato porque usa uma solução simples e agressiva: calibra a caixa do rosto no começo, mede a íris em relação ao centro dessa caixa e aplica sensibilidade alta. Isso faz o mouse mexer mesmo sem uma calibração matemática completa.

O nosso código anterior era mais modular, mas usava normalização da íris dentro do olho e limite de confiança. Essa abordagem é mais organizada, porém pode gerar pouco deslocamento no cursor e parecer parada. A versão atual mantém a arquitetura modular, mas adiciona o mapeamento prático por caixa do rosto como padrão.

## Estrutura final do projeto

```text
eye_tracker/
  __init__.py
  calibration.py
  camera.py
  confidence.py
  face_data.py
  face_detection.py
  gaze_estimation.py
  geometry.py
  gestures.py
  head_pose.py
  hud.py
  indices.py
  iris_tracking.py
  manager.py
  mouse_control.py
  preprocessing.py
  settings.py
run_eye_tracker.py
ANALISE_E_MUDANCAS.md
```
