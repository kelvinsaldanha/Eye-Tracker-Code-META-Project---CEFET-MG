# Explicação das Mudanças

## Arquitetura criada

```text
calibration/
  __init__.py
  calibration_manager.py
  calibration_session.py
  calibration_ui.py
  sample_collector.py
  stability_validator.py
  target_generator.py

database/
  __init__.py
  database_manager.py
  sample.py
  statistics.py
  storage.py
  validator.py

run_data_collection.py
```

## Fluxo de calibração

1. `CalibrationManager` inicia uma `CalibrationSession`.
2. `TargetGenerator` gera os pontos conforme o modo escolhido: `rapida`, `normal`, `avancada` ou `dataset`.
3. A câmera e o pipeline de visão geram `FaceData`.
4. `StabilityValidator` mantém uma janela dos últimos frames e calcula estabilidade por íris, yaw, pitch, roll e confiança.
5. O usuário olha para o ponto e pressiona ESPAÇO.
6. Se face, íris, confiança e estabilidade estiverem boas, `SampleCollector` captura vários frames.
7. O coletor remove outliers, calcula desvio padrão e rejeita coletas ruins.
8. Se a coleta for aceita, as amostras são enviadas ao `DatabaseManager`.

## Fluxo de banco de dados

O módulo `database` não conhece MediaPipe, OpenCV, mouse nem interface.

Ele recebe apenas objetos `EyeTrackingSample`, valida os campos e salva em:

```text
dataset/
  metadata.json
  samples.sqlite
```

O SQLite foi usado como alternativa eficiente e portátil ao JSON gigante. O `metadata.json` mantém versão, totais, datas e estatísticas agregadas.

## Dados coletados

Cada amostra salva contém:

- `session_id`
- `point_index`
- `timestamp`
- `screen_x`
- `screen_y`
- `left_iris_x`
- `left_iris_y`
- `right_iris_x`
- `right_iris_y`
- `left_iris_norm_x`
- `left_iris_norm_y`
- `right_iris_norm_x`
- `right_iris_norm_y`
- `left_iris_radius`
- `right_iris_radius`
- `ear_left`
- `ear_right`
- `yaw`
- `pitch`
- `roll`
- `face_center_x`
- `face_center_y`
- `face_box_width`
- `face_box_height`
- `face_distance`
- `confidence`
- `stability`

## Estratégias de filtragem

- A coleta é manual com ESPAÇO, sem piscada e sem clique do mouse.
- A estabilidade usa uma janela de frames, não um único frame, mas funciona apenas como indicador e peso salvo no dataset.
- Pressionar ESPAÇO sempre inicia a captura; estabilidade baixa não bloqueia a coleta.
- Cada ponto captura vários frames, por padrão 45.
- Após a captura, o coletor calcula desvio padrão para auditoria, mas não rejeita amostras por instabilidade.
- Amostras individuais ainda passam pelo `SampleValidator` apenas para impedir valores estruturalmente inválidos, como coordenadas fora da tela ou raio de íris impossível.

## Como utilizar

1. Iniciar coleta rápida:

```powershell
python run_data_collection.py --mode rapida
```

2. Iniciar coleta normal:

```powershell
python run_data_collection.py --mode normal
```

3. Iniciar coleta avançada:

```powershell
python run_data_collection.py --mode avancada
```

4. Iniciar modo dataset proprietário:

```powershell
python run_data_collection.py --mode dataset --frames-per-point 45
```

5. Durante a coleta:

- olhe para o ponto;
- mantenha o rosto parado;
- pressione ESPAÇO;
- aguarde a captura;
- repita até terminar.

6. Carregar dataset futuramente:

Use `DatabaseManager("dataset").load_samples()` para carregar todas as linhas e `DatabaseManager("dataset").compute_statistics()` para recalcular estatísticas.

7. Expandir dataset:

Execute novas sessões com o mesmo `--dataset-dir`. O banco acrescenta novas amostras sem apagar as anteriores.
