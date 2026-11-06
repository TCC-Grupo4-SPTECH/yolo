# Diario de experimentos — detector de arara-azul

## Conceitos e convencoes

- **Treinamento** ajusta os pesos do modelo usando imagens e anotacoes do
  dataset. **Inferencia/teste** aplica pesos ja treinados a novas imagens; seus
  parametros nao alteram os pesos.
- **Epoca** e uma passagem pelo conjunto de treino. `patience` define quantas
  epocas sem melhora podem ocorrer antes da parada antecipada.
- **Batch** e o numero de imagens processadas por lote. `imgsz` e o tamanho de
  entrada usado pelo modelo. Ambos afetam memoria e tempo.
- **Taxa de aprendizado (`lr0`)** controla o tamanho dos ajustes dos pesos.
  `warmup_epochs` suaviza o inicio do treino e `cos_lr` escolhe uma agenda
  cossenoidal para a taxa.
- **CONF** e o limiar de confianca na inferencia: deteccoes abaixo dele sao
  descartadas. **IOU** e usado pela supressao de caixas sobrepostas (NMS); nao
  e o limiar que decide se a imagem e ou nao uma arara.
- **mAP, precisao e recall** sao metricas calculadas comparando previsoes com
  anotacoes corretas. Os resultados de poucas imagens sem caixas de referencia
  sao observacoes qualitativas, nao essas metricas.
- O script de treino define alguns argumentos, mas deixa outros para os
  padroes da versao instalada do Ultralytics. Os argumentos explicitamente
  passados estao listados em cada tentativa; para conhecer todos os valores
  efetivos de uma execucao, consultar seu `args.yaml`.

## Tentativa 1 — pesos existentes e teste inicial

### Parametros de treinamento associados

Configuracao encontrada no script antes da preparacao da Tentativa 2. Nao foi
possivel confirmar que `runs/best.pt` foi produzido exatamente por essa
configuracao: nao ha registro de execucao ou `args.yaml` desse peso no projeto.

| Parametro | Valor |
|---|---|
| Modelo/pesos iniciais (`MODELO_BASE`) | `yolov8m.pt` |
| Dataset (`DATA`) | `dataset/final/data.yaml` |
| Epocas maximas (`EPOCAS` / `epochs`) | `60` |
| Tamanho de imagem (`IMGSZ` / `imgsz`) | `640` |
| Batch (`BATCH` / `batch`) | `8` |
| Dispositivo (`device`) | `0` se CUDA disponivel; caso contrario, `cpu` |
| Nome (`NOME` / `name`) | `arara_yolov8m_neg` |
| Parada antecipada (`patience`) | `50` |
| Taxa inicial (`lr0`) | `0.003` |
| Aquecimento (`warmup_epochs`) | `5` |
| Agenda cossenoidal (`cos_lr`) | `True` |
| Graficos (`plots`) | `True` |
| Otimizador, `weight_decay`, perdas e aumentacoes | Nao especificados no script; dependem dos padroes da versao Ultralytics e/ou do modelo |

### Parametros do teste

| Parametro | Valor |
|---|---|
| Script | `5_testar.py` |
| Entrada | Pasta `teste/` |
| Pesos informados | `runs/best.pt` |
| Confianca (`CONF`) | `0.55` |
| IOU para NMS (`IOU`) | `0.3` |
| Salvar imagens anotadas (`save`) | `True` |
| Nome da saida (`name`) | `deteccoes_arara` |
| Reutilizar pasta (`exist_ok`) | `True` |
| Diretorio de saida | `runs/detect/deteccoes_arara/` |

### Imagens e resultados

| Caso testado | Classe/interpretacao informada | Resultado |
|---|---|---|
| Arara real | Arara-azul | Detectou 1 caixa; confianca exibida `0.82` |
| Bem-te-vi | Nao e arara | Nenhuma deteccao acima de `0.55` |
| Icone/desenho de arara | Representacao desenhada | Detectou 1 caixa; confianca exibida `0.81` |
| Tucano | Nao e arara | Detectou 1 caixa; confianca exibida `0.80` |

As confiancas foram informadas arredondadas a duas casas.

### Conclusao

O teste reconheceu a arara real e nao detectou o bem-te-vi, mas gerou deteccoes
no desenho e no tucano. O teste tem apenas quatro imagens e nao permite
calcular metricas formais ou generalizar a qualidade do modelo. As confiancas
do tucano e da arara estao muito proximas; o valor exibido, arredondado, nao
permite escolher com seguranca um limiar que separe os dois.

### Ajustes para a proxima tentativa

- Aumentar o limite de treino de `60` para `100` epocas e reduzir `patience` de
  `50` para `20`, permitindo mais tempo de aprendizado quando houver melhora,
  mas interrompendo se a validacao estagnar.
- Manter `lr0=0.003`, `warmup_epochs=5`, `cos_lr=True`, `imgsz=640` e `batch=8`,
  pois nao ha curvas de treino ou evidencias suficientes para justificar outras
  mudancas.
- Manter `CONF=0.55` por enquanto. O teste preliminar com `0.82` nao foi
  validado e poderia descartar a arara verdadeira; a diferenca entre as
  confiancas exibidas de arara e tucano e pequena.
- Preservar os resultados anteriores usando um novo nome de experimento.

## Tentativa 2 — treinamento com negativas e teste qualitativo

### Parametros de treinamento

Configuracao registrada em `args.yaml` na pasta do experimento. O treino
completou as 100 epocas.

| Parametro | Valor |
|---|---|
| Modelo/pesos iniciais (`MODELO_BASE`) | `yolov8m.pt` |
| Dataset (`DATA`) | `dataset/final/data.yaml` |
| Epocas (`EPOCAS` / `epochs`) | `100` executadas de `100` |
| Tamanho de imagem (`IMGSZ` / `imgsz`) | `640` |
| Batch (`BATCH` / `batch`) | `8` |
| Dispositivo (`device`) | GPU `0` |
| Nome (`NOME` / `name`) | `arara_yolov8m_neg_exp2` |
| Parada antecipada (`patience`) | `20` |
| Pesos pre-treinados (`pretrained`) | `True` |
| Otimizador (`optimizer`) | `auto` |
| Taxa inicial (`lr0`) | `0.003` |
| Taxa final relativa (`lrf`) | `0.01` |
| Momentum (`momentum`) | `0.937` |
| Decaimento de pesos (`weight_decay`) | `0.0005` |
| Aquecimento (`warmup_epochs`) | `5` |
| Momentum de aquecimento (`warmup_momentum`) | `0.8` |
| Taxa de bias no aquecimento (`warmup_bias_lr`) | `0.1` |
| Agenda cossenoidal (`cos_lr`) | `True` |
| Fechar mosaic nos ultimos ciclos (`close_mosaic`) | `10` |
| Precisao mista automatica (`amp`) | `True` |
| Semente (`seed`) | `0` |
| Treino deterministico (`deterministic`) | `True` |
| Workers de dados (`workers`) | `8` |
| Normalizacao de lote (`nbs`) | `64` |
| Peso da perda de caixa (`box`) | `7.5` |
| Peso da perda de classe (`cls`) | `0.5` |
| Peso da perda DFL (`dfl`) | `1.5` |
| Matiz/saturacao/valor (`hsv_h`, `hsv_s`, `hsv_v`) | `0.015`, `0.7`, `0.4` |
| Rotacao (`degrees`) | `0.0` |
| Translacao (`translate`) | `0.1` |
| Escala (`scale`) | `0.5` |
| Cisalhamento/perspectiva (`shear`, `perspective`) | `0.0`, `0.0` |
| Inversao vertical/horizontal (`flipud`, `fliplr`) | `0.0`, `0.5` |
| Mosaic / mixup / cutmix (`mosaic`, `mixup`, `cutmix`) | `1.0`, `0.0`, `0.0` |
| Autoaugmentacao (`auto_augment`) | `randaugment` |
| Graficos (`plots`) | `True` |
| Validacao durante treino (`val`) | `True`, split `val` |

### Parametros do teste

O script `5_testar.py` estava configurado com os valores abaixo. O resultado
por imagem foi informado pelo usuario; nao foram fornecidos valores de
confianca por imagem nem um log que confirme o caminho exato dos pesos
carregados.

| Parametro | Valor |
|---|---|
| Script | `5_testar.py` |
| Entrada | Cinco imagens: arara real, bem-te-vi, desenho/icone, tucano e pessoa com fantasia de arara-azul |
| Pesos | `best.pt` do experimento 2, conforme informado |
| Confianca (`CONF`) | `0.55` |
| IOU para NMS (`IOU`) | `0.3` |
| Salvar imagens anotadas (`save`) | `True` |
| Nome da saida (`name`) | `deteccoes_arara` |
| Reutilizar pasta (`exist_ok`) | `True` |

### Resultados de validacao informados

O segundo valor de mAP foi registrado como `mAP50-95`, seguindo a metrica
impressa por `4_treinar.py` (a mensagem recebida repetia `mAP50`).

| Metrica | Resultado |
|---|---:|
| mAP50 | `0.840` |
| mAP50-95 | `0.698` |
| Precisao | `0.855` |
| Recall | `0.759` |

O arquivo `results.csv` registra valores proximos, mas nao a mesma combinacao
em uma unica epoca: na epoca 97, precisao/recall foram `0.85489`/`0.75906` e
mAP50/mAP50-95 foram `0.83966`/`0.70173`; na epoca 100, foram
`0.85238`/`0.76331` e `0.84093`/`0.69778`. As metricas informadas parecem
combinar precisao/recall proximas da epoca 97 com mAPs proximos da epoca 100.
Para comparacoes futuras, registrar todas as metricas da mesma validacao e
checkpoint.

### Analise dos graficos e imagens do treinamento

- `results.png`: as perdas de treino (`box`, `cls` e `dfl`) diminuem ao longo
  das epocas; as perdas de validacao tambem caem e estabilizam. As curvas de
  precisao, recall e mAP melhoram rapidamente no inicio e tendem a estabilizar
  nas epocas finais, sem sinal visual claro de que mais epocas, sozinhas,
  trariam grande ganho.
- `BoxPR_curve.png`: area mAP@0.5 de `0.840`, coerente com o resultado informado.
- `BoxF1_curve.png`: F1 maximo aproximado de `0.80` em confianca `0.617`. Esse
  ponto e uma referencia da curva de validacao, nao uma garantia para imagens
  externas nem uma exigencia de usar esse CONF na aplicacao.
- `BoxP_curve.png` e `BoxR_curve.png`: como esperado, a precisao aumenta com
  limiar de confianca mais alto, enquanto o recall diminui. Isso mostra o
  compromisso entre reduzir falsos positivos e deixar de detectar araras.
- `labels.jpg`: mostra `1.920` caixas positivas e ampla variacao nos tamanhos
  e posicoes dos objetos.
- Matrizes de confusao: a matriz exibida conta `448` correspondencias de arara,
  `21` araras reais classificadas como fundo e `1.838` deteccoes classificadas
  como fundo real (falsos positivos, pelas categorias da matriz). Esse grande
  numero de falsos positivos nao parece combinar diretamente com a precisao
  `0.855` informada. A matriz e calculada em um ponto de confianca fixo,
  diferente da curva/metricas agregadas; vale conferir o limiar, o split e as
  anotacoes antes de tirar conclusoes desses totais.
- `val_batch*_labels.jpg` e `val_batch*_pred.jpg`: ha exemplos com caixas
  sobrepostas ou multiplas para o mesmo animal e deteccoes em imagens de fundo.
  Isso sugere revisar a qualidade das caixas auto-rotuladas e dos negativos.
  A avaliacao numerica depende da correspondencia com esses labels, entao
  anotacoes incorretas tambem afetam as metricas.

### Conclusao

No teste manual, o modelo detectou a arara real e nao detectou o bem-te-vi, o
desenho/icone, o tucano nem a pessoa fantasiada. Isso corresponde a 1/1 caso
positivo reconhecido e 4/4 casos negativos rejeitados nesta amostra pequena;
nao deve ser apresentado como precisao/recall geral. As metricas de validacao
sao boas como referencia, mas as imagens de validacao e a matriz apontam para
possiveis problemas de rotulagem/falsos positivos que merecem auditoria.

### Teste manual adicional da Tentativa 2 — 30 imagens

O teste foi realizado com o modelo `arara_yolov8m_neg_exp2`. O conjunto continha
30 imagens, com as categorias reais informadas pelo usuario e o resumo agregado
exibido apos o teste:

| Resultado real / saida do modelo | Quantidade |
|---|---:|
| Imagens da especie-alvo (arara-azul) no conjunto | `4` |
| Imagens que nao eram da especie-alvo | `26` |
| Imagens em que o modelo retornou arara-azul | `8` |
| Imagens em que o modelo nao detectou arara-azul | `22` |
| Total de imagens testadas | `30` |

### Observacoes qualitativas das imagens revisadas

- Em uma imagem de uma arara-azul parcialmente encoberta por um galho, o
  modelo gerou duas caixas sobrepostas para o mesmo animal, uma delas cobrindo
  uma regiao mais ampla. A oclusao e a perspectiva podem ter contribuido para
  a duplicidade, mas isso nao pode ser confirmado apenas pela imagem.
- Em quatro imagens de arara-azul-de-lear, o modelo gerou deteccoes como
  arara-azul, com confiancas `0.86`, `0.70`, `0.61` e `0.83`. Como essa especie
  nao e o alvo do projeto, sao falsos positivos.
- Em uma imagem com varias ararinhas-azuis de outra especie, uma ave foi
  detectada como arara-azul, caracterizando um falso positivo para a classe
  alvo deste projeto. A confianca dessa deteccao foi `0.55`, no limiar usado
  pelo teste.

Os exemplos revisados confirmam falsos positivos em imagens de duas especies
que nao sao o alvo. A imagem com duas caixas sobrepostas conta como uma unica
imagem detectada no resumo do `5_testar.py`: o resumo agrega por imagem, nao
pelo numero de caixas. Portanto, essa duplicidade prejudica a localizacao, mas
nao explica por si so uma contagem adicional de imagem no total de 8.

O resultado agregado nao informa quais imagens compoem cada grupo de saida.
Assim, nao e possivel determinar quantas das 4 imagens da especie-alvo foram
detectadas (verdadeiros positivos) ou perdidas (falsos negativos), nem quantas
das 26 imagens nao alvo foram corretamente rejeitadas (verdadeiros negativos)
ou tiveram deteccao (falsos positivos). Portanto, nao se pode calcular
precisao, recall ou acuracia deste teste apenas com essas contagens.

Os casos revisados identificam erros pontuais, mas nao informam o resultado
individual das outras imagens. Para calcular as metricas da rodada, registrar
cada predicao e cruzar a categoria real com a saida do modelo. As contagens
agregadas, por si so, nao permitem obter a matriz de confusao completa.

### Ajustes para a proxima tentativa

- Manter os hiperparametros de treino por mais uma comparacao; nao ha evidencias
  de que mudar `lr0`, `imgsz` ou `batch` resolva os erros restantes.
- Revisar manualmente uma amostra das caixas auto-rotuladas, removendo caixas
  duplicadas/imprecisas e confirmando que os exemplos positivos realmente sao
  araras-azuis.
- Auditar os falsos positivos mostrados na matriz e confirmar a proporcao e a
  distribuicao de imagens negativas entre treino e validacao.
- Avaliar um conjunto maior, separado do treino, com araras e negativos
  representativos (incluindo desenhos e fantasias). Registrar a confianca de
  cada imagem para calibrar `CONF`; nao aumentar o limiar apenas com base nos
  resultados agregados, sem identificar os erros por imagem.
- Na proxima execucao, comparar metricas de um mesmo checkpoint e validacao,
  incluindo os valores por epoca do `results.csv`.
