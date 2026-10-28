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

| Imagem | Classe/interpretacao informada | Resultado |
|---|---|---|
| `Arara.jpg` | Arara-azul real | Detectou 1 caixa; confianca exibida `0.82` |
| `bem-te-vi.jpg` | Bem-te-vi, nao e arara | Nenhuma deteccao acima de `0.55` |
| `blue-macaw-icon.png` | Icone/desenho de arara | Detectou 1 caixa; confianca exibida `0.81` |
| `images.jpg` | Tucano, nao e arara | Detectou 1 caixa; confianca exibida `0.80` |

O resultado salvo para `blue-macaw-icon.png` aparece como
`blue-macaw-icon.jpg`. As confiancas foram informadas arredondadas a duas casas.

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

## Tentativa 2 — treinamento planejado e reavaliacao

### Parametros de treinamento

Configuracao atualmente definida em `4_treinar.py`. O treinamento ainda nao foi
executado, portanto estes sao parametros planejados, nao resultados medidos.

| Parametro | Valor |
|---|---|
| Modelo/pesos iniciais (`MODELO_BASE`) | `yolov8m.pt` |
| Dataset (`DATA`) | `dataset/final/data.yaml` |
| Epocas maximas (`EPOCAS` / `epochs`) | `100` |
| Tamanho de imagem (`IMGSZ` / `imgsz`) | `640` |
| Batch (`BATCH` / `batch`) | `8` |
| Dispositivo (`device`) | `0` se CUDA disponivel; caso contrario, `cpu` |
| Nome (`NOME` / `name`) | `arara_yolov8m_neg_exp2` |
| Parada antecipada (`patience`) | `20` |
| Taxa inicial (`lr0`) | `0.003` |
| Aquecimento (`warmup_epochs`) | `5` |
| Agenda cossenoidal (`cos_lr`) | `True` |
| Graficos (`plots`) | `True` |
| Otimizador, `weight_decay`, perdas e aumentacoes | Nao especificados no script; dependem dos padroes da versao Ultralytics e/ou do modelo |

### Parametros do teste

| Parametro | Valor planejado |
|---|---|
| Script | `5_testar.py` |
| Entrada padrao | `teste/` |
| Confianca (`CONF`) | `0.55` |
| IOU para NMS (`IOU`) | `0.3` |
| Salvar imagens anotadas (`save`) | `True` |
| Nome da saida (`name`) | `deteccoes_arara` |
| Reutilizar pasta (`exist_ok`) | `True` |

O `5_testar.py` escolhe automaticamente o `best.pt` mais recente em `runs/`.
Antes de avaliar o novo experimento, confirmar que os pesos carregados sao os
de `runs/detect/arara_yolov8m_neg_exp2/weights/best.pt`; a busca automatica pode
selecionar outro arquivo caso ele tenha data de modificacao mais recente.

### Resultados

Pendente: executar o treinamento e repetir o teste com as imagens da Tentativa
1. Registrar aqui as metricas de validacao e as deteccoes/confianças observadas.

### Conclusao

Pendente ate a execucao. O aumento de epocas, por si so, nao garante melhora;
comparar as metricas e curvas de validacao com a tentativa anterior.

### Ajustes para a proxima tentativa

Pendente ate analisar os resultados da Tentativa 2. Se o tucano continuar sendo
detectado, verificar tambem se imagens negativas representativas estao
presentes no dataset usado e avaliar com um conjunto rotulado maior antes de
alterar novamente os hiperparametros ou `CONF`.
