# Anotações técnicas — detector de arara-azul

Registro das decisões técnicas do projeto e do motivo de cada uma.
Complementa o diário de treinos em [tentativa_parametros_teste.md](tentativa_parametros_teste.md).

Última atualização: 07/11/2026.

**Legenda de status**

- **Implementado**: já existe no código do repositório.
- **Decidido**: escolha feita, ainda sem código.
- **Proposto**: ideia discutida e considerada viável, mas ainda não confirmada.

---

## 1. Objetivo

Simular uma câmera de monitoramento de fauna na natureza capaz de identificar a
arara-azul (*Anodorhynchus hyacinthinus*). O processamento é dividido entre o
dispositivo da câmera (**borda / IoT Edge**) e a **nuvem (AWS)**.

---

## 2. Dados de treino

### 2.1 Fonte: iNaturalist — *Implementado* (`1_baixar_imagens.py`)

| Decisão | Motivo |
|---|---|
| Baixar as fotos da API pública do iNaturalist | Gratuita, sem cadastro, com milhares de observações georreferenciadas e licenças explícitas |
| Espécie `Anodorhynchus hyacinthinus` (taxon_id **18938**) | A busca pelo nome retorna um único resultado, e é a espécie correta (*Hyacinth Macaw*). Opcionalmente, fixar o ID no código |
| Filtrar `quality_grade=research` | Só observações cuja identificação foi confirmada pela comunidade (≥ 2/3 de concordância). Isso também exclui animais em cativeiro |
| Salvar `creditos_imagens.csv` com licença e autor | Permite citar a origem das imagens no TCC |
| Tamanho `medium` da foto | Suficiente para treino em 640 px, sem baixar arquivos grandes |

Limitações conhecidas:

- O filtro é por **observação**, não pelo conteúdo da foto. Podem aparecer penas,
  ninhos, paisagens ou outras aves junto. Parte disso é filtrada na rotulagem (2.2).
- A espécie tem cerca de 2400 observações no iNaturalist ao todo. O alvo de 2000
  imagens provavelmente não é atingido.

### 2.2 Rotulagem automática — *Implementado* (`2_autorotular.py`)

| Decisão | Motivo |
|---|---|
| Usar um YOLO pré-treinado no COCO (classe 14 = `bird`) para gerar as caixas | Como toda imagem baixada é de arara-azul, toda caixa de "pássaro" pode ser rotulada como `arara_azul`. Elimina a rotulagem manual |
| Modelo **YOLOv8l** (*large*) para rotular | A rotulagem roda uma única vez, offline, num PC com GPU. Tempo não importa, precisão sim |
| Confiança 0,25 e, se nada for detectado, "resgate" da melhor caixa com confiança ≥ 0,05 | Algumas araras são difíceis até para o modelo grande; o resgate recupera essas imagens |
| Imagens sem pássaro vão para `dataset/descartadas/` | Pode ser conferido manualmente, e a taxa de aproveitamento vira uma métrica de qualidade dos dados |

### 2.3 Imagens negativas — *Implementado* (`6_baixar_negativas.py`, `7_preparar_com_negativas.py`)

| Decisão | Motivo |
|---|---|
| Baixar cerca de 80 fotos de cada uma de 8 espécies parecidas (tucanos, arara-canindé, arara-vermelha, araracanga, papagaio, periquitos) | Na Tentativa 1, o modelo detectou um tucano como arara (confiança 0,80) |
| Incluir as negativas **sem arquivo de label** | No YOLO, uma imagem sem label é "fundo": o modelo aprende a não detectar nada nela |
| Split 80/20 feito **separadamente** para positivas e negativas, com semente 42 | Mantém a mesma proporção dos dois tipos no treino e na validação, e é reproduzível |

---

## 3. Modelo da nuvem (classificador de arara)

### 3.1 YOLOv8m com negativas — *Implementado* (`4_treinar.py`)

| Parâmetro | Valor | Motivo |
|---|---|---|
| Modelo base | `yolov8m.pt` | Mais forte que o `s`, e a GPU de treino (RTX 3050, 4 GB) aguenta |
| Épocas / `patience` | 100 / 20 | Mais tempo de treino quando há melhora; para se a validação estagnar |
| `lr0` / `warmup_epochs` / `cos_lr` | 0,003 / 5 / `True` | Treino mais estável |
| `batch` / `imgsz` | 8 / 640 | Cabe na memória da RTX 3050 |

Resultado da Tentativa 2 (`runs/detect/arara_yolov8m_neg_exp2`, 532 imagens de validação):

| mAP50 | mAP50-95 | Precisão | Recall |
|---|---|---|---|
| 0,840 | 0,698 | 0,855 | 0,759 |

### 3.2 Inferência — *Implementado* (`5_testar.py`, `api.py`)

| Decisão | Motivo |
|---|---|
| `CONF = 0,55` | Conservador até ser calibrado com um conjunto de teste rotulado maior |
| `IOU = 0,3` | Funde caixas sobrepostas e evita marcar a mesma arara duas vezes |
| API FastAPI `POST /detectar` | Recebe a imagem, salva o original no bucket *trusted* e a imagem com as caixas no bucket *client* (público), e devolve `arara_presente` e a URL |

### 3.3 Experimentos comparativos — *Implementado* (scripts 8 e 9)

- **Escala de cinza** (`8_experimento_cinza.py`): mostrar com números que a cor é
  importante para reconhecer a arara-azul.
- **RT-DETR-L** (`9_treinar_rtdetr.py`): comparar com um detector baseado em
  *transformer* no mesmo dataset.

---

## 4. Arquitetura em dois estágios (borda + nuvem) — *Decidido*

```
Câmera ──► [Borda] YOLO26n genérico (só "bird")
              │ há pássaro?
              ▼ sim
           [Nuvem] YOLOv8m arara_azul ──► S3 + veredito (arara / não arara)
```

**Por que usar a borda (IoT Edge):**

1. **Banda e custo:** enviar o vídeo inteiro para a nuvem 24 h por dia é caro e
   inviável em campo. A borda só envia quando há pássaro.
2. **Energia e hardware:** uma câmera na natureza tem hardware limitado e muitas
   vezes depende de bateria ou painel solar. Um modelo leve e genérico consome pouco.
3. **Conectividade:** em campo, a internet é instável. A borda continua funcionando
   e envia quando a conexão volta.
4. **Divisão de responsabilidades:** a borda responde a uma pergunta simples
   ("tem pássaro?"), e a nuvem, com mais poder de processamento, faz a
   classificação especializada ("é arara-azul?").

**Por que essa divisão combina com o modelo da nuvem:** ele foi treinado com
negativas de **outras aves**. Como a borda só envia imagens com pássaro, é
justamente esse tipo de caso que o modelo da nuvem recebe.

---

## 5. Modelo da borda: YOLO26n — *Implementado* (`10_webcam_passaros.py`)

| | YOLOv8l (rotulagem) | YOLO26n (borda) |
|---|---|---|
| Parâmetros | ~43,7 milhões | ~2,4 milhões |
| Custo por imagem | ~165 GFLOPs | ~5 GFLOPs |
| Arquivo `.pt` | ~85 MB | ~5 MB |
| mAP50-95 no COCO | ~53 | ~40 |
| Uso no projeto | Rotular o dataset offline, uma vez, com GPU | Rodar continuamente na câmera |

Valores aproximados, conforme a documentação da Ultralytics (640 px, COCO).

**Motivos da escolha do YOLO26n:**

- Geração mais recente da Ultralytics, projetada para CPU e dispositivos de borda.
- Sem etapa de NMS separada (*end-to-end*), o que simplifica a exportação para
  formatos de borda (ONNX, TFLite, NCNN).
- Melhorias voltadas para objetos pequenos, como aves distantes na cena.
- Classe 14 = `bird`, a mesma do COCO usado na rotulagem.

**Confiança na borda: 0,25.** Fica baixa de propósito. Na borda, um falso positivo
custa só uma chamada à nuvem; uma arara perdida não é recuperada nunca mais.
Quem deve ser rigoroso é o modelo da nuvem.

**Risco:** o nano perde mais aves (pequenas, distantes, escondidas ou borradas).
Se o recall da borda ficar ruim, o meio-termo é o **YOLO26s**.

**Por que não usar o YOLOv8l na borda nem o nano na rotulagem:** o v8l levaria
vários segundos por frame num Raspberry Pi, e o nano geraria labels piores e
descartaria mais araras boas.

---

## 6. Taxa de análise dos frames — *Implementado* (`10_webcam_passaros.py`)

| Decisão | Motivo |
|---|---|
| A câmera é lida **continuamente** (todos os frames) | Se o programa só ler quando for analisar, o buffer da câmera acumula frames antigos e as imagens analisadas ficam atrasadas. Em câmeras IP, parar de ler pode derrubar a conexão |
| O YOLO roda **1 a cada 5 frames** | Frames seguidos são quase idênticos: analisar todos gasta mais sem mudar a resposta. Com uma webcam a cerca de 30 fps, isso dá aproximadamente 6 análises por segundo |
| As caixas da última análise são redesenhadas nos frames intermediários | A imagem exibida não pisca |

**Comparação com analisar todos os frames (30 fps):**

- Usa de 6 a 15 vezes menos processamento, energia e calor.
- Um Raspberry Pi 4 com YOLO nano chega a só cerca de 2-3 fps; 30 fps nem seria possível.
- O atraso extra (cerca de 200 ms) é irrelevante perto da chamada à nuvem.
- 30 fps só compensa para **rastrear** ou **contar** aves, ou para aves que cruzam a
  cena em menos de 0,5 s. Não é o caso deste projeto.

---

## 7. Simulação da câmera na natureza — *Implementado* (`10_webcam_passaros.py`)

| Fonte (`CAMERA`) | Uso |
|---|---|
| `0` (webcam do notebook) | Demonstração ao vivo; pode ser apontada para uma foto de arara no celular |
| `"video.mp4"` | **Preferida para os experimentos**: o mesmo vídeo sempre gera os mesmos resultados |
| `"rtsp://..."` | Celular usado como câmera IP, para simular uma câmera instalada no campo |

Para os experimentos, montar uma coleção de vídeos com arara-azul, com outras aves
e sem aves, conferindo a licença de cada vídeo.

---

## 8. Avistamentos — *Proposto*

A unidade enviada para a nuvem passa a ser o **avistamento** (uma visita da ave),
e não o frame isolado.

### 8.1 Máquina de estados na borda

```
[OCIOSO] ──(pássaro em K análises seguidas)──► [ATIVO]  (guarda frames)
   ▲                                              │ pássaro some
   │                                              ▼
   └──(X segundos sem pássaro: fecha e envia)── [ENCERRANDO]
                                                  │ pássaro volta antes de X s
                                                  └──► volta para [ATIVO]
```

| Parâmetro | Valor inicial | Motivo |
|---|---|---|
| K (início) | 3 análises seguidas | Evita abrir um avistamento por uma detecção isolada (folha, sombra) |
| X (fim) | 3 a 10 s **sem pássaro** | Tolera a ave se escondendo por um instante e as falhas do nano. Medido em **segundos**, não em frames, porque o FPS varia |
| Duração máxima | ~60 s | Em avistamentos longos, envia o que já foi coletado e continua num novo pacote |

Escolha do X: um valor pequeno divide uma visita em vários avistamentos; um valor
grande junta aves diferentes e atrasa o resultado.

### 8.2 O que enviar

- Até N frames por avistamento (10 a 20): os de maior confiança de `bird` mais alguns
  espaçados no tempo.
- **Frames inteiros**, não recortes, porque o modelo da nuvem foi treinado com
  imagens inteiras.
- Um `metadata.json` com câmera, início, fim, duração, quantidade de frames com
  pássaro e a confiança da borda em cada frame.
- Opcional: um clipe curto em vídeo.

### 8.3 Decisão na nuvem

O avistamento é classificado como arara-azul se **pelo menos 2 ou 3 frames**
passarem do limiar (0,55), ou se a média dos 3 melhores passar. Um falso positivo
isolado, como o do tucano na Tentativa 1, não basta para classificar o avistamento
inteiro.

### 8.4 Organização no S3

```
s3-trusted/avistamentos/<camera>/<data>/<id_avistamento>/
    frame_001.jpg ...            ← originais enviados pela borda
    metadata.json
s3-client/avistamentos/<camera>/<data>/<id_avistamento>/
    frame_003_det.jpg ...        ← frames com as caixas do modelo da arara
    resultado.json               ← veredito e confianças
```

Novo endpoint na API: `POST /avistamento`, que recebe várias imagens e os
metadados. O `/detectar` continua como está.

### 8.5 Riscos

| Risco | Tratamento |
|---|---|
| O resultado só chega depois que a ave vai embora | É inerente à estratégia. Variação possível: enviar o primeiro frame bom na hora (`/detectar`) e o pacote completo no fim |
| Memória da borda | Gravar os frames do avistamento em disco, não em memória |
| A internet cai | Fila local (`pendentes/`), com nova tentativa depois |

---

## 9. Exibição da câmera no frontend — *Proposto*

- A webcam **não usa porta de rede**: é um dispositivo local acessado pelos drivers
  do Windows (`cv2.VideoCapture(0)` usa só o índice do dispositivo).
- No Windows, em geral só um programa usa a webcam por vez. Por isso, o
  **script da borda é o único dono da câmera** e também serve o vídeo.
- Formato escolhido: **MJPEG via HTTP** (ex.: `http://localhost:8001/video`, já com
  as caixas desenhadas). No Angular, basta `<img src="...">`.
  - Alternativas: WebSocket (vídeo + dados ao vivo), WebRTC (baixa latência,
    complexo) e servidor de mídia como MediaMTX (várias câmeras).
- A leitura da câmera e o YOLO rodam numa *thread*; o endpoint só envia o último
  frame anotado, para o stream não atrasar a detecção.

**Rede local × AWS:**

- Frontend na mesma rede: acesso direto pelo IP do notebook.
- Frontend na AWS: o notebook fica atrás do roteador e não é acessível. Para a
  demonstração, usar um túnel (ngrok ou Cloudflare Tunnel) **com autenticação**.
- Transmitir vídeo ao vivo para a nuvem contradiz o objetivo da borda. A divisão
  adotada: **vídeo ao vivo só na rede local; na nuvem, só os avistamentos** (galeria
  vinda do S3).

---

## 10. Experimentos e métricas planejados

| Experimento | O que mede | Para quê |
|---|---|---|
| YOLO26n em `dataset/images_raw/` (classe 14, conf 0,25) comparado com o YOLOv8l | Taxa de araras encontradas | Estimar o recall da borda para araras |
| Mesmo vídeo com análise a 30, 10, 5, 2 e 1 fps | Eventos detectados × uso de CPU/GPU | Justificar a taxa de análise |
| Mesmo vídeo com X = 2, 5, 10 e 20 s | Avistamentos gerados × avistamentos reais | Escolher o X |
| Modelo da nuvem com frames de vídeo | mAP / precisão / recall | Verificar a perda de desempenho de fotos do iNaturalist para vídeo; se cair, adicionar frames de vídeo ao treino |
| Sistema completo | % de frames enviados, MB economizados, precisão por avistamento, latência | Mostrar que a arquitetura em dois estágios compensa |

---

## 11. Pendências conhecidas

- **CORS em `api.py`:** a origem `http://107.21.219.249/` termina com `/`, mas o
  navegador envia a origem sem a barra. Requisições desse frontend são bloqueadas.
- **Escolha automática do modelo:** `achar_melhor_pt()` pega o `best.pt` modificado
  mais recentemente em todo o `runs/`. Copiar ou mexer em outro `.pt` troca o modelo
  usado sem aviso. Fixar o caminho do modelo escolhido.
- **Tentativa 1:** o `runs/best.pt` tem cerca de 18 MB, tamanho típico de um
  **YOLOv8s**, e não de um YOLOv8m (cerca de 52 MB). O diário provavelmente
  registra o modelo errado para essa tentativa.
- **Diário de treinos:** a Tentativa 2 ainda aparece como "pendente", mas os
  resultados já existem (seção 3.1).
- **Detalhes menores:** a mensagem do script 7 cita o caminho inexistente
  `treino_yolo/4_treinar.py`; as métricas de comparação fixas nos scripts 8 e 9
  estão desatualizadas; o comentário de `BATCH` no script 9 não bate com o valor.
