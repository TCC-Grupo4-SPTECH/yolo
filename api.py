# -*- coding: utf-8 -*-
"""
api.py
======
Expoe o fluxo de deteccao de arara-azul (mesmo modelo do 5_testar.py) como uma
API REST com FastAPI. Recebe uma imagem via upload, roda a deteccao, sobe a
imagem original para um bucket confiavel e a imagem com caixas desenhadas para
o S3 (bucket publico), e devolve se a arara foi encontrada e a URL publica da
imagem processada.

Uso:
    uvicorn api:app --reload

Endpoints:
    POST /detectar   (multipart/form-data, campo "imagem")
    GET  /listagem-cameras
    GET  /listagem-datas/{camera_id}
    GET  /listagem-imagens/{camera_id}/{data}/{id_avistamento}

    /detectar grava o original em trusted como:
        avistamentos/População/<data>/<id>/<nome_do_arquivo>
    e a imagem anotada em client como:
        avistamentos/População/<data>/<id>/<nome_do_arquivo>

    Resposta 200:
    {
        "cameras": ["cam01", "cam02"]
    }

    GET /listagem-datas/{camera_id} retorna as datas disponíveis para a câmera:
    {
        "datas": [
            {"data": "2026-11-08", "avistamentos": ["id_1", "id_2"]},
            {"data": "2026-11-09", "avistamentos": ["id_3"]}
        ]
    }

    GET /listagem-imagens/{camera_id}/{data}/{id_avistamento} retorna URLs de imagens:
    {
        "urls": ["https://.../avistamentos/cam01/2026-11-08/id_1/frame_001_det.jpg"]
    }

    Resposta 200:
    {
        "arara_presente": true,
        "url_s3": "https://ai-pipeline-project-s3-client.s3.amazonaws.com/<arquivo>"
    }

    POST /avistamento   (multipart/form-data)
        imagens:   varios arquivos no mesmo campo (frames de UM avistamento)
        camera_id: opcional, padrao "cam01" (letras, numeros, "-" e "_")
        id_avistamento: opcional, id gerado pela borda (mesmo formato do camera_id).
                   Vira o nome da pasta no S3; reenviar o mesmo id SOBRESCREVE a
                   pasta em vez de duplicar. Sem ele, a API gera um uuid.
        metadata:  opcional, JSON em texto enviado pela borda (inicio, fim, ...).
                   Se tiver "inicio", a <data> da pasta e a do avistamento (UTC);
                   senao, a do recebimento.
        lat/long: opcionais; quando enviados, sao gravados apenas no MySQL.

    Roda o modelo em todos os frames e decide pelo avistamento inteiro: e arara
    se pelo menos MIN_FRAMES_ARARA frames tiverem deteccao (ou todos, se vierem
    menos frames que isso). Grava no S3:
        trusted: avistamentos/<camera>/<data>/<id>/frame_001.jpg ... + metadata.json
        client:  frames detectados em .../frame_001_det.jpg + resultado.json
    Avistamentos positivos tambem sao gravados na tabela MySQL `avistamento`.
    A coluna `urlimg` usa o frame detectado com maior confianca.

    Resposta 200:
    {
        "id_avistamento": "<id>",
        "arara_presente": true,
        "frames_total": 12,
        "frames_com_arara": 5,
        "conf_maxima": 0.87,
        "url_resultado": "https://.../resultado.json",
        "frames": [{"indice": 1, "arquivo_enviado": "f1.jpg", "arara_presente": true,
                    "confiancas": [0.87], "url_s3": "https://..."}, ...]
    }

Pre-requisitos:
    pip install fastapi uvicorn python-multipart mysql-connector-python
    Modelo treinado em runs/ (veja 4_treinar.py) e credenciais AWS configuradas
    (o bucket em S3_BUCKET_NAME precisa ter leitura publica configurada).
    Configure MYSQL_HOST, MYSQL_PORT, MYSQL_DATABASE, MYSQL_USER e MYSQL_PASSWORD
    no ambiente antes de iniciar a API.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import uuid
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import quote

import boto3
import mysql.connector
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from ultralytics import YOLO

# ------------------------------------------------------------------
CONF = 0.55        # confianca minima. Abaixo disto, consideramos "nao e arara".
IOU = 0.3          # menor = funde caixas sobrepostas (evita marcar a mesma arara 2x)
S3_BUCKET_NAME = "ai-pipeline-tcc-macaw-project-s3-client"
S3_TRUSTED_BUCKET_NAME = "ai-pipeline-tcc-macaw-project-s3-trusted"
EXTENSOES_VALIDAS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ORIGENS_PERMITIDAS = ["http://107.21.219.249/", "http://localhost:4200"]
# /avistamento
MAX_FRAMES_AVISTAMENTO = 30   # limite de imagens por requisicao (a borda envia 10-20)
MIN_FRAMES_ARARA = 2          # frames com deteccao para o avistamento contar como arara
PREFIXO_AVISTAMENTOS = "avistamentos"
CAMERA_DETECTAR = "populacao"
# ------------------------------------------------------------------

modelo: YOLO | None = None
modelo_nome: str | None = None
s3_client = boto3.client("s3")
_ID_VALIDO = re.compile(r"^[A-Za-z0-9_-]{1,64}$")   # camera_id e id_avistamento (seguro p/ chave S3)


class ResultadoDeteccao(BaseModel):
    arara_presente: bool
    url_s3: str


class ResultadoFrame(BaseModel):
    indice: int
    arquivo_enviado: str
    arara_presente: bool
    confiancas: list[float]
    url_s3: str


class ResultadoAvistamento(BaseModel):
    id_avistamento: str
    arara_presente: bool
    frames_total: int
    frames_com_arara: int
    conf_maxima: float
    url_resultado: str
    frames: list[ResultadoFrame]


class ResultadoListagemCameras(BaseModel):
    cameras: list[str]


class DataComAvistamentos(BaseModel):
    data: str
    avistamentos: list[str]


class ResultadoListagemDatas(BaseModel):
    datas: list[DataComAvistamentos]


class ResultadoListagemImagens(BaseModel):
    urls: list[str]


def achar_melhor_pt() -> Path | None:
    candidatos = list(Path("runs").rglob("best.pt"))
    return max(candidatos, key=lambda p: p.stat().st_mtime) if candidatos else None


def montar_url_publica(key: str) -> str:
    regiao = s3_client.meta.region_name
    chave_codificada = quote(key, safe="/")
    if not regiao or regiao == "us-east-1":
        return f"https://{S3_BUCKET_NAME}.s3.us-east-1.amazonaws.com/{chave_codificada}"
    return f"https://{S3_BUCKET_NAME}.s3.us-east-1.amazonaws.com/{chave_codificada}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    global modelo, modelo_nome
    pesos = achar_melhor_pt()
    if not pesos:
        raise RuntimeError("Nao achei nenhum best.pt em runs/. Treine o modelo antes (4_treinar.py).")
    print(f"Usando modelo: {pesos}")
    modelo = YOLO(str(pesos))
    modelo_nome = pesos.name
    yield


app = FastAPI(title="Detector de Arara-Azul", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ORIGENS_PERMITIDAS,
    allow_methods=["*"],
    allow_headers=["*"],
)


def registrar_avistamento(
    *,
    timestamp: str,
    yolo_model: str,
    yolo_class: str,
    confiancas: list[float],
    qtd_individuos: int,
    urlimg: str,
    lat: float | None,
    longitude: float | None,
) -> None:
    configuracao = {
        "host": os.getenv("MYSQL_HOST"),
        "port": os.getenv("MYSQL_PORT"),
        "database": os.getenv("MYSQL_DATABASE"),
        "user": os.getenv("MYSQL_USER"),
        "password": os.getenv("MYSQL_PASSWORD"),
    }
    ausentes = [
        nome for nome in ("host", "port", "database", "user", "password")
        if not configuracao[nome]
    ]
    if ausentes:
        raise HTTPException(
            status_code=503,
            detail=(
                "Configure MYSQL_HOST, MYSQL_PORT, MYSQL_DATABASE, MYSQL_USER "
                "e MYSQL_PASSWORD para gravar avistamentos."
            ),
        )

    try:
        conexao = mysql.connector.connect(
            host=configuracao["host"],
            port=int(configuracao["port"]),
            database=configuracao["database"],
            user=configuracao["user"],
            password=configuracao["password"],
            connection_timeout=5,
        )
    except (mysql.connector.Error, ValueError) as exc:
        raise HTTPException(status_code=503, detail="Nao foi possivel conectar ao banco MySQL.") from exc

    cursor = None
    try:
        cursor = conexao.cursor()
        cursor.execute(
            """
            INSERT INTO avistamento (
                `timestamp`, yolo_model, yolo_class, yolo_confidences,
                yolo_confidence_avg, yolo_confidence_max, yolo_precision,
                yolo_recall, yolo_map50, qtd_individuos, urlimg, lat, `long`
            ) VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
            )
            """,
            (
                timestamp,
                yolo_model,
                yolo_class,
                json.dumps(confiancas),
                round(sum(confiancas) / len(confiancas), 4),
                round(max(confiancas), 4),
                None,
                None,
                None,
                qtd_individuos,
                urlimg,
                round(lat, 6) if lat is not None else None,
                round(longitude, 6) if longitude is not None else None,
            ),
        )
        conexao.commit()
    except mysql.connector.Error as exc:
        conexao.rollback()
        raise HTTPException(status_code=502, detail="Falha ao gravar o avistamento no MySQL.") from exc
    finally:
        if cursor is not None:
            cursor.close()
        conexao.close()


@app.post("/detectar", response_model=ResultadoDeteccao)
def detectar(
    imagem: UploadFile = File(...),
    lat: float = Form(...),
    longitude: float = Form(..., alias="long"),
) -> ResultadoDeteccao:
    if not -90 <= lat <= 90:
        raise HTTPException(status_code=400, detail="lat deve estar entre -90 e 90.")
    if not -180 <= longitude <= 180:
        raise HTTPException(status_code=400, detail="long deve estar entre -180 e 180.")

    nome_arquivo = re.split(r"[\\/]", imagem.filename or "")[-1]
    sufixo = Path(nome_arquivo).suffix.lower()
    if sufixo not in EXTENSOES_VALIDAS:
        raise HTTPException(status_code=400, detail=f"Extensao nao suportada: {sufixo or '(nenhuma)'}")

    request_id = uuid.uuid4().hex
    prefixo = f"{PREFIXO_AVISTAMENTOS}/{CAMERA_DETECTAR}/{datetime.now(timezone.utc):%Y-%m-%d}/{request_id}"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        entrada = tmp_dir / f"{request_id}{sufixo}"
        with entrada.open("wb") as f:
            f.write(imagem.file.read())

        s3_key_original = f"{prefixo}/{nome_arquivo}"
        try:
            s3_client.upload_file(str(entrada), S3_TRUSTED_BUCKET_NAME, s3_key_original)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Falha ao enviar imagem original para o S3: {exc}") from exc

        resultados = modelo.predict(
            source=str(entrada), conf=CONF, iou=IOU, save=True,
            project=str(tmp_dir), name="saida", exist_ok=True,
        )
        if not resultados:
            raise HTTPException(status_code=500, detail="Falha ao processar a imagem.")

        r = resultados[0]
        arara_presente = len(r.boxes) > 0

        url_s3 = ""
        if arara_presente:
            # o Ultralytics sempre salva a imagem processada em .jpg
            arquivo_saida = Path(r.save_dir) / f"{entrada.stem}.jpg"
            if not arquivo_saida.exists():
                raise HTTPException(status_code=500, detail="Imagem processada nao encontrada apos a deteccao.")

            s3_key = f"{prefixo}/{nome_arquivo}"
            try:
                s3_client.upload_file(
                    str(arquivo_saida),
                    S3_BUCKET_NAME,
                    s3_key,
                    ExtraArgs={"ContentType": "image/jpeg"},
                )
            except Exception as exc:
                raise HTTPException(status_code=502, detail=f"Falha ao enviar imagem para o S3: {exc}") from exc
            url_s3 = montar_url_publica(s3_key)

            confiancas = [round(float(conf), 4) for conf in r.boxes.conf.tolist()]
            classes_detectadas = sorted({
                str(r.names[int(class_id)]) for class_id in r.boxes.cls.tolist()
            })
            registrar_avistamento(
                timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                yolo_model=modelo_nome or "desconhecido",
                yolo_class=", ".join(classes_detectadas),
                confiancas=confiancas,
                qtd_individuos=len(r.boxes),
                urlimg=url_s3,
                lat=lat,
                longitude=longitude,
            )
        else:
            try:
                s3_client.put_object(Bucket=S3_BUCKET_NAME, Key=f"{prefixo}/", Body=b"")
            except Exception as exc:
                raise HTTPException(
                    status_code=502,
                    detail=f"Falha ao criar a pasta vazia do avistamento no S3: {exc}",
                ) from exc

    return ResultadoDeteccao(arara_presente=arara_presente, url_s3=url_s3)


@app.get("/listagem-cameras", response_model=ResultadoListagemCameras)
def listagem_cameras() -> ResultadoListagemCameras:
    prefixo = f"{PREFIXO_AVISTAMENTOS}/"
    try:
        paginador = s3_client.get_paginator("list_objects_v2")
        paginas = paginador.paginate(
            Bucket=S3_BUCKET_NAME,
            Prefix=prefixo,
            Delimiter="/",
        )
        cameras = {
            item["Prefix"][len(prefixo):].rstrip("/")
            for pagina in paginas
            for item in pagina.get("CommonPrefixes", [])
            if item.get("Prefix", "").startswith(prefixo)
            and item["Prefix"][len(prefixo):].rstrip("/")
        }
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Falha ao listar câmeras no S3: {exc}") from exc

    return ResultadoListagemCameras(cameras=sorted(cameras))


@app.get("/listagem-datas/{camera_id}", response_model=ResultadoListagemDatas)
def listagem_datas(camera_id: str) -> ResultadoListagemDatas:
    if not _ID_VALIDO.fullmatch(camera_id):
        raise HTTPException(
            status_code=400,
            detail="camera_id invalido: use so letras, numeros, '-' e '_' (ate 64).",
        )

    prefixo = f"{PREFIXO_AVISTAMENTOS}/{camera_id}/"
    try:
        paginador = s3_client.get_paginator("list_objects_v2")
        paginas_datas = paginador.paginate(
            Bucket=S3_BUCKET_NAME,
            Prefix=prefixo,
            Delimiter="/",
        )
        datas_com_avistamentos = []
        for pagina in paginas_datas:
            for item in pagina.get("CommonPrefixes", []):
                prefixo_data = item.get("Prefix", "")
                if not prefixo_data.startswith(prefixo):
                    continue
                nome_data = prefixo_data[len(prefixo):].rstrip("/")
                if not _eh_data_iso(nome_data):
                    continue

                paginas_avistamentos = paginador.paginate(
                    Bucket=S3_BUCKET_NAME,
                    Prefix=prefixo_data,
                    Delimiter="/",
                )
                avistamentos = set()
                for pagina_avistamentos in paginas_avistamentos:
                    for item_avistamento in pagina_avistamentos.get("CommonPrefixes", []):
                        prefixo_avistamento = item_avistamento.get("Prefix", "")
                        if prefixo_avistamento.startswith(prefixo_data):
                            id_avistamento = prefixo_avistamento[len(prefixo_data):].rstrip("/")
                            if id_avistamento:
                                avistamentos.add(id_avistamento)
                datas_com_avistamentos.append({
                    "data": nome_data,
                    "avistamentos": sorted(avistamentos),
                })
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Falha ao listar datas e avistamentos da câmera no S3: {exc}",
        ) from exc

    return ResultadoListagemDatas(
        datas=sorted(datas_com_avistamentos, key=lambda item: item["data"]),
    )


def _eh_data_iso(valor: str) -> bool:
    try:
        return date.fromisoformat(valor).isoformat() == valor
    except ValueError:
        return False


@app.get(
    "/listagem-imagens/{camera_id}/{data}/{id_avistamento}",
    response_model=ResultadoListagemImagens,
)
def listagem_imagens(
    camera_id: str,
    data: str,
    id_avistamento: str,
) -> ResultadoListagemImagens:
    if not _ID_VALIDO.fullmatch(camera_id):
        raise HTTPException(
            status_code=400,
            detail="camera_id invalido: use so letras, numeros, '-' e '_' (ate 64).",
        )
    if not _ID_VALIDO.fullmatch(id_avistamento):
        raise HTTPException(
            status_code=400,
            detail="id_avistamento invalido: use so letras, numeros, '-' e '_' (ate 64).",
        )
    if not _eh_data_iso(data):
        raise HTTPException(status_code=400, detail="data invalida: use o formato YYYY-MM-DD.")

    prefixo = f"{PREFIXO_AVISTAMENTOS}/{camera_id}/{data}/{id_avistamento}/"
    try:
        paginador = s3_client.get_paginator("list_objects_v2")
        paginas = paginador.paginate(Bucket=S3_BUCKET_NAME, Prefix=prefixo)
        chaves_imagens = {
            objeto["Key"]
            for pagina in paginas
            for objeto in pagina.get("Contents", [])
            if objeto.get("Key", "").startswith(prefixo)
            and Path(objeto["Key"]).suffix.lower() in EXTENSOES_VALIDAS
        }
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Falha ao listar imagens da câmera no S3: {exc}",
        ) from exc

    return ResultadoListagemImagens(urls=[
        montar_url_publica(chave) for chave in sorted(chaves_imagens)
    ])


def _enviar_json(bucket: str, key: str, dados) -> None:
    s3_client.put_object(Bucket=bucket, Key=key, ContentType="application/json",
                         Body=json.dumps(dados, ensure_ascii=False, indent=2).encode("utf-8"))


def _data_do_avistamento(metadados) -> datetime | None:
    """Data/hora (UTC) do campo "inicio" do metadata da borda, se existir e for valido."""
    if not isinstance(metadados, dict) or not isinstance(metadados.get("inicio"), str):
        return None
    try:
        inicio = datetime.fromisoformat(metadados["inicio"])
    except ValueError:
        return None
    if inicio.tzinfo is None:
        inicio = inicio.replace(tzinfo=timezone.utc)
    return inicio.astimezone(timezone.utc)


@app.post("/avistamento", response_model=ResultadoAvistamento)
def avistamento(
    imagens: list[UploadFile] = File(...),
    camera_id: str = Form("cam01"),
    id_avistamento: str | None = Form(None),
    metadata: str | None = Form(None),
    lat: float | None = Form(None),
    longitude: float | None = Form(None, alias="long"),
) -> ResultadoAvistamento:
    # ---- validacoes (antes de gravar qualquer coisa no S3) ----
    if not imagens:
        raise HTTPException(status_code=400, detail="Envie pelo menos uma imagem no campo 'imagens'.")
    if len(imagens) > MAX_FRAMES_AVISTAMENTO:
        raise HTTPException(status_code=400,
                            detail=f"Maximo de {MAX_FRAMES_AVISTAMENTO} imagens por avistamento "
                                   f"(recebidas: {len(imagens)}).")
    if not _ID_VALIDO.match(camera_id):
        raise HTTPException(status_code=400,
                            detail="camera_id invalido: use so letras, numeros, '-' e '_' (ate 64).")
    if id_avistamento is not None and not _ID_VALIDO.match(id_avistamento):
        raise HTTPException(status_code=400,
                            detail="id_avistamento invalido: use so letras, numeros, '-' e '_' (ate 64).")
    sufixos = [Path(img.filename or "").suffix.lower() for img in imagens]
    invalidas = [img.filename or "(sem nome)" for img, suf in zip(imagens, sufixos)
                 if suf not in EXTENSOES_VALIDAS]
    if invalidas:
        raise HTTPException(status_code=400, detail=f"Extensao nao suportada em: {', '.join(invalidas)}")
    metadados_borda = None
    if metadata:
        try:
            metadados_borda = json.loads(metadata)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail=f"metadata nao e um JSON valido: {exc}") from exc
    if (lat is None) != (longitude is None):
        raise HTTPException(status_code=400, detail="Envie lat e long juntos.")
    if lat is not None and not -90 <= lat <= 90:
        raise HTTPException(status_code=400, detail="lat deve estar entre -90 e 90.")
    if longitude is not None and not -180 <= longitude <= 180:
        raise HTTPException(status_code=400, detail="long deve estar entre -180 e 180.")

    id_avistamento = id_avistamento or uuid.uuid4().hex
    recebido_em = datetime.now(timezone.utc)
    # a data da pasta e a do AVISTAMENTO: um reenvio atrasado (fila da borda) cai na
    # mesma pasta do envio original, mesmo que seja reenviado em outro dia
    data_pasta = _data_do_avistamento(metadados_borda) or recebido_em
    prefixo = f"{PREFIXO_AVISTAMENTOS}/{camera_id}/{data_pasta:%Y-%m-%d}/{id_avistamento}"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        # ---- salva os frames com nomes padronizados e sobe os originais (trusted) ----
        entradas: list[Path] = []
        for i, (img, suf) in enumerate(zip(imagens, sufixos), 1):
            entrada = tmp_dir / f"frame_{i:03d}{suf}"
            entrada.write_bytes(img.file.read())
            entradas.append(entrada)
        try:
            for entrada in entradas:
                s3_client.upload_file(str(entrada), S3_TRUSTED_BUCKET_NAME, f"{prefixo}/{entrada.name}")
            if metadados_borda is not None:
                _enviar_json(S3_TRUSTED_BUCKET_NAME, f"{prefixo}/metadata.json", metadados_borda)
        except Exception as exc:
            raise HTTPException(status_code=502,
                                detail=f"Falha ao enviar os frames originais para o S3: {exc}") from exc

        # ---- deteccao com o modelo especializado (todos os frames de uma vez) ----
        resultados = modelo.predict(
            source=[str(p) for p in entradas], conf=CONF, iou=IOU, save=True,
            project=str(tmp_dir), name="saida", exist_ok=True, verbose=False,
        )
        if len(resultados) != len(entradas):
            raise HTTPException(status_code=500, detail="Falha ao processar as imagens do avistamento.")

        # ---- sobe somente frames com deteccao (client) e monta o resultado ----
        frames: list[ResultadoFrame] = []
        try:
            for i, (img, entrada, r) in enumerate(zip(imagens, entradas, resultados), 1):
                confs = sorted((round(float(c), 4) for c in r.boxes.conf.tolist()), reverse=True)
                url_s3 = ""
                if confs:
                    # o Ultralytics sempre salva a imagem processada em .jpg
                    arquivo_saida = Path(r.save_dir) / f"{entrada.stem}.jpg"
                    if not arquivo_saida.exists():
                        raise HTTPException(status_code=500,
                                            detail=f"Imagem processada nao encontrada: {arquivo_saida.name}")
                    key = f"{prefixo}/{entrada.stem}_det.jpg"
                    s3_client.upload_file(str(arquivo_saida), S3_BUCKET_NAME, key)
                    url_s3 = montar_url_publica(key)
                frames.append(ResultadoFrame(
                    indice=i, arquivo_enviado=img.filename or entrada.name,
                    arara_presente=bool(confs), confiancas=confs, url_s3=url_s3,
                ))
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=502,
                                detail=f"Falha ao enviar os frames processados para o S3: {exc}") from exc

    # ---- decisao pelo avistamento inteiro ----
    frames_com_arara = sum(f.arara_presente for f in frames)
    minimo = min(MIN_FRAMES_ARARA, len(frames))   # com 1 frame so, vale a deteccao dele
    conf_maxima = max((f.confiancas[0] for f in frames if f.confiancas), default=0.0)

    key_resultado = f"{prefixo}/resultado.json"
    resultado = ResultadoAvistamento(
        id_avistamento=id_avistamento,
        arara_presente=frames_com_arara >= minimo,
        frames_total=len(frames),
        frames_com_arara=frames_com_arara,
        conf_maxima=conf_maxima,
        url_resultado=montar_url_publica(key_resultado),
        frames=frames,
    )
    try:
        _enviar_json(S3_BUCKET_NAME, key_resultado, {
            **resultado.model_dump(),
            "camera_id": camera_id,
            "recebido_em": recebido_em.isoformat(),
            "regra": {"conf": CONF, "iou": IOU, "min_frames_arara": minimo},
            "metadata_borda": metadados_borda,
        })
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Falha ao enviar resultado.json para o S3: {exc}") from exc

    if resultado.arara_presente:
        frame_representativo = max(
            (frame for frame in frames if frame.arara_presente),
            key=lambda frame: frame.confiancas[0],
        )
        resultado_frame = resultados[frame_representativo.indice - 1]
        classes_detectadas = sorted({
            str(resultado_frame.names[int(class_id)])
            for class_id in resultado_frame.boxes.cls.tolist()
        })
        registrar_avistamento(
            timestamp=data_pasta.isoformat(timespec="seconds"),
            yolo_model=modelo_nome or "desconhecido",
            yolo_class=", ".join(classes_detectadas),
            confiancas=frame_representativo.confiancas,
            qtd_individuos=len(resultado_frame.boxes),
            urlimg=frame_representativo.url_s3,
            lat=lat,
            longitude=longitude,
        )

    return resultado
