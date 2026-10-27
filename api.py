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

Endpoint:
    POST /detectar   (multipart/form-data, campo "imagem")

    Resposta 200:
    {
        "arara_presente": true,
        "url_s3": "https://ai-pipeline-project-s3-client.s3.amazonaws.com/<arquivo>"
    }

Pre-requisitos:
    pip install fastapi uvicorn python-multipart
    Modelo treinado em runs/ (veja 4_treinar.py) e credenciais AWS configuradas
    (o bucket em S3_BUCKET_NAME precisa ter leitura publica configurada).
"""
from __future__ import annotations

import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import boto3
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from ultralytics import YOLO

# ------------------------------------------------------------------
CONF = 0.55        # confianca minima. Abaixo disto, consideramos "nao e arara".
IOU = 0.3          # menor = funde caixas sobrepostas (evita marcar a mesma arara 2x)
S3_BUCKET_NAME = "ai-pipeline-macaw-project-s3-client"
S3_TRUSTED_BUCKET_NAME = "ai-pipeline-macaw-project-s3-trusted"
EXTENSOES_VALIDAS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ORIGENS_PERMITIDAS = ["http://107.21.219.249/", "http://localhost:4200"]
# ------------------------------------------------------------------

modelo: YOLO | None = None
s3_client = boto3.client("s3")


class ResultadoDeteccao(BaseModel):
    arara_presente: bool
    url_s3: str


def achar_melhor_pt() -> Path | None:
    candidatos = list(Path("runs").rglob("best.pt"))
    return max(candidatos, key=lambda p: p.stat().st_mtime) if candidatos else None


def montar_url_publica(key: str) -> str:
    regiao = s3_client.meta.region_name
    if not regiao or regiao == "us-east-1":
        return f"https://{S3_BUCKET_NAME}.s3.us-east-1.amazonaws.com/{key}"
    return f"https://{S3_BUCKET_NAME}.s3.us-east-1.amazonaws.com/{key}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    global modelo
    pesos = achar_melhor_pt()
    if not pesos:
        raise RuntimeError("Nao achei nenhum best.pt em runs/. Treine o modelo antes (4_treinar.py).")
    print(f"Usando modelo: {pesos}")
    modelo = YOLO(str(pesos))
    yield


app = FastAPI(title="Detector de Arara-Azul", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ORIGENS_PERMITIDAS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/detectar", response_model=ResultadoDeteccao)
def detectar(imagem: UploadFile = File(...)) -> ResultadoDeteccao:
    sufixo = Path(imagem.filename or "").suffix.lower()
    if sufixo not in EXTENSOES_VALIDAS:
        raise HTTPException(status_code=400, detail=f"Extensao nao suportada: {sufixo or '(nenhuma)'}")

    request_id = uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        entrada = tmp_dir / f"{request_id}{sufixo}"
        with entrada.open("wb") as f:
            f.write(imagem.file.read())

        s3_key_original = f"{request_id}{sufixo}"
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

        # o Ultralytics sempre salva a imagem processada em .jpg, independente do formato de entrada
        arquivo_saida = Path(r.save_dir) / f"{entrada.stem}.jpg"
        if not arquivo_saida.exists():
            raise HTTPException(status_code=500, detail="Imagem processada nao encontrada apos a deteccao.")

        s3_key = f"{request_id}.jpg"
        try:
            s3_client.upload_file(str(arquivo_saida), S3_BUCKET_NAME, s3_key)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Falha ao enviar imagem para o S3: {exc}") from exc

    return ResultadoDeteccao(arara_presente=arara_presente, url_s3=montar_url_publica(s3_key))
