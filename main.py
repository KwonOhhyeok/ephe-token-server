import os
import logging
import uuid
import json
from datetime import datetime, timedelta, timezone
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import AwareDatetime, BaseModel, Field

import google.auth
from google import genai
from google.api_core.exceptions import NotFound
from google.genai import types
from google.cloud import storage
from google.auth.transport.requests import Request

from conversation_feedback import Feedback, FeedbackRequest, generate_feedback
from lesson_material import LessonUnavailableError, generate_custom_lesson
from topic_catalog import TOPICS_OBJECT, TopicCatalog, topic_snapshot_object


logger = logging.getLogger("talky.api")
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://talky.vivleap.com",
        "http://localhost:5173", # 개발용
    ],
    allow_credentials=False,  # 쿠키 인증 안 쓰면 False
    allow_methods=["*"],
    allow_headers=["*"],
)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY is not set")

GCS_BUCKET = os.environ.get("GCS_BUCKET")
if not GCS_BUCKET:
    raise RuntimeError("GCS_BUCKET is not set")


SIGNED_URL_TTL_SECONDS = int(os.environ.get("SIGNED_URL_TTL_SECONDS", "600"))

SERVICE_ACCOUNT_EMAIL = os.environ.get("SERVICE_ACCOUNT_EMAIL")

client = genai.Client(api_key=GEMINI_API_KEY)
storage_client = storage.Client()
bucket = storage_client.bucket(GCS_BUCKET)


class SessionCreateRequest(BaseModel):
    modelId: str


class SignUrlRequest(BaseModel):
    path: str
    contentType: str | None = None


def now_iso():
    return datetime.now(tz=timezone.utc).isoformat()


def session_prefix(session_id: str):
    return f"sessions/{session_id}"


def assert_session_path(session_id: str, path: str):
    normalized = path.lstrip("/")
    expected_prefix = f"{session_prefix(session_id)}/"
    if not normalized.startswith(expected_prefix):
        raise HTTPException(status_code=400, detail="path must be inside session prefix")
    if ".." in normalized.split("/"):
        raise HTTPException(status_code=400, detail="invalid path")
    return normalized


def _get_access_token():
    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    creds.refresh(Request())
    return creds.token

def put_signed_url(path: str, content_type: str):
    blob = bucket.blob(path)
    access_token = _get_access_token()

    return blob.generate_signed_url(
        version="v4",
        expiration=timedelta(seconds=SIGNED_URL_TTL_SECONDS),
        method="PUT",
        content_type=content_type,
        service_account_email=SERVICE_ACCOUNT_EMAIL,  # 서명에 사용할 SA 이메일
        access_token=access_token,                   # 방금 갱신한 토큰
    )

def get_signed_url(path: str):
    blob = bucket.blob(path)
    access_token = _get_access_token()

    return blob.generate_signed_url(
        version="v4",
        expiration=timedelta(seconds=SIGNED_URL_TTL_SECONDS),
        method="GET",
        service_account_email=SERVICE_ACCOUNT_EMAIL,
        access_token=access_token,
    )


@app.get("/healthz")
def healthz():
    return {"ok": True}


def read_topic_catalog(object_name: str) -> TopicCatalog:
    try:
        raw_catalog = bucket.blob(object_name).download_as_bytes(timeout=5, retry=None)
        return TopicCatalog.model_validate_json(raw_catalog)
    except NotFound:
        raise HTTPException(
            status_code=404,
            detail="Topic catalog has not been published",
            headers={"Cache-Control": "no-store"},
        )
    except Exception:
        logger.exception("Could not read the topic catalog")
        raise HTTPException(
            status_code=503,
            detail="Topic catalog unavailable",
            headers={"Cache-Control": "no-store"},
        )


@app.get("/api/topics")
def get_topics(response: Response) -> dict:
    catalog = read_topic_catalog(TOPICS_OBJECT)
    response.headers["Cache-Control"] = "public, max-age=300"
    return {
        "topics": catalog.topics,
        "updatedAt": catalog.updatedAt,
        "hasLessonMaterials": catalog.lessonMaterials is not None,
    }


@app.get("/api/topics/lesson")
def get_topic_lesson(
    response: Response,
    interest: Annotated[str, Query(min_length=2, max_length=120)],
    updatedAt: AwareDatetime,
) -> dict[str, str]:
    catalog = read_topic_catalog(topic_snapshot_object(updatedAt))
    material = (catalog.lessonMaterials or {}).get(interest.strip())
    if material is None:
        raise HTTPException(
            status_code=404,
            detail="The selected topic has no published lesson",
            headers={"Cache-Control": "no-store"},
        )
    response.headers["Cache-Control"] = "public, max-age=300"
    return {"lessonMaterial": material}


@app.post("/api/ephemeral-token")
def create_ephemeral_token():
    try:
        now = datetime.now(tz=timezone.utc)
        token = client.auth_tokens.create(
            config=types.CreateAuthTokenConfig(
                uses=1,
                expire_time=now + timedelta(minutes=30),
                new_session_expire_time=now + timedelta(minutes=1),
                http_options=types.HttpOptions(api_version="v1beta"),
            )
        )
        if not token.name:
            raise ValueError("Gemini returned an empty ephemeral token")
        return {"token": token.name, "expiresInSeconds": 60}

    except Exception as exc:
        logger.exception("Failed to create Gemini Live token")
        raise HTTPException(status_code=500, detail="Failed to create ephemeral token") from exc


@app.post("/api/session/create")
def create_session(req: SessionCreateRequest):
    try:
        session_id = str(uuid.uuid4())
        prefix = session_prefix(session_id)
        manifest_path = f"{prefix}/manifest.json"
        transcript_index_path = f"{prefix}/transcript/index.json"
        metadata = {
            "sessionId": session_id,
            "modelId": req.modelId,
            "createdAt": now_iso(),
            "bucket": GCS_BUCKET,
            "prefix": prefix,
        }

        # Optional bootstrap files for easier troubleshooting.
        bucket.blob(f"{prefix}/session.json").upload_from_string(
            data=json.dumps(metadata),
            content_type="application/json",
        )
        bucket.blob(transcript_index_path).upload_from_string(
            data='{"items":[]}',
            content_type="application/json",
        )

        return {
            "sessionId": session_id,
            "bucket": GCS_BUCKET,
            "prefix": prefix,
            "manifestPath": manifest_path,
            "manifestUploadUrl": put_signed_url(manifest_path, "application/json"),
            "manifestReadUrl": get_signed_url(manifest_path),
            "uploadUrlEndpoint": f"/api/session/{session_id}/upload-url",
            "readUrlEndpoint": f"/api/session/{session_id}/read-url",
            "createdAt": metadata["createdAt"],
        }
    except HTTPException:
        raise
    except Exception as e:
        print("session/create error:", repr(e))
        raise HTTPException(status_code=500, detail="Failed to create session")


@app.post("/api/session/{session_id}/upload-url")
def sign_upload_url(session_id: str, req: SignUrlRequest):
    try:
        content_type = req.contentType or "application/octet-stream"
        path = assert_session_path(session_id, req.path)
        return {"url": put_signed_url(path, content_type), "path": path}
    except HTTPException:
        raise
    except Exception as e:
        print("upload-url error:", repr(e))
        raise HTTPException(status_code=500, detail="Failed to sign upload URL")


@app.post("/api/session/{session_id}/read-url")
def sign_read_url(session_id: str, req: SignUrlRequest):
    try:
        path = assert_session_path(session_id, req.path)
        return {"url": get_signed_url(path), "path": path}
    except HTTPException:
        raise
    except Exception as e:
        print("read-url error:", repr(e))
        raise HTTPException(status_code=500, detail="Failed to sign read URL")


class GenerateLessonRequest(BaseModel):
    interest: str = Field(..., min_length=2, max_length=120)


@app.post("/api/generate-lesson")
def generate_lesson(req: GenerateLessonRequest) -> dict[str, str]:
    interest = req.interest.strip()
    if not interest:
        raise HTTPException(status_code=400, detail="interest is required")

    try:
        return {"lessonMaterial": generate_custom_lesson(client, interest)}
    except LessonUnavailableError as exc:
        raise HTTPException(status_code=503, detail="Custom lesson generation unavailable") from exc


@app.post("/api/conversation-feedback")
def create_conversation_feedback(req: FeedbackRequest, response: Response) -> Feedback:
    response.headers["Cache-Control"] = "no-store"
    utterances = [utterance.strip() for utterance in req.utterances if utterance.strip()]
    if not utterances:
        return Feedback(items=[])
    if sum(map(len, utterances)) > 120_000:
        raise HTTPException(status_code=413, detail="Transcript exceeds the feedback limit")
    try:
        return generate_feedback(client, utterances)
    except ValueError as exc:
        raise HTTPException(status_code=503, detail="Feedback generation unavailable") from exc
