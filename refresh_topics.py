import json
import logging
import os
import re
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from http.client import HTTPException
from urllib.parse import quote
from urllib.request import urlopen
from xml.etree import ElementTree

import google.auth
from google import genai
from google.api_core.exceptions import PreconditionFailed
from google.auth.transport.requests import AuthorizedSession
from google.cloud import storage
from google.genai import types
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from lesson_material import generate_topic_lessons
from topic_catalog import TOPICS_OBJECT, TOPIC_COUNT, TopicCatalog, TopicList, TopicTitle, topic_key, topic_snapshot_object


logger = logging.getLogger("talky.refresh_topics")
KST = timezone(timedelta(hours=9))
TREND_REGIONS = ("KR", "US")
MAX_FEED_BYTES = 1_000_000
DEFAULT_MODEL = "gemini-3.5-flash-lite"
SHEETS_SCOPE = "https://www.googleapis.com/auth/spreadsheets"
TOPICS_SHEET_TAB = "Talky 추천 주제"
SHEETS_TIMEOUT_SECONDS = 15
TOPIC_CANDIDATE_COUNT = TOPIC_COUNT + 12
GENERATED_TOPIC_TEXT = re.compile(r"(?=.*[가-힣])[가-힣0-9 .,·…?!%()'\"‘’“”/:-]+\?")
TOPIC_TITLE_ADAPTER = TypeAdapter(TopicTitle)


class TopicCandidates(BaseModel):
    topics: list[str] = Field(min_length=TOPIC_COUNT, max_length=TOPIC_CANDIDATE_COUNT)


def fetch_recent_trends(region: str, now: datetime) -> list[str]:
    with urlopen(f"https://trends.google.com/trending/rss?geo={region}", timeout=10) as response:
        data = response.read(MAX_FEED_BYTES + 1)
    if len(data) > MAX_FEED_BYTES:
        raise ValueError("Trend feed exceeds the size limit")

    cutoff = now - timedelta(days=2)
    trends = []
    for item in ElementTree.fromstring(data).findall("./channel/item"):
        title = " ".join(item.findtext("title", "").split())
        try:
            published = parsedate_to_datetime(item.findtext("pubDate", ""))
        except ValueError:
            continue
        if title and published.tzinfo is not None and cutoff <= published <= now:
            trends.append(title[:100])
    return list(dict.fromkeys(trends))[:30]


def generate_topics(client: genai.Client, now: datetime, model: str) -> TopicList:
    trends = {}
    for region in TREND_REGIONS:
        try:
            recent = fetch_recent_trends(region, now)
        except (OSError, HTTPException, ElementTree.ParseError, ValueError):
            logger.warning("Could not load Google Trends for %s", region, exc_info=True)
            continue
        if recent:
            trends[region] = recent
    if not trends:
        raise RuntimeError("No fresh trends available")

    prompt = f"""
오늘은 한국 시간 {now.astimezone(KST).date()}입니다. Talky는 한국어 사용자를 위한 영어 회화 앱입니다.
대상은 직장 생활을 시작한 20대 후반부터 30대 후반까지의 한국 성인입니다.
아래 최근 이틀간 한국(KR)과 미국(US)의 급상승 검색어를 참고해,
이들이 영어로 의견과 근거, 경험을 나눌 수 있는 한국어 토론 질문 후보를 정확히 {TOPIC_CANDIDATE_COUNT}개 작성하세요.
- 질문의 모든 단어를 한글로 적으세요. 숫자, 공백, 문장부호는 사용할 수 있습니다.
  검색어에 영문, 한자, 일본어가 있어도 그대로 옮기지 말고 자연스러운 한국어로 바꾸세요.
  외국어 약어와 외래어도 "인공지능", "디지털 디톡스"처럼 한글로 적으세요.
- 질문마다 논점 하나를 담고 공백 포함 20~35자를 목표로 짧게 쓰세요. 허용 범위는 6~48자입니다.
  각 질문은 한 줄로 쓰고 물음표(?)로 끝내세요. 번호, 링크, 해시태그는 쓰지 마세요.
- 각 질문은 찬반이나 두 선택지 양쪽에 납득할 만한 이유가 있는 구체적인 결정으로 만드세요.
  예를 들어 성장과 안정, 편의와 비용, 자율과 공동 책임처럼 실제로 충돌하는 가치를 다루세요.
- 중립적인 말로 물으세요. "무조건", "불필요한", "극단적으로"처럼 답을 유도하는 표현은 쓰지 마세요.
  사실 확인형 질문이나 단순 취향 투표는 제외하세요.
  함께 할 수 있는 두 행동을 억지로 양자택일로 만들지 마세요.
- "회사에 부업 사실을 알려야 할까?", "역세권 원룸과 넓은 외곽집 중 어디에 살까?"처럼 쓰세요.
  찬반형과 양자택일형을 섞고, 완결된 문장으로 쓰세요. 같은 표현을 반복하거나 예시를 그대로 쓰지 마세요.
- 첫 직장과 이직, 급여와 부업, 주거와 소비, 연애·결혼과 가족, 건강과 여가, 인공지능과 디지털 생활을 고르게 다루세요.
  특정한 결혼 여부, 자녀 유무, 소득 수준을 전제로 삼지 마세요.
- 한국에서 실제로 겪을 법한 선택으로 최근 이슈를 바꾸세요. 관련성이 약한 검색어는 건너뛰고,
  표현만 바꾼 같은 논점은 반복하지 마세요.
- 검색어를 확인된 사실로 취급하지 마세요. 구체적인 사실이나 소문을 지어내지 마세요.
- 제출 전에 문항마다 서로 다른 두 답변과 각각의 설득력 있는 근거가 떠오르는지 점검하세요.
  한쪽 근거가 빈약하거나 사람마다 이유를 설명하기 어려운 문항은 다른 주제로 바꾸세요. 결과에는 질문만 담으세요.
- 마지막으로 한글 외 문자가 섞인 단어를 고치고, 모든 문항의 마지막 문자가 물음표(?)인지 확인하세요.

급상승 검색어: {json.dumps(trends, ensure_ascii=False)}
""".strip()
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_json_schema=TopicCandidates.model_json_schema(),
            max_output_tokens=8192,
        ),
    )
    candidates = TopicCandidates.model_validate_json(response.text or "")
    topics_by_key: dict[str, str] = {}
    for candidate in candidates.topics:
        try:
            topic = TOPIC_TITLE_ADAPTER.validate_python(candidate)
        except ValidationError:
            continue
        if GENERATED_TOPIC_TEXT.fullmatch(topic):
            topics_by_key.setdefault(topic_key(topic), topic)
        if len(topics_by_key) == TOPIC_COUNT:
            return TopicList(topics=list(topics_by_key.values()))
    raise ValueError(f"Only {len(topics_by_key)} valid Korean topics generated, expected {TOPIC_COUNT}")


def refresh_topics(
    bucket: storage.Bucket,
    client: genai.Client,
    model: str,
    *,
    refresh_after: datetime | None = None,
) -> TopicCatalog:
    now = datetime.now(timezone.utc)
    topics = None
    current_blob = bucket.get_blob(TOPICS_OBJECT)
    if current_blob is not None:
        try:
            current = TopicCatalog.model_validate_json(current_blob.download_as_bytes())
        except ValidationError:
            logger.warning("Replacing an invalid stored topic catalog")
        else:
            is_today = current.updatedAt.astimezone(KST).date() == now.astimezone(KST).date()
            refresh_requested = refresh_after is not None and current.updatedAt < refresh_after <= now
            if is_today and not refresh_requested:
                if current.lessonMaterials is not None:
                    logger.info("The topic catalog and lessons are already current for today")
                    return current
                topics = current.topics

    if topics is None:
        topics = generate_topics(client, now, model).topics
    materials = generate_topic_lessons(client, topics, model)
    catalog = TopicCatalog(
        topics=topics,
        lessonMaterials=materials,
        updatedAt=datetime.now(timezone.utc),
    )
    payload = catalog.model_dump_json()
    # Publish the immutable snapshot first so a selection survives the next daily refresh.
    bucket.blob(topic_snapshot_object(catalog.updatedAt)).upload_from_string(
        payload, content_type="application/json", if_generation_match=0,
    )
    try:
        bucket.blob(TOPICS_OBJECT).upload_from_string(
            payload,
            content_type="application/json",
            if_generation_match=current_blob.generation if current_blob is not None else 0,
        )
    except PreconditionFailed:
        logger.info("Another execution already updated the topic catalog")
        return TopicCatalog.model_validate_json(bucket.blob(TOPICS_OBJECT).download_as_bytes())
    logger.info("Published %d Talky topics and lessons at %s", len(catalog.topics), catalog.updatedAt.isoformat())
    return catalog


def topics_tab_exists(session: AuthorizedSession, spreadsheet_url: str) -> bool:
    response = session.get(
        spreadsheet_url,
        params={"fields": "sheets(properties(title))"},
        timeout=SHEETS_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return any(
        sheet["properties"]["title"] == TOPICS_SHEET_TAB
        for sheet in response.json().get("sheets", [])
    )


def sync_topics_to_sheet(spreadsheet_id: str, catalog: TopicCatalog) -> None:
    if catalog.lessonMaterials is None:
        raise ValueError("Cannot sync a catalog without English lessons")
    credentials, _ = google.auth.default(scopes=[SHEETS_SCOPE])
    spreadsheet_url = f"https://sheets.googleapis.com/v4/spreadsheets/{quote(spreadsheet_id, safe='')}"
    updated_at = catalog.updatedAt.astimezone(KST).isoformat(sep=" ", timespec="seconds")
    rows = [["번호", "추천 주제", "갱신 시각 (한국 시간)", "영어 수업 자료"]]
    rows.extend(
        [index, topic, updated_at, catalog.lessonMaterials[topic]]
        for index, topic in enumerate(catalog.topics, start=1)
    )
    cell_range = quote(f"'{TOPICS_SHEET_TAB}'!A1:D{len(rows)}", safe="")

    with AuthorizedSession(credentials) as session:
        if not topics_tab_exists(session, spreadsheet_url):
            response = session.post(
                f"{spreadsheet_url}:batchUpdate",
                json={"requests": [{"addSheet": {"properties": {"title": TOPICS_SHEET_TAB}}}]},
                timeout=SHEETS_TIMEOUT_SECONDS,
            )
            # A concurrent execution may have created the tab after the lookup.
            if response.status_code != 400 or not topics_tab_exists(session, spreadsheet_url):
                response.raise_for_status()

        response = session.put(
            f"{spreadsheet_url}/values/{cell_range}",
            params={"valueInputOption": "RAW"},
            json={"majorDimension": "ROWS", "values": rows},
            timeout=SHEETS_TIMEOUT_SECONDS,
        )
        response.raise_for_status()

    logger.info("Synced %d Talky topics and lessons to Google Sheets", len(catalog.topics))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    bucket = storage.Client().bucket(os.environ["GCS_BUCKET"])
    refresh_after = os.environ.get("TOPICS_REFRESH_AFTER")
    with genai.Client(
        api_key=os.environ["GEMINI_API_KEY"],
        http_options=types.HttpOptions(timeout=90_000),
    ) as gemini_client:
        catalog = refresh_topics(
            bucket,
            gemini_client,
            os.environ.get("TOPIC_GEMINI_MODEL", DEFAULT_MODEL),
            refresh_after=datetime.fromisoformat(refresh_after) if refresh_after else None,
        )

    spreadsheet_id = os.environ.get("TOPICS_SPREADSHEET_ID", "").strip()
    if spreadsheet_id:
        sync_topics_to_sheet(spreadsheet_id, catalog)
