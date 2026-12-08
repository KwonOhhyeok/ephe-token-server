import unicodedata
from datetime import datetime, timezone
from typing import Annotated, Self

from pydantic import AwareDatetime, BaseModel, Field, StringConstraints, field_validator, model_validator


TOPICS_OBJECT = "topics/latest.json"
TOPIC_COUNT = 50
TopicTitle = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=6, max_length=48)
]


def topic_key(topic: str) -> str:
    normalized = unicodedata.normalize("NFKC", topic).casefold()
    return "".join(char for char in normalized if char.isalnum())


def topic_snapshot_object(updated_at: datetime) -> str:
    timestamp = updated_at.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return f"topics/catalogs/{timestamp}.json"


class TopicList(BaseModel):
    topics: list[TopicTitle] = Field(min_length=TOPIC_COUNT, max_length=TOPIC_COUNT)

    @field_validator("topics")
    @classmethod
    def validate_topics(cls, topics: list[str]) -> list[str]:
        seen = set()
        for topic in topics:
            if (
                not topic.isprintable()
                or not topic.endswith("?")
                or not any("가" <= char <= "힣" for char in topic)
            ):
                raise ValueError("Each topic must be a single-line Korean question")
            key = topic_key(topic)
            if key in seen:
                raise ValueError("Topics must be distinct")
            seen.add(key)
        return topics


class TopicCatalog(TopicList):
    updatedAt: AwareDatetime
    lessonMaterials: dict[str, str] | None = None

    @model_validator(mode="after")
    def validate_lesson_materials(self) -> Self:
        if self.lessonMaterials is not None and (
            set(self.lessonMaterials) != set(self.topics)
            or any(not material.strip() for material in self.lessonMaterials.values())
        ):
            raise ValueError("Each topic must have exactly one non-empty lesson")
        return self
