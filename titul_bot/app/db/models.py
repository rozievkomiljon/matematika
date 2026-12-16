"""SQLAlchemy 2.0 ORM models for the Titul Varaq scanner."""

import re
from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.session import Base


SUPPORTED_VARIANTS: tuple[str, ...] = ("1", "2", "3", "4")

GROUP_CATEGORIES: tuple[str, ...] = (
    "Milliy Sertifikat",
    "DTM",
    "Olimpiada",
    "Maktab",
    "Boshqa",
)


def normalize_group_category(raw: Any) -> str:
    """Normalize a group category to one of ``GROUP_CATEGORIES`` (default ``"Boshqa"``)."""
    text = str(raw or "").strip()
    if not text:
        return "Boshqa"
    low = text.lower()
    for cat in GROUP_CATEGORIES:
        if cat.lower() == low:
            return cat
    return "Boshqa"


def parse_variant_label(raw: Any) -> str | None:
    """Parse a variant label into a canonical digit string (``"1"``..``"4"``).

    Accepts ``1``, ``"1"``, ``"V2"``, ``"v2"``, ``"Variant 2"``, ``"2-variant"``.
    Returns ``None`` if empty or unrecognized.
    """
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        s = str(raw)
        return s if s in SUPPORTED_VARIANTS else None
    text = str(raw).strip()
    if not text:
        return None
    if text in SUPPORTED_VARIANTS:
        return text
    m = re.search(r"(?:^|[^0-9])([1-4])(?:[^0-9]|$)", text)
    if m:
        return m.group(1)
    return None


def normalize_variant(raw: Any, default: str = "1") -> str:
    """Normalize any variant value to ``"1"``..``"4"``, falling back to ``default``."""
    return parse_variant_label(raw) or default


def default_sections_json() -> list[dict]:
    """Default exam layout: 35 closed (mcq_4) + 10 open (open_single)."""
    return [
        {"type": "mcq_4", "start": 1, "end": 35},
        {"type": "open_single", "start": 36, "end": 45},
    ]


class Teacher(Base):
    __tablename__ = "teachers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    telegram_id: Mapped[int] = mapped_column(
        BigInteger, unique=True, nullable=False, index=True
    )
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False
    )

    exams: Mapped[list["Exam"]] = relationship(
        back_populates="teacher", cascade="all, delete-orphan"
    )
    groups: Mapped[list["StudentGroup"]] = relationship(
        back_populates="teacher", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Teacher(id={self.id}, telegram_id={self.telegram_id}, full_name={self.full_name!r})"


class StudentGroup(Base):
    __tablename__ = "student_groups"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    teacher_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("teachers.id"), nullable=False, index=True
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    category: Mapped[str | None] = mapped_column(
        String(64), nullable=True, default="Boshqa", server_default="Boshqa"
    )
    schedule_note: Mapped[str | None] = mapped_column(
        String(255), nullable=True, default=None
    )
    roster_json: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    telegram_chat_id: Mapped[int | None] = mapped_column(
        BigInteger, nullable=True, default=None
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime,
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    teacher: Mapped["Teacher"] = relationship(back_populates="groups")
    exams: Mapped[list["Exam"]] = relationship(back_populates="group")
    students: Mapped[list["Student"]] = relationship(
        back_populates="group", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"StudentGroup(id={self.id}, name={self.name!r}, teacher_id={self.teacher_id})"


class Student(Base):
    __tablename__ = "students"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    group_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("student_groups.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    telegram_user_id: Mapped[int | None] = mapped_column(
        BigInteger, nullable=True, index=True, default=None
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False
    )

    group: Mapped["StudentGroup | None"] = relationship(back_populates="students")

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Student(id={self.id}, full_name={self.full_name!r}, group_id={self.group_id})"


class Exam(Base):
    __tablename__ = "exams"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    teacher_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("teachers.id"), nullable=False, index=True
    )
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    group_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("student_groups.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    group_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    closed_count: Mapped[int] = mapped_column(Integer, nullable=False, default=35)
    open_count: Mapped[int] = mapped_column(Integer, nullable=False, default=10)
    answer_key_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    # Multi-variant answer keys: {"1": {"closed": ..., "open": ...}, "2": {...}}
    variants_json: Mapped[dict | None] = mapped_column(
        JSON, nullable=True, default=None
    )
    # Dynamic layout: list of {"type": "...", "start": N, "end": M}
    # Supported types: "mcq_4" (A-D), "mcq_6" (A-F), "open_single", "open_ab" (a & b parts)
    sections_json: Mapped[list[dict]] = mapped_column(
        JSON, nullable=False, default=default_sections_json
    )
    # Normalized coordinate map produced by the PDF generator for this exam
    template_map_json: Mapped[dict | None] = mapped_column(
        JSON, nullable=True, default=None
    )
    # Optional student roster for fuzzy OCR name matching
    roster_json: Mapped[list[str] | None] = mapped_column(
        JSON, nullable=True, default=None
    )
    telegram_chat_id: Mapped[int | None] = mapped_column(
        BigInteger, nullable=True, default=None
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False
    )

    teacher: Mapped["Teacher"] = relationship(back_populates="exams")
    group: Mapped["StudentGroup | None"] = relationship(back_populates="exams")
    submissions: Mapped[list["Submission"]] = relationship(
        back_populates="exam", cascade="all, delete-orphan"
    )

    @property
    def computed_closed_count(self) -> int:
        total = 0
        for section in self.sections_json or []:
            if section.get("type") in ("mcq_4", "mcq_6"):
                total += max(0, section.get("end", 0) - section.get("start", 0) + 1)
        return total

    @property
    def computed_open_count(self) -> int:
        total = 0
        for section in self.sections_json or []:
            if section.get("type") in ("open_single", "open_ab"):
                total += max(0, section.get("end", 0) - section.get("start", 0) + 1)
        return total

    def get_variants_map(self) -> dict[str, dict]:
        """Return configured ``{variant: answer_key}`` map (backward compatible).

        Legacy single-key exams with ``variants_json=None`` expose
        ``answer_key_json`` as Variant ``"1"``.
        """
        result: dict[str, dict] = {}
        raw_variants = self.variants_json if isinstance(self.variants_json, dict) else {}
        for k, v in raw_variants.items():
            norm_k = parse_variant_label(k)
            if norm_k and isinstance(v, dict) and v:
                result[norm_k] = v
        if "1" not in result and isinstance(self.answer_key_json, dict) and self.answer_key_json:
            result["1"] = self.answer_key_json
        return {k: result[k] for k in sorted(result, key=int)}

    @property
    def available_variants(self) -> list[str]:
        """Sorted list of configured variant keys (e.g. ``["1", "2"]``)."""
        vmap = self.get_variants_map()
        return list(vmap.keys()) if vmap else ["1"]

    @property
    def has_multiple_variants(self) -> bool:
        """True when 2 or more variants have answer keys configured."""
        return len(self.get_variants_map()) > 1

    def has_variant(self, variant: Any) -> bool:
        norm = parse_variant_label(variant)
        return bool(norm and norm in self.get_variants_map())

    def get_answer_key(self, variant: Any = "1", *, fallback: bool = True) -> dict:
        """Return the answer key dict for ``variant`` (default ``"1"``).

        Falls back cleanly to Variant ``"1"`` / ``answer_key_json`` when
        ``fallback=True`` so legacy callers never fail.
        """
        norm = normalize_variant(variant)
        vmap = self.get_variants_map()
        if norm in vmap:
            return vmap[norm]
        if not fallback:
            return {}
        if "1" in vmap:
            return vmap["1"]
        return self.answer_key_json if isinstance(self.answer_key_json, dict) else {}

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Exam(id={self.id}, title={self.title!r}, teacher_id={self.teacher_id})"


class Submission(Base):
    __tablename__ = "submissions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    exam_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("exams.id"), nullable=False, index=True
    )
    student_name: Mapped[str] = mapped_column(String(255), nullable=False)
    raw_ocr_name: Mapped[str] = mapped_column(String(255), nullable=False)
    variant: Mapped[str] = mapped_column(
        String(16), nullable=False, default="1", server_default="1"
    )
    # Float to support 0.5-point open answers (a/b parts)
    score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    total: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    percentage: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    answers_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    low_confidence_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    # Aggregated anomalies: blanks, double_marks, crossed_out, low_confidence
    anomalies_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    raw_image_path: Mapped[str] = mapped_column(String(512), nullable=False, default="")
    annotated_image_path: Mapped[str] = mapped_column(
        String(512), nullable=False, default=""
    )
    renamed_filename: Mapped[str] = mapped_column(
        String(255), nullable=False, default=""
    )
    telegram_file_id: Mapped[str | None] = mapped_column(
        String(255), nullable=True, default=None
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime,
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    exam: Mapped["Exam"] = relationship(back_populates="submissions")

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"Submission(id={self.id}, student_name={self.student_name!r}, "
            f"score={self.score}, total={self.total}, exam_id={self.exam_id})"
        )


class AllowedUser(Base):
    """Owner-managed whitelist entry authorizing a teacher/admin to use the bot."""

    __tablename__ = "allowed_users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    telegram_user_id: Mapped[int | None] = mapped_column(
        BigInteger, unique=True, nullable=True, index=True, default=None
    )
    username: Mapped[str | None] = mapped_column(
        String(255), nullable=True, index=True, default=None
    )
    full_name: Mapped[str | None] = mapped_column(
        String(255), nullable=True, default=None
    )
    role: Mapped[str] = mapped_column(
        String(32), nullable=False, default="teacher", server_default="teacher"
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default="1"
    )
    expires_at: Mapped[datetime | None] = mapped_column(
        DateTime, nullable=True, default=None
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"AllowedUser(id={self.id}, telegram_user_id={self.telegram_user_id}, "
            f"username={self.username!r}, role={self.role!r}, is_active={self.is_active})"
        )
