"""SQLAlchemy 2.0 ORM models for the Titul Varaq scanner."""

from datetime import datetime

from sqlalchemy import (
    BigInteger,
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
    roster_json: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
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

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"StudentGroup(id={self.id}, name={self.name!r}, teacher_id={self.teacher_id})"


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
