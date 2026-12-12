"""FSM states for the Titul Varaq Telegram bot (Aiogram 3).

States are grouped by feature so the dispatcher can register them cleanly.
"""

from __future__ import annotations

from aiogram.fsm.state import State, StatesGroup


class ExamCreation(StatesGroup):
    """Flow for creating a new exam dynamically."""

    waiting_for_title = State()        # Exam title (e.g. "9-sinf Trigonometriya")
    waiting_for_group = State()        # Group name (e.g. "9-A")
    waiting_for_preset = State()       # Preset or custom choice
    waiting_custom_closed = State()    # Custom: number of A-D closed questions
    waiting_custom_af = State()        # Custom: optional number of A-F questions
    waiting_custom_open = State()      # Custom: optional open count + type
    waiting_answer_key_method = State()  # Choose text vs scan
    waiting_answer_key_text = State()    # Enter answer key as text
    waiting_answer_key_scan = State()    # Send photo of master sheet
    waiting_for_roster = State()         # Paste or upload student roster list
    waiting_for_new_exam_title = State() # Rename exam title
    waiting_for_new_answer_key = State() # Edit answer key & bulk re-grade


class GroupManagement(StatesGroup):
    """Flow for creating, renaming, and managing teacher student groups."""

    waiting_for_group_name = State()
    waiting_for_new_group_name = State()
    waiting_for_group_roster = State()


class ScanSubmission(StatesGroup):
    """Flow for editing a scanned submission."""

    waiting_for_new_name = State()     # New student name
    waiting_for_new_score = State()    # New score (float)
    waiting_for_new_answer = State()   # New answer for one specific question


class ExportResults(StatesGroup):
    """Flow for choosing an exam to export results for."""

    choosing_exam = State()


# Backward-compatible alias used by some handlers.
CreateExam = ExamCreation
