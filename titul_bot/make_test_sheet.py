import inspect
import json
import sqlite3

import cv2

from app.services.sheet_generator import generate_exam_sheet, render_synthetic_sheet

conn = sqlite3.connect("titul.db")
row = conn.execute(
    "SELECT id, title, group_name, sections_json, template_map_json, answer_key_json "
    "FROM exams ORDER BY id DESC LIMIT 1"
).fetchone()
conn.close()
assert row, "Bazadan imtihon topilmadi! Avval botda imtihon yarating."

exam_id, title, group_name, sec_s, tmap_s, key_s = row
sections = json.loads(sec_s)
tmap = (
    json.loads(tmap_s)
    if tmap_s
    else generate_exam_sheet(exam_id, title or "Test", group_name or "G1", sections, "temp_sheet.pdf")
)
key = json.loads(key_s) if key_s else {}

closed_key = key.get("closed", key) if isinstance(key, dict) else {}
filled = {}
for i, (q, ans) in enumerate(closed_key.items()):
    if isinstance(ans, str) and ans in "ABCDEF":
        filled[str(q)] = "B" if (i < 2 and ans != "B") else ans

sig = inspect.signature(render_synthetic_sheet).parameters
kw = {
    "exam_id": exam_id,
    "sections": sections,
    "template_map": tmap,
    "filled_answers": filled,
    "student_name_text": "Karimov Alisher",
}
img = render_synthetic_sheet(**{k: v for k, v in kw.items() if k in sig})
cv2.imwrite("test_varaq.jpg", img)
print("TAYYOR -> test_varaq.jpg | exam_id =", exam_id)
