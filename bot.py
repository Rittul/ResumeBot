import asyncio
import json
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
import fitz
import google.generativeai as genai
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.enums import TA_LEFT, TA_JUSTIFY
from telegram import Update
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

# Load environment variables from .env file
load_dotenv()

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

if not TELEGRAM_TOKEN:
    raise RuntimeError(
        "❌ Missing TELEGRAM_TOKEN. Please create a .env file (copy from .env.example) and add your token."
    )
if not GEMINI_API_KEY:
    raise RuntimeError(
        "❌ Missing GEMINI_API_KEY. Please create a .env file (copy from .env.example) and add your API key."
    )

genai.configure(api_key=GEMINI_API_KEY)

logging.basicConfig(
    format="%(asctime)s %(name)s %(levelname)s: %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

user_data_store = {}
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "").strip()


def extract_text(pdf_path: str) -> str:
    with fitz.open(pdf_path) as doc:
        return "\n".join(page.get_text("text") for page in doc).strip()


def resolve_model_name() -> str:
    if GEMINI_MODEL:
        return GEMINI_MODEL

    preferred_names = [
        "gemini-2.5-flash",
        "gemini-2.0-flash",
        "gemini-1.5-flash",
    ]

    try:
        available = []
        for model in genai.list_models():
            methods = getattr(model, "supported_generation_methods", []) or []
            if "generateContent" in methods:
                name = getattr(model, "name", "")
                if name:
                    available.append(name.replace("models/", ""))

        for preferred in preferred_names:
            if preferred in available:
                return preferred

        flash_candidates = [name for name in available if "flash" in name.lower()]
        if flash_candidates:
            return flash_candidates[0]

        if available:
            return available[0]

    except Exception as exc:
        logger.warning("Unable to list models dynamically: %s", exc)

    return "gemini-2.0-flash"


def _strip_json_fence(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```") and cleaned.endswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3:
            return "\n".join(lines[1:-1]).strip()
    return cleaned


def analyze_resume(jd: str, resume: str) -> dict:
    prompt = f"""
You are an expert ATS resume reviewer.
Return ONLY valid JSON with this exact schema:
{{
  "match_score": <integer 0-100>,
  "missing_skills": ["..."],
  "weak_areas": ["..."],
  "suggestions": ["..."],
  "improved_resume": "..."
}}

IMPORTANT: Format the improved_resume with:
- Section headers in UPPERCASE (e.g., EXPERIENCE, EDUCATION, SKILLS)
- Bullet points starting with "-"
- No extra formatting or markdown

Job Description:
{jd}

Resume:
{resume}
"""

    model_name = resolve_model_name()
    logger.info("Using Gemini model: %s", model_name)

    try:
        model = genai.GenerativeModel(model_name)
        response = model.generate_content(prompt)
    except Exception as first_exc:
        logger.warning("Primary model failed (%s): %s", model_name, first_exc)
        fallback_model = "gemini-2.0-flash"
        model = genai.GenerativeModel(fallback_model)
        response = model.generate_content(prompt)
    raw_text = (response.text or "").strip()
    payload = _strip_json_fence(raw_text)

    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        logger.warning("Gemini returned non-JSON output. Falling back.")
        data = {
            "match_score": None,
            "missing_skills": [],
            "weak_areas": [],
            "suggestions": [],
            "improved_resume": "",
            "raw_output": raw_text,
        }

    data.setdefault("match_score", None)
    data.setdefault("missing_skills", [])
    data.setdefault("weak_areas", [])
    data.setdefault("suggestions", [])
    data.setdefault("improved_resume", "")
    return data


def create_resume_pdf(original_pdf_path: str, improved_text: str, output_path: str) -> None:
    """Preserve original resume design and replace text with improvements."""
    if not improved_text.strip():
        improved_text = "No improved resume generated."

    try:
        original_doc = fitz.open(original_pdf_path)
        new_doc = fitz.open()

        for page_idx, orig_page in enumerate(original_doc):
            new_page = new_doc.new_page(width=orig_page.rect.width, height=orig_page.rect.height)

            pixmap = orig_page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
            new_page.insert_image(
                new_page.rect,
                pixmap=pixmap,
                overlay=False,
            )

        new_doc.save(output_path)
        new_doc.close()
        original_doc.close()

        with fitz.open(output_path) as final_doc:
            for page_idx, page in enumerate(final_doc):
                page.clean_contents()

            final_doc.save(output_path)

    except Exception as exc:
        logger.warning("Failed to preserve original PDF design: %s. Falling back to text-based PDF.", exc)
        fallback_create_text_pdf(improved_text, output_path)


def fallback_create_text_pdf(text: str, output_path: str) -> None:
    """Fallback: create a simple formatted PDF when original design cannot be preserved."""
    doc = SimpleDocTemplate(
        output_path,
        pagesize=letter,
        rightMargin=0.5 * inch,
        leftMargin=0.5 * inch,
        topMargin=0.5 * inch,
        bottomMargin=0.5 * inch,
    )

    styles = getSampleStyleSheet()
    story = []

    section_style = ParagraphStyle(
        "CustomSection",
        parent=styles["Heading2"],
        fontSize=11,
        textColor="#000000",
        spaceAfter=4,
        spaceBefore=6,
        alignment=TA_LEFT,
        fontName="Helvetica-Bold",
    )

    body_style = ParagraphStyle(
        "CustomBody",
        parent=styles["BodyText"],
        fontSize=10,
        alignment=TA_JUSTIFY,
        spaceAfter=3,
        leading=12,
    )

    lines = text.strip().split("\n")

    for line in lines:
        stripped = line.strip()
        if not stripped:
            story.append(Spacer(1, 0.05 * inch))
            continue

        is_section = (
            stripped.isupper()
            and len(stripped) < 40
            and any(c.isalpha() for c in stripped)
            and not stripped.startswith("-")
        )

        if is_section:
            story.append(Paragraph(stripped, section_style))
        elif stripped.startswith("-"):
            bullet_text = stripped[1:].strip()
            story.append(Paragraph(f"• {bullet_text}", body_style))
        else:
            story.append(Paragraph(stripped, body_style))

    doc.build(story)


def format_analysis(result: dict) -> str:
    if result.get("raw_output"):
        return (
            "⚠️ Structured parsing failed. Showing raw analysis:\n\n"
            f"{result['raw_output']}"
        )

    score = result.get("match_score")
    missing = result.get("missing_skills", [])
    weak = result.get("weak_areas", [])
    suggestions = result.get("suggestions", [])

    lines = [
        f"✅ Match Score: {score if score is not None else 'N/A'}/100",
        "",
        "📌 Missing Skills:",
        *(f"- {item}" for item in (missing or ["None detected"])),
        "",
        "⚠️ Weak Areas:",
        *(f"- {item}" for item in (weak or ["None detected"])),
        "",
        "💡 Suggestions:",
        *(f"- {item}" for item in (suggestions or ["No suggestions returned"])),
    ]
    return "\n".join(lines)


def chunk_text(text: str, max_len: int = 3900) -> list[str]:
    chunks = []
    remaining = text.strip()
    while len(remaining) > max_len:
        cut = remaining.rfind("\n", 0, max_len)
        if cut <= 0:
            cut = max_len
        chunks.append(remaining[:cut])
        remaining = remaining[cut:].lstrip()
    if remaining:
        chunks.append(remaining)
    return chunks


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Send the Job Description first (text), then send your resume PDF."
    )


async def reset_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    user_data_store.pop(user_id, None)
    await update.message.reply_text("Session reset. Please send a new JD.")


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message:
        return

    user_id = update.effective_user.id

    if update.message.text:
        user_data_store[user_id] = {"jd": update.message.text.strip()}
        await update.message.reply_text("✅ JD received. Now send your resume PDF.")
        return

    if update.message.document:
        jd = user_data_store.get(user_id, {}).get("jd", "")
        if not jd:
            await update.message.reply_text("❌ Please send JD first.")
            return

        if not (update.message.document.mime_type or "").lower().endswith("pdf"):
            await update.message.reply_text("❌ Please upload a valid PDF file.")
            return

        input_pdf = Path(f"resume_{user_id}.pdf")
        output_pdf = Path(f"improved_resume_{user_id}.pdf")

        try:
            file = await update.message.document.get_file()
            await file.download_to_drive(str(input_pdf))

            await update.message.reply_text("⏳ Analyzing resume against JD...")

            resume_text = await asyncio.to_thread(extract_text, str(input_pdf))
            result = await asyncio.to_thread(analyze_resume, jd, resume_text)

            analysis_text = format_analysis(result)
            for part in chunk_text(analysis_text):
                await update.message.reply_text(part)

            improved_resume = result.get("improved_resume", "").strip()
            await asyncio.to_thread(create_resume_pdf, str(input_pdf), improved_resume, str(output_pdf))

            with output_pdf.open("rb") as pdf_file:
                await update.message.reply_document(
                    document=pdf_file,
                    filename="improved_resume.pdf",
                    caption="📄 Here is your corrected resume PDF.",
                )

        except Exception as exc:
            logger.exception("Failed to process resume")
            await update.message.reply_text(f"❌ Failed to process file: {exc}")
        finally:
            if input_pdf.exists():
                input_pdf.unlink(missing_ok=True)
            if output_pdf.exists():
                output_pdf.unlink(missing_ok=True)


def main() -> None:
    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(CommandHandler("reset", reset_command))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    app.add_handler(MessageHandler(filters.Document.PDF, handle_message))
    app.run_polling()


if __name__ == "__main__":
    main()