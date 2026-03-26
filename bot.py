import asyncio
import json
import logging
import os
from pathlib import Path

import fitz
import google.generativeai as genai
from telegram import Update
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN") or "8528561864:AAEiIp0VXq-uWlozYxuF9iYG0R0PUe0vyuM"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or "AIzaSyBwqvgxCph_D5kLvfDcOVTeWYbtrGcnFoY"

if not TELEGRAM_TOKEN or TELEGRAM_TOKEN == "PASTE_TELEGRAM_TOKEN_HERE":
    raise RuntimeError("Missing TELEGRAM_TOKEN (env var or direct value in bot.py)")
if not GEMINI_API_KEY or GEMINI_API_KEY == "PASTE_GEMINI_API_KEY_HERE":
    raise RuntimeError("Missing GEMINI_API_KEY (env var or direct value in bot.py)")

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


def create_resume_pdf(text: str, output_path: str) -> None:
    doc = fitz.open()
    page = doc.new_page()
    rect = fitz.Rect(50, 50, 545, 792 - 50)
    remaining = text.strip() or "No improved resume generated."

    while remaining:
        inserted = page.insert_textbox(
            rect,
            remaining,
            fontsize=11,
            fontname="helv",
            align=fitz.TEXT_ALIGN_LEFT,
        )

        if inserted >= 0:
            break

        approx_chars_per_page = max(1200, int(len(remaining) * 0.65))
        chunk = remaining[:approx_chars_per_page]
        split_index = chunk.rfind("\n")
        if split_index > 200:
            chunk = chunk[:split_index]
        else:
            split_index = approx_chars_per_page

        page.insert_textbox(
            rect,
            chunk,
            fontsize=11,
            fontname="helv",
            align=fitz.TEXT_ALIGN_LEFT,
        )
        remaining = remaining[len(chunk):].lstrip()
        if remaining:
            page = doc.new_page()

    doc.save(output_path)
    doc.close()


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
            await asyncio.to_thread(create_resume_pdf, improved_resume, str(output_pdf))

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