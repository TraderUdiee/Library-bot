import os
import io
import re
import time
import asyncio
import threading
import requests
from flask import Flask
from pypdf import PdfReader
from supabase import create_client
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, ContextTypes, filters

TOKEN = os.environ['TELEGRAM_TOKEN']
OWNER_ID = int(os.environ['OWNER_ID'])
SUPABASE_URL = os.environ['SUPABASE_URL']
SUPABASE_KEY = os.environ['SUPABASE_KEY']
GOOGLE_API_KEY = os.environ['GOOGLE_API_KEY']

EMBED_MODEL = 'gemini-embedding-001'
EMBED_URL = f'https://generativelanguage.googleapis.com/v1beta/models/{EMBED_MODEL}:batchEmbedContents'
CHUNK_WORDS = 350
OVERLAP_WORDS = 50

VALID_PROGRAMS = ('FX', 'AU', 'PD', 'AC')
FORMAT_HELP = (
    'Please reply with the caption in this format:\n'
    'PROGRAM | Topic Name\n\n'
    'Valid program codes: FX, AU, PD, AC\n'
    'Example: FX | Risk Management'
)

supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

# ---------- Tiny web server so UptimeRobot can keep Render awake ----------
web = Flask(__name__)

@web.route('/')
def home():
    return 'Library bot is awake'

def run_web():
    port = int(os.environ.get('PORT', '10000'))
    web.run(host='0.0.0.0', port=port)

# ---------- Text cleanup, caption parsing, PDF reading and chunking ----------
def clean_text(text):
    text = (text or '').encode('utf-8', 'ignore').decode('utf-8', 'ignore')
    return re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)

def parse_caption(caption):
    text = (caption or '').strip()
    if '|' not in text:
        return None, None
    raw_program, raw_topic = text.split('|', 1)
    program = raw_program.strip().upper()
    topic = re.sub(r'\s+', ' ', clean_text(raw_topic)).strip()
    if program not in VALID_PROGRAMS or not topic:
        return None, None
    return program, topic

def read_pdf(data):
    reader = PdfReader(io.BytesIO(data))
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ''
        pages.append(clean_text(text))
    return '\n'.join(pages)

def split_into_chunks(text):
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text).strip()
    words = text.split()
    chunks = []
    step = CHUNK_WORDS - OVERLAP_WORDS
    for start in range(0, len(words), step):
        piece = words[start:start + CHUNK_WORDS]
        if len(piece) < 30 and chunks:
            break
        chunks.append(' '.join(piece))
    return chunks

# ---------- Google embeddings ----------
def embed_texts(texts):
    vectors = []
    for i in range(0, len(texts), 50):
        batch = texts[i:i + 50]
        body = {
            'requests': [
                {
                    'model': f'models/{EMBED_MODEL}',
                    'content': {'parts': [{'text': t}]},
                    'taskType': 'RETRIEVAL_DOCUMENT',
                    'outputDimensionality': 768,
                }
                for t in batch
            ]
        }
        res = None
        last_err = None
        for attempt in range(4):
            try:
                res = requests.post(
                    EMBED_URL,
                    params={'key': GOOGLE_API_KEY},
                    json=body,
                    timeout=60,
                )
            except requests.RequestException as err:
                last_err = err
                if attempt < 3:
                    time.sleep(5 * (attempt + 1))
                    continue
                raise RuntimeError(f'Embedding request failed: {err}') from err
            last_err = None
            if res.status_code == 200:
                break
            if res.status_code == 429:
                if attempt < 3:
                    time.sleep(20 * (attempt + 1))
                    continue
                raise RuntimeError('Embedding kept hitting the rate limit. Try again in a few minutes.')
            raise RuntimeError(f'Embedding failed: {res.status_code} {res.text[:200]}')
        else:
            if last_err:
                raise RuntimeError(f'Embedding request failed: {last_err}')
            raise RuntimeError('Embedding kept hitting the rate limit. Try again in a few minutes.')
        batch_vectors = [e['values'] for e in res.json().get('embeddings', [])]
        if len(batch_vectors) != len(batch):
            raise RuntimeError(
                f'Embedding count mismatch: expected {len(batch)}, got {len(batch_vectors)}'
            )
        vectors.extend(batch_vectors)
    return vectors

# ---------- Saving to Supabase ----------
def save_chunks(program, topic, source_file, chunks, vectors):
    supabase.table('lesson_chunks').delete().eq('program', program).eq('topic', topic).execute()
    rows = [
        {
            'program': program,
            'topic': topic,
            'source_file': source_file,
            'chunk_index': i,
            'content': chunks[i],
            'embedding': vectors[i],
        }
        for i in range(len(chunks))
    ]
    for i in range(0, len(rows), 50):
        supabase.table('lesson_chunks').insert(rows[i:i + 50]).execute()

def list_topics():
    counts = {}
    start = 0
    page_size = 1000
    while True:
        res = (
            supabase.table('lesson_chunks')
            .select('program, topic')
            .range(start, start + page_size - 1)
            .execute()
        )
        rows = res.data or []
        for row in rows:
            key = (row['program'], row['topic'])
            counts[key] = counts.get(key, 0) + 1
        if len(rows) < page_size:
            break
        start += page_size
    return counts

# ---------- Helpers ----------
def is_owner(update):
    return update.effective_user and update.effective_user.id == OWNER_ID

async def send_long(message, text):
    limit = 4000
    while text:
        if len(text) <= limit:
            await message.reply_text(text)
            break
        split_at = text.rfind('\n', 0, limit)
        if split_at <= 0:
            split_at = limit
        await message.reply_text(text[:split_at].strip())
        text = text[split_at:].strip()

async def process_pdf(update, context, file_id, source_file, program, topic):
    context.user_data['processing'] = True
    await update.message.reply_text(
        f'Got it. Working on "{program} | {topic}". This can take a minute.'
    )
    try:
        tg_file = await context.bot.get_file(file_id)
        data = bytes(await tg_file.download_as_bytearray())
        text = await asyncio.to_thread(read_pdf, data)
        if len(text.split()) < 50:
            await update.message.reply_text(
                'I could not read much text from that PDF. It may be scanned images. '
                'Please send a PDF with real text.'
            )
            return
        chunks = split_into_chunks(text)
        vectors = await asyncio.to_thread(embed_texts, chunks)
        await asyncio.to_thread(save_chunks, program, topic, source_file, chunks, vectors)
        await update.message.reply_text(
            f'Saved {len(chunks)} chunks under "{program} | {topic}".'
        )
    except Exception as err:
        print('Upload error:', err, flush=True)
        context.user_data['pending_pdf'] = {
            'file_id': file_id,
            'source_file': source_file,
        }
        await update.message.reply_text(
            f'Something went wrong: {str(err)[:200]}\n\n'
            'No need to re-send the PDF. Reply with the caption again to retry, or send /cancel.'
        )
    finally:
        context.user_data['processing'] = False

# ---------- Telegram handlers ----------
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_owner(update) or not update.message:
        return
    await update.message.reply_text(
        'Send me a lesson PDF (caption is optional). '
        'If you send it without a caption, I will ask you for it.\n\n'
        'Caption format:\n'
        'PROGRAM | Topic Name\n'
        'Valid program codes: FX, AU, PD, AC\n'
        'Example: FX | Risk Management\n\n'
        'Commands:\n'
        '/topics - see what is stored\n'
        '/cancel - cancel a waiting PDF'
    )

async def topics(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_owner(update) or not update.message:
        return
    try:
        counts = await asyncio.to_thread(list_topics)
    except Exception as err:
        print('Topics error:', err, flush=True)
        await update.message.reply_text('I could not read the database right now.')
        return
    if not counts:
        await update.message.reply_text('No lessons stored yet.')
        return
    lines = [
        f'{program} | {name}: {n} chunks'
        for (program, name), n in sorted(counts.items())
    ]
    await send_long(update.message, '\n'.join(lines))

async def cancel(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_owner(update) or not update.message:
        return
    if context.user_data.pop('pending_pdf', None):
        await update.message.reply_text('Cancelled. Send another PDF whenever you are ready.')
    else:
        await update.message.reply_text('No PDF is waiting for a caption right now.')

async def handle_pdf(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_owner(update) or not update.message:
        return
    if context.user_data.get('processing'):
        await update.message.reply_text(
            'I am still finishing the previous lesson. Please wait a moment, then send this PDF again.'
        )
        return
    doc = update.message.document
    if not doc or not (doc.file_name or '').lower().endswith('.pdf'):
        await update.message.reply_text('Please send a PDF file.')
        return
    if doc.file_size and doc.file_size > 19 * 1024 * 1024:
        await update.message.reply_text(
            'That file is too large. Telegram bots can only download files up to 20 MB.'
        )
        return

    source_file = clean_text(doc.file_name or 'lesson.pdf')
    raw_caption = (update.message.caption or '').strip()

    if raw_caption:
        program, topic = parse_caption(raw_caption)
        if program:
            context.user_data.pop('pending_pdf', None)
            await process_pdf(update, context, doc.file_id, source_file, program, topic)
            return
        context.user_data['pending_pdf'] = {
            'file_id': doc.file_id,
            'source_file': source_file,
        }
        await update.message.reply_text(
            f'Got "{source_file}", but that caption format is not valid.\n'
            'No need to re-send the PDF.\n\n'
            f'{FORMAT_HELP}\n\n'
            'Or send /cancel to cancel.'
        )
        return

    context.user_data['pending_pdf'] = {
        'file_id': doc.file_id,
        'source_file': source_file,
    }
    await update.message.reply_text(
        f'Got "{source_file}".\n\n'
        f'{FORMAT_HELP}\n\n'
        'Or send /cancel to cancel.'
    )

async def handle_caption(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_owner(update) or not update.message:
        return
    pending = context.user_data.get('pending_pdf')
    if not pending:
        await update.message.reply_text(
            'Send me a PDF first, then I will ask you for the caption. '
            'Send /topics to see what is stored.'
        )
        return
    if context.user_data.get('processing'):
        await update.message.reply_text(
            'I am still finishing the previous lesson. Please wait a moment, then reply with the caption again.'
        )
        return

    program, topic = parse_caption(update.message.text or '')
    if not program:
        await update.message.reply_text(
            f'That caption format is not valid.\n'
            'No need to re-send the PDF.\n\n'
            f'{FORMAT_HELP}\n\n'
            'Or send /cancel to cancel.'
        )
        return

    context.user_data.pop('pending_pdf', None)
    await process_pdf(update, context, pending['file_id'], pending['source_file'], program, topic)

def main():
    threading.Thread(target=run_web, daemon=True).start()
    app = Application.builder().token(TOKEN).build()
    app.add_handler(CommandHandler('start', start))
    app.add_handler(CommandHandler('topics', topics))
    app.add_handler(CommandHandler('cancel', cancel))
    app.add_handler(MessageHandler(filters.Document.ALL, handle_pdf))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_caption))
    app.run_polling()

if __name__ == '__main__':
    main()
