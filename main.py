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

supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

# ---------- Tiny web server so UptimeRobot can keep Render awake ----------
web = Flask(__name__)

@web.route('/')
def home():
    return 'Library bot is awake'

def run_web():
    port = int(os.environ.get('PORT', '10000'))
    web.run(host='0.0.0.0', port=port)

# ---------- PDF reading and chunking ----------
def clean_text(text):
    text = text.encode('utf-8', 'ignore').decode('utf-8', 'ignore')
    return re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)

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
        for attempt in range(4):
            res = requests.post(
                EMBED_URL,
                params={'key': GOOGLE_API_KEY},
                json=body,
                timeout=60,
            )
            if res.status_code == 200:
                break
            if res.status_code == 429:
                time.sleep(20 * (attempt + 1))
                continue
            raise RuntimeError(f'Embedding failed: {res.status_code} {res.text[:200]}')
        else:
            raise RuntimeError('Embedding kept hitting the rate limit. Try again in a few minutes.')
        vectors.extend([e['values'] for e in res.json()['embeddings']])
    return vectors

# ---------- Saving to Supabase ----------
def save_chunks(topic, source_file, chunks, vectors):
    supabase.table('lesson_chunks').delete().eq('topic', topic).execute()
    rows = [
        {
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
    res = supabase.table('lesson_chunks').select('topic').execute()
    counts = {}
    for row in res.data:
        counts[row['topic']] = counts.get(row['topic'], 0) + 1
    return counts

# ---------- Telegram handlers ----------
def is_owner(update):
    return update.effective_user and update.effective_user.id == OWNER_ID

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_owner(update):
        return
    await update.message.reply_text(
        'Send me a lesson PDF. Put the topic name in the caption, for example: Risk Management. '
        'I will chunk it, embed it and save it. Send /topics to see what is stored.'
    )

async def topics(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_owner(update):
        return
    try:
        counts = await asyncio.to_thread(list_topics)
    except Exception as err:
        print('Topics error:', err)
        await update.message.reply_text('I could not read the database right now.')
        return
    if not counts:
        await update.message.reply_text('No lessons stored yet.')
        return
    lines = [f'{name}: {n} chunks' for name, n in sorted(counts.items())]
    await update.message.reply_text('\n'.join(lines))

async def handle_pdf(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_owner(update):
        return
    doc = update.message.document
    if not doc or not (doc.file_name or '').lower().endswith('.pdf'):
        await update.message.reply_text('Please send a PDF file.')
        return
    if doc.file_size and doc.file_size > 19 * 1024 * 1024:
        await update.message.reply_text('That file is too large. Telegram bots can only download files up to 20 MB.')
        return

    caption = (update.message.caption or '').strip()
    topic = caption if caption else re.sub(r'\.pdf$', '', doc.file_name, flags=re.I)
    topic = clean_text(topic)
    await update.message.reply_text(f'Got it. Working on "{topic}". This can take a minute.')

    try:
        tg_file = await context.bot.get_file(doc.file_id)
        data = bytes(await tg_file.download_as_bytearray())
        text = await asyncio.to_thread(read_pdf, data)
        if len(text.split()) < 50:
            await update.message.reply_text(
                'I could not read much text from that PDF. It may be scanned images. Please send a PDF with real text.'
            )
            return
        chunks = split_into_chunks(text)
        vectors = await asyncio.to_thread(embed_texts, chunks)
        await asyncio.to_thread(save_chunks, topic, doc.file_name, chunks, vectors)
        await update.message.reply_text(f'Saved {len(chunks)} chunks under "{topic}".')
    except Exception as err:
        print('Upload error:', err)
        await update.message.reply_text(f'Something went wrong: {str(err)[:200]}')

def main():
    threading.Thread(target=run_web, daemon=True).start()
    app = Application.builder().token(TOKEN).build()
    app.add_handler(CommandHandler('start', start))
    app.add_handler(CommandHandler('topics', topics))
    app.add_handler(MessageHandler(filters.Document.ALL, handle_pdf))
    app.run_polling()

if __name__ == '__main__':
    main()
