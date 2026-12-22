import os
import io
import re
import time
import hashlib
import asyncio
import threading
import requests
from flask import Flask
from pypdf import PdfReader
from supabase import create_client
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.error import BadRequest
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

TOKEN = os.environ['TELEGRAM_TOKEN']
OWNER_ID = int(os.environ['OWNER_ID'])
SUPABASE_URL = os.environ['SUPABASE_URL']
SUPABASE_KEY = os.environ['SUPABASE_KEY']
GOOGLE_API_KEY = os.environ['GOOGLE_API_KEY']

EMBED_MODEL = 'gemini-embedding-001'
EMBED_URL = f'https://generativelanguage.googleapis.com/v1beta/models/{EMBED_MODEL}:batchEmbedContents'
CHUNK_WORDS = 350
OVERLAP_WORDS = 50
PAGE_SIZE = 10

VALID_PROGRAMS = ('FX', 'AU', 'PD', 'AC')
PROGRAM_NAMES = {
    'FX': 'Forex Trading',
    'AU': 'Automations',
    'PD': 'Personal Development',
    'AC': 'Academic Orientation',
}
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

def make_topic_id(program, topic):
    raw = f'{program}|{topic}'.encode('utf-8')
    return hashlib.sha1(raw).hexdigest()[:10]

def friendly_db_error(err):
    msg = str(err)
    if 'is_locked' in msg:
        return (
            'The is_locked column is missing in Supabase. '
            'Run the small SQL update in Supabase first, then try again.'
        )
    return msg[:200]

def looks_like_materials_request(text):
    lower = (text or '').lower()
    keywords = ('material', 'materials', 'topic', 'topics', 'lesson', 'lessons', 'library', 'pdf', 'pdfs')
    verbs = ('show', 'list', 'see', 'view', 'manage', 'all', 'check', 'open', 'lock', 'unlock', 'delete')
    return any(k in lower for k in keywords) and any(v in lower for v in verbs)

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

# ---------- Supabase operations ----------
def save_chunks(program, topic, source_file, chunks, vectors):
    existing = (
        supabase.table('lesson_chunks')
        .select('is_locked')
        .eq('program', program)
        .eq('topic', topic)
        .execute()
    )
    existing_rows = existing.data or []
    was_locked = bool(existing_rows) and all(bool(r.get('is_locked')) for r in existing_rows)

    supabase.table('lesson_chunks').delete().eq('program', program).eq('topic', topic).execute()
    rows = [
        {
            'program': program,
            'topic': topic,
            'source_file': source_file,
            'chunk_index': i,
            'content': chunks[i],
            'embedding': vectors[i],
            'is_locked': was_locked,
        }
        for i in range(len(chunks))
    ]
    for i in range(0, len(rows), 50):
        supabase.table('lesson_chunks').insert(rows[i:i + 50]).execute()
    return was_locked

def list_topics():
    info = {}
    start = 0
    page_size = 1000
    while True:
        res = (
            supabase.table('lesson_chunks')
            .select('program, topic, is_locked, source_file')
            .range(start, start + page_size - 1)
            .execute()
        )
        rows = res.data or []
        for row in rows:
            key = (row['program'], row['topic'])
            entry = info.get(key)
            if not entry:
                entry = {'count': 0, 'locked': 0, 'source_file': ''}
                info[key] = entry
            entry['count'] += 1
            if row.get('is_locked'):
                entry['locked'] += 1
            if not entry['source_file'] and row.get('source_file'):
                entry['source_file'] = row['source_file']
        if len(rows) < page_size:
            break
        start += page_size
    return info

def set_topic_locked(program, topic, locked):
    (
        supabase.table('lesson_chunks')
        .update({'is_locked': locked})
        .eq('program', program)
        .eq('topic', topic)
        .execute()
    )

def delete_topic(program, topic):
    (
        supabase.table('lesson_chunks')
        .delete()
        .eq('program', program)
        .eq('topic', topic)
        .execute()
    )

# ---------- Menu builders ----------
def rebuild_topic_map(context, counts):
    topic_map = context.bot_data.setdefault('topic_map', {})
    for program, topic in counts:
        topic_map[make_topic_id(program, topic)] = (program, topic)

def status_label(entry):
    if entry['locked'] == 0:
        return 'OPEN'
    if entry['locked'] == entry['count']:
        return 'LOCKED'
    return 'MIXED'

def build_programs_view(counts):
    totals = {p: 0 for p in VALID_PROGRAMS}
    locked_totals = {p: 0 for p in VALID_PROGRAMS}
    for (program, _topic), entry in counts.items():
        if program in totals:
            totals[program] += 1
            if status_label(entry) == 'LOCKED':
                locked_totals[program] += 1

    lines = ['Choose a program to view its lessons:']
    for p in VALID_PROGRAMS:
        lock_note = f', {locked_totals[p]} locked' if locked_totals[p] else ''
        lines.append(f'{p} - {PROGRAM_NAMES[p]} ({totals[p]} topics{lock_note})')

    keyboard = [
        [
            InlineKeyboardButton(f'FX ({totals["FX"]})', callback_data='prog:FX'),
            InlineKeyboardButton(f'AU ({totals["AU"]})', callback_data='prog:AU'),
        ],
        [
            InlineKeyboardButton(f'PD ({totals["PD"]})', callback_data='prog:PD'),
            InlineKeyboardButton(f'AC ({totals["AC"]})', callback_data='prog:AC'),
        ],
        [InlineKeyboardButton('Done', callback_data='done')],
    ]
    return '\n'.join(lines), InlineKeyboardMarkup(keyboard)

def build_topic_list_view(program, counts, page, notice=''):
    items = sorted(
        (topic, entry)
        for (prog, topic), entry in counts.items()
        if prog == program
    )
    header = f'{program} - {PROGRAM_NAMES[program]}'
    if notice:
        header = f'{notice}\n\n{header}'

    if not items:
        text = f'{header}\n\nNo lessons stored yet for {program}.'
        keyboard = [
            [
                InlineKeyboardButton('Back to programs', callback_data='progs'),
                InlineKeyboardButton('Done', callback_data='done'),
            ]
        ]
        return text, InlineKeyboardMarkup(keyboard)

    total_pages = max(1, (len(items) + PAGE_SIZE - 1) // PAGE_SIZE)
    page = max(0, min(page, total_pages - 1))
    page_items = items[page * PAGE_SIZE:(page + 1) * PAGE_SIZE]

    lines = [header, f'Tap a topic to Lock, Unlock, or Delete it (page {page + 1} of {total_pages}):']
    keyboard = []
    for topic, entry in page_items:
        st = status_label(entry)
        badge = 'LOCKED' if st == 'LOCKED' else ('MIXED' if st == 'MIXED' else 'OPEN')
        icon = '🔒' if st == 'LOCKED' else ('⚠️' if st == 'MIXED' else '🔓')
        short_topic = topic if len(topic) <= 30 else topic[:27] + '...'
        label = f'{icon} {short_topic} ({entry["count"]})'
        tid = make_topic_id(program, topic)
        keyboard.append([InlineKeyboardButton(label, callback_data=f'top:{tid}')])
        lines.append(f'- {topic}: {entry["count"]} chunks [{badge}]')

    if total_pages > 1:
        nav_row = []
        if page > 0:
            nav_row.append(InlineKeyboardButton('Prev', callback_data=f'pg:{program}:{page - 1}'))
        nav_row.append(InlineKeyboardButton(f'{page + 1}/{total_pages}', callback_data='noop'))
        if page < total_pages - 1:
            nav_row.append(InlineKeyboardButton('Next', callback_data=f'pg:{program}:{page + 1}'))
        keyboard.append(nav_row)

    keyboard.append([
        InlineKeyboardButton('Back to programs', callback_data='progs'),
        InlineKeyboardButton('Done', callback_data='done'),
    ])
    return '\n'.join(lines), InlineKeyboardMarkup(keyboard)

def build_topic_detail_view(program, topic, entry, notice=''):
    st = status_label(entry)
    if st == 'LOCKED':
        st_text = 'LOCKED (Ava tells students this topic is locked)'
    elif st == 'MIXED':
        st_text = f'MIXED ({entry["locked"]} of {entry["count"]} chunks locked)'
    else:
        st_text = 'OPEN (available for Ava to teach)'

    tid = make_topic_id(program, topic)
    file_name = entry.get('source_file') or 'Unknown'
    parts = []
    if notice:
        parts.append(notice)
        parts.append('')
    parts.extend([
        f'Program: {program} ({PROGRAM_NAMES[program]})',
        f'Topic: {topic}',
        f'File: {file_name}',
        f'Chunks: {entry["count"]}',
        f'Status: {st_text}',
    ])

    keyboard = []
    if st == 'OPEN':
        keyboard.append([InlineKeyboardButton('Lock topic', callback_data=f'lock:{tid}')])
    elif st == 'LOCKED':
        keyboard.append([InlineKeyboardButton('Unlock topic', callback_data=f'unlk:{tid}')])
    else:
        keyboard.append([
            InlineKeyboardButton('Lock all', callback_data=f'lock:{tid}'),
            InlineKeyboardButton('Unlock all', callback_data=f'unlk:{tid}'),
        ])
    keyboard.append([InlineKeyboardButton('Delete topic', callback_data=f'delc:{tid}')])
    keyboard.append([
        InlineKeyboardButton(f'Back to {program}', callback_data=f'prog:{program}'),
        InlineKeyboardButton('Done', callback_data='done'),
    ])
    return '\n'.join(parts), InlineKeyboardMarkup(keyboard)

def build_delete_confirm_view(program, topic, entry):
    tid = make_topic_id(program, topic)
    file_name = entry.get('source_file') or 'Unknown'
    text = (
        'Delete this lesson permanently?\n\n'
        f'Program: {program} ({PROGRAM_NAMES[program]})\n'
        f'Topic: {topic}\n'
        f'File: {file_name}\n'
        f'Chunks: {entry["count"]}\n\n'
        'If you only want to hide it from students for now, tap Cancel and use Lock instead. '
        'Deleting removes it from the database until you re-upload the PDF.'
    )
    keyboard = [
        [
            InlineKeyboardButton('Yes, delete forever', callback_data=f'dely:{tid}'),
            InlineKeyboardButton('Cancel', callback_data=f'top:{tid}'),
        ]
    ]
    return text, InlineKeyboardMarkup(keyboard)

def back_only_markup():
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton('Back to programs', callback_data='progs'),
            InlineKeyboardButton('Done', callback_data='done'),
        ]
    ])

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

async def safe_edit(query, text, reply_markup=None):
    try:
        await query.edit_message_text(text=text, reply_markup=reply_markup)
    except BadRequest as err:
        if 'message is not modified' not in str(err).lower():
            raise

async def open_materials_menu(update, context):
    try:
        counts = await asyncio.to_thread(list_topics)
        rebuild_topic_map(context, counts)
    except Exception as err:
        print('Materials error:', err, flush=True)
        await update.message.reply_text(
            f'I could not read the database right now: {friendly_db_error(err)}'
        )
        return
    text, markup = build_programs_view(counts)
    await update.message.reply_text(text, reply_markup=markup)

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
        was_locked = await asyncio.to_thread(
            save_chunks, program, topic, source_file, chunks, vectors
        )
        lock_note = ' (kept LOCKED as before)' if was_locked else ' (OPEN)'
        await update.message.reply_text(
            f'Saved {len(chunks)} chunks under "{program} | {topic}"{lock_note}.'
        )
    except Exception as err:
        print('Upload error:', err, flush=True)
        context.user_data['pending_pdf'] = {
            'file_id': file_id,
            'source_file': source_file,
        }
        await update.message.reply_text(
            f'Something went wrong: {friendly_db_error(err)}\n\n'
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
        '/materials - browse, Lock, Unlock, or Delete lessons with buttons\n'
        '/topics - quick list of everything stored\n'
        '/cancel - cancel a waiting PDF'
    )

async def materials(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_owner(update) or not update.message:
        return
    await open_materials_menu(update, context)

async def topics(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_owner(update) or not update.message:
        return
    try:
        counts = await asyncio.to_thread(list_topics)
        rebuild_topic_map(context, counts)
    except Exception as err:
        print('Topics error:', err, flush=True)
        await update.message.reply_text(
            f'I could not read the database right now: {friendly_db_error(err)}'
        )
        return
    if not counts:
        await update.message.reply_text('No lessons stored yet.')
        return
    lines = [
        f'{program} | {name}: {entry["count"]} chunks [{status_label(entry)}]'
        for (program, name), entry in sorted(counts.items())
    ]
    await send_long(update.message, '\n'.join(lines))

async def cancel(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_owner(update) or not update.message:
        return
    if context.user_data.pop('pending_pdf', None):
        await update.message.reply_text('Cancelled. Send another PDF whenever you are ready.')
    else:
        await update.message.reply_text('No PDF is waiting for a caption right now.')

async def handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    if not query:
        return
    if not is_owner(update):
        await query.answer()
        return
    await query.answer()

    data = query.data or ''
    if data == 'noop':
        return
    if data == 'done':
        await safe_edit(query, 'Done. Send /materials anytime you want to manage lessons.')
        return

    try:
        if data == 'progs':
            counts = await asyncio.to_thread(list_topics)
            rebuild_topic_map(context, counts)
            text, markup = build_programs_view(counts)
            await safe_edit(query, text, markup)
            return

        if data.startswith('prog:'):
            program = data.split(':', 1)[1]
            if program not in VALID_PROGRAMS:
                await safe_edit(query, 'Unknown program.', back_only_markup())
                return
            counts = await asyncio.to_thread(list_topics)
            rebuild_topic_map(context, counts)
            text, markup = build_topic_list_view(program, counts, 0)
            await safe_edit(query, text, markup)
            return

        if data.startswith('pg:'):
            parts = data.split(':', 2)
            if len(parts) != 3 or parts[1] not in VALID_PROGRAMS:
                await safe_edit(query, 'Invalid page button.', back_only_markup())
                return
            program = parts[1]
            try:
                page = int(parts[2])
            except ValueError:
                page = 0
            counts = await asyncio.to_thread(list_topics)
            rebuild_topic_map(context, counts)
            text, markup = build_topic_list_view(program, counts, page)
            await safe_edit(query, text, markup)
            return

        if ':' not in data:
            return
        action, tid = data.split(':', 1)
        if action not in ('top', 'lock', 'unlk', 'delc', 'dely'):
            return

        counts = await asyncio.to_thread(list_topics)
        rebuild_topic_map(context, counts)
        key = context.bot_data.get('topic_map', {}).get(tid)
        if not key or key not in counts:
            await safe_edit(
                query,
                'That topic was not found in the database. It may have been deleted already.',
                back_only_markup(),
            )
            return

        program, topic = key
        if action == 'top':
            text, markup = build_topic_detail_view(program, topic, counts[key])
            await safe_edit(query, text, markup)
            return

        if action == 'lock':
            await asyncio.to_thread(set_topic_locked, program, topic, True)
            counts = await asyncio.to_thread(list_topics)
            rebuild_topic_map(context, counts)
            if key not in counts:
                await safe_edit(query, 'That topic was removed while updating.', back_only_markup())
                return
            text, markup = build_topic_detail_view(
                program,
                topic,
                counts[key],
                notice='Locked. Students will not get this lesson until you unlock it.',
            )
            await safe_edit(query, text, markup)
            return

        if action == 'unlk':
            await asyncio.to_thread(set_topic_locked, program, topic, False)
            counts = await asyncio.to_thread(list_topics)
            rebuild_topic_map(context, counts)
            if key not in counts:
                await safe_edit(query, 'That topic was removed while updating.', back_only_markup())
                return
            text, markup = build_topic_detail_view(
                program,
                topic,
                counts[key],
                notice='Unlocked. This lesson is open again for Ava to teach.',
            )
            await safe_edit(query, text, markup)
            return

        if action == 'delc':
            text, markup = build_delete_confirm_view(program, topic, counts[key])
            await safe_edit(query, text, markup)
            return

        if action == 'dely':
            await asyncio.to_thread(delete_topic, program, topic)
            counts = await asyncio.to_thread(list_topics)
            rebuild_topic_map(context, counts)
            text, markup = build_topic_list_view(
                program,
                counts,
                0,
                notice=f'Deleted "{program} | {topic}".',
            )
            await safe_edit(query, text, markup)
            return

    except Exception as err:
        print('Callback error:', err, flush=True)
        await safe_edit(
            query,
            f'Could not complete that action: {friendly_db_error(err)}',
            back_only_markup(),
        )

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

async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_owner(update) or not update.message:
        return
    text = update.message.text or ''
    pending = context.user_data.get('pending_pdf')
    if not pending:
        if looks_like_materials_request(text):
            await open_materials_menu(update, context)
            return
        await update.message.reply_text(
            'Send me a PDF first, then I will ask you for the caption. '
            'Send /materials to manage lessons (Lock, Unlock, Delete), or /topics for a quick list.'
        )
        return
    if context.user_data.get('processing'):
        await update.message.reply_text(
            'I am still finishing the previous lesson. Please wait a moment, then reply with the caption again.'
        )
        return

    program, topic = parse_caption(text)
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
    app.add_handler(CommandHandler('materials', materials))
    app.add_handler(CommandHandler('topics', topics))
    app.add_handler(CommandHandler('cancel', cancel))
    app.add_handler(CallbackQueryHandler(handle_callback))
    app.add_handler(MessageHandler(filters.Document.ALL, handle_pdf))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.run_polling()

if __name__ == '__main__':
    main()
