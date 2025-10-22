import os, tempfile, subprocess
import numpy as np
import librosa, soundfile as sf
from telegram import Update
from telegram.ext import Application, MessageHandler, CommandHandler, ContextTypes, filters

TOKEN = os.getenv("TOKEN")
ALLOWED_CHAT_ID = int(os.getenv("ALLOWED_CHAT_ID", "0"))
ALLOWED_THREAD_ID = int(os.getenv("ALLOWED_THREAD_ID", "0"))

HELP = ("Activ doar în topicul permis.\n"
        "Comenzi:\n"
        "• /id – afișează chat_id + message_thread_id\n"
        "• /rate – analizează un voice (reply la voice sau ultimul voice trimis)")

LAST_VOICE_FILE_ID = None

def in_allowed_scope(update: Update) -> bool:
    chat = update.effective_chat
    msg = update.effective_message
    return chat and msg and chat.id == ALLOWED_CHAT_ID and getattr(msg, "message_thread_id", None) == ALLOWED_THREAD_ID

def ffmpeg_to_wav(in_path, out_path):
    subprocess.run(["ffmpeg", "-y", "-i", in_path, "-ac", "1", "-ar", "16000", out_path],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

def extract_features(x, sr):
    def simple_trim(x, sr, thr=0.005):
        nz = np.where(np.abs(x) > thr)[0]
        if nz.size == 0: return x
        i0 = max(0, nz[0]-sr//10); i1 = min(len(x), nz[-1]+sr//10)
        return x[i0:i1]
    x = simple_trim(x, sr)
    dur = len(x)/sr if len(x) else 0.0
    rms = float(np.sqrt((x**2).mean() + 1e-12))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(x)).astype(np.float32)))) if len(x) else 0.0
    S = np.abs(librosa.stft(x, n_fft=1024, hop_length=256)) + 1e-12
    freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
    low_mask = (freqs >= 20) & (freqs < 250)
    low_energy = float(S[low_mask, :].mean())
    all_energy = float(S.mean())
    low_ratio = low_energy / all_energy
    return {"dur": dur, "rms": rms, "zcr": zcr, "low_ratio": low_ratio}

def fart_score(fe):
    dur_term    = np.clip(fe["dur"]/4.0, 0, 1)
    loud_term   = np.clip((20*np.log10(fe["rms"]+1e-9)+30)/25, 0, 1)
    wet_term    = np.clip((fe["low_ratio"]-0.2)/0.5, 0, 1)
    stable_term = 1 - np.clip(fe["zcr"]/0.3, 0, 1)
    like = 0.35*loud_term + 0.30*wet_term + 0.20*dur_term + 0.15*stable_term
    return float(np.clip(like, 0, 1)), float(np.clip(like*10, 0, 10))

def label(score):
    return ("Soft Breeze 🍃" if score < 2 else
            "Warm Puff 💨" if score < 4 else
            "Classic Fart 🔊" if score < 6 else
            "Power Blast ⚡" if score < 8 else
            "Nuclear Detonation 🚨💩")

async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(HELP)

async def cmd_id(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        f"chat_id: {update.effective_chat.id}\n"
        f"message_thread_id: {getattr(update.effective_message, 'message_thread_id', None)}"
    )

async def on_voice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    global LAST_VOICE_FILE_ID
    msg = update.effective_message
    if msg and msg.voice and in_allowed_scope(update):
        LAST_VOICE_FILE_ID = msg.voice.file_id

async def cmd_rate(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not TOKEN:
        await update.message.reply_text("Lipsește TOKEN.")
        return
    if not in_allowed_scope(update):
        await update.message.reply_text("Nu sunt activ aici.")
        return

    msg = update.effective_message
    voice_obj = msg.reply_to_message.voice if (msg.reply_to_message and msg.reply_to_message.voice) else None
    if not voice_obj and not LAST_VOICE_FILE_ID:
        await msg.reply_text("Fă reply la un voice sau trimite un voice, apoi /rate.")
        return

    with tempfile.TemporaryDirectory() as td:
        in_oga, out_wav = os.path.join(td, "in.oga"), os.path.join(td, "out.wav")
        f = await context.bot.get_file(voice_obj.file_id if voice_obj else LAST_VOICE_FILE_ID)
        await f.download_to_drive(in_oga)
        ffmpeg_to_wav(in_oga, out_wav)
        x, sr = sf.read(out_wav, dtype="float32", always_2d=False)
        if getattr(x, "ndim", 1) == 2: x = x[:,0]
        fe = extract_features(x, sr)
        like, rating = fart_score(fe)
        await msg.reply_text(
            f"💨 Fart-O-Meter: {rating:.1f}/10 — {label(rating)}\n"
            f"Loudness: {20*np.log10(fe['rms']+1e-9):.1f} dB | Durata: {fe['dur']:.2f}s | Low-end: {fe['low_ratio']*100:.0f}%"
        )

def main():
    app = Application.builder().token(TOKEN).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("id", cmd_id))
    app.add_handler(CommandHandler("rate", cmd_rate))
    app.add_handler(MessageHandler(filters.VOICE, on_voice))
    print(f"Bot ON (chat_id={ALLOWED_CHAT_ID}, topic_id={ALLOWED_THREAD_ID})")
    app.run_polling(allowed_updates=Update.ALL_TYPES)

if __name__ == "__main__":
    main()
