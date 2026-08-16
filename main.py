import logging
import os
import numpy as np
import tensorflow as tf
from telegram import Update, ReplyKeyboardMarkup
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
from tensorflow.keras.applications.efficientnet import preprocess_input  # معالجة EfficientNet
from PIL import Image  # لفحص الألوان

# تفعيل نظام تسجيل الأخطاء
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)

# ---------- الإعدادات ----------
MODEL_PATH = "brain_tumor_model.keras"  # مسار النموذج
CONFIDENCE_THRESHOLD = 0.70  # عتبة الثقة (70%)
COLOR_THRESHOLD = 30.0       # عتبة فرق الألوان (للتحقق من أن الصورة رمادية)

# ─── كود تحميل الأوزان تلقائياً على السيرفر في حال عدم وجودها ───
if not os.path.exists(MODEL_PATH):
    print("📥 ملف النموذج غير موجود بالسيرفر، جاري تحميله الآن من غوغل درايف...")
    # ضع رابط غوغل درايف الخاص بملفك بين القوسين بالأسفل
    DRIVE_URL = "https://google.com"
    try:
        gdown.download(DRIVE_URL, MODEL_PATH, quiet=False)
        print("✅ اكتمل تحميل ملف الأوزان بنجاح على السيرفر!")
    except Exception as e:
        print(f"❌ فشل تحميل الملف من الدرايف: {str(e)}")

# ---------- تحميل النموذج ----------
if os.path.exists(MODEL_PATH):
    print("⏳ جاري تحميل النموذج...")
    model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ تم تحميل النموذج بنجاح!")
else:
    model = None
    print(f"⚠️ تحذير: لم يتم العثور على ملف النموذج '{MODEL_PATH}'")

# إنشاء مجلد مؤقت للصور
if not os.path.exists("temp_images"):
    os.makedirs("temp_images")

# قاموس الفئات (تأكد من الترتيب مطابق لترتيب مجلدات التدريب)
CLASS_NAMES = {
    0: "ورم دبقي (Glioma)",
    1: "ورم سحائي (Meningioma)",
    2: "سليم وخالي من الأورام (No Tumor) 🟢",
    3: "ورم نخامي (Pituitary)"
}

# ---------- دوال مساعدة ----------
def is_probably_brain_mri(file_path, color_threshold=COLOR_THRESHOLD):
    """
    فحص أولي: يتحقق مما إذا كانت الصورة رمادية (أي ليست ملونة بشكل كبير)
    العتبة color_threshold: متوسط الفرق بين القنوات، إذا تجاوزها نعتبرها ملونة وغير MRI
    """
    try:
        img = Image.open(file_path).convert('RGB')
        img_array = np.array(img)
        r, g, b = img_array[:,:,0], img_array[:,:,1], img_array[:,:,2]
        diff_rg = np.mean(np.abs(r.astype(float) - g.astype(float)))
        diff_gb = np.mean(np.abs(g.astype(float) - b.astype(float)))
        diff_rb = np.mean(np.abs(r.astype(float) - b.astype(float)))
        avg_diff = (diff_rg + diff_gb + diff_rb) / 3.0
        print(f"🔍 متوسط فرق الألوان: {avg_diff:.2f}")
        return avg_diff < color_threshold
    except Exception as e:
        print(f"خطأ في فحص الألوان: {e}")
        return False  # في حال الخطأ نرفض الصورة احتياطيًا

def preprocess_image(file_path, target_size=(300, 300)):
    """
    تقوم بقراءة الصورة وتجهيزها بنفس الطريقة التي استخدمتها في التدريب
    باستخدام EfficientNet B3
    """
    img = tf.io.read_file(file_path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, target_size)
    img_array = tf.cast(img, tf.float32)
    img_array = preprocess_input(img_array)  # تطبيع EfficientNet
    img_array = tf.expand_dims(img_array, axis=0)
    return img_array

# ---------- واجهة البوت ----------
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_name = update.effective_user.first_name
    keyboard = [
        ["🧠 ابدأ الفحص الفعلي"],
        ["ℹ️ حول المشروع الجامعي"]
    ]
    reply_markup = ReplyKeyboardMarkup(keyboard, resize_keyboard=True)
    await update.message.reply_text(
        f"أهلاً بك يا {user_name} في نظام تحليل صور الرنين المغناطيسي 🧠\n\n"
        "اضغط على الزر المطلوب لبدء الاستخدام.\n"
        "يمكنك إرسال صورة MRI كصورة عادية أو كملف (Document) للحصول على دقة أعلى.",
        reply_markup=reply_markup
    )

async def handle_text_buttons(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_text = update.message.text
    if user_text == "🧠 ابدأ الفحص الفعلي":
        await update.message.reply_text(
            "📥 النظام جاهز!\n\n"
            "أرسل صورة الـ MRI الآن.\n"
            "💡 نصيحة: للحصول على أفضل نتيجة، أرسل الصورة كملف (Document) وليس كصورة عادية، لأن تيليجرام يضغط الصور العادية."
        )
    elif user_text == "ℹ️ حول المشروع الجامعي":
        await update.message.reply_text(
            "🎓 مشروع تخرج جامعي لكشف أورام الدماغ\n\n"
            "يعتمد على شبكة EfficientNet B3 المدربة على تصنيف 4 حالات."
        )
        # ---------- معالجة الصور ----------
async def process_and_respond(update: Update, context: ContextTypes.DEFAULT_TYPE, file_name):
    """
    تستقبل اسم ملف الصورة المؤقت، تقوم بالفحص ثم المعالجة والتنبؤ
    """
    try:
        # الفحص الأولي: التأكد من أن الصورة رمادية (على الأغلب MRI)
        if not is_probably_brain_mri(file_name):
            await update.message.reply_text(
                "⚠️ هذه الصورة لا تبدو كصورة رنين مغناطيسي للدماغ (يبدو أنها ملونة أو غير طبية).\n"
                "يرجى إرسال صورة MRI دماغية صحيحة."
            )
            return  # إيقاف المعالجة

        # المعالجة المسبقة
        img_array = preprocess_image(file_name)
        print(f"🔍 Shape: {img_array.shape}")

        if model is None:
            await update.message.reply_text("⚠️ النموذج غير متصل بالبوت. تأكد من وجود ملف النموذج.")
            return

        # التنبؤ
        predictions = model.predict(img_array)
        flat_predictions = predictions[0]
        predicted_class_index = np.argmax(flat_predictions)
        max_prob = np.max(flat_predictions)

        print("📊 Predictions:", flat_predictions)

        # فحص عتبة الثقة: إذا كان النموذج غير واثق بدرجة كافية، نرفض الصورة
        if max_prob < CONFIDENCE_THRESHOLD:
            await update.message.reply_text(
                "⚠️ النموذج غير واثق من هذه الصورة، قد لا تكون صورة رنين مغناطيسي للدماغ أو أنها تختلف عن بيانات التدريب.\n"
                "يرجى التأكد من الصورة وإعادة المحاولة."
            )
            return

        result_label = CLASS_NAMES.get(predicted_class_index, "تشخيص غير معروف")

        # بناء سطور الاحتمالات
        probabilities_text = ""
        for i, prob in enumerate(flat_predictions):
            class_title = CLASS_NAMES.get(i, f"فئة {i}")
            bar_length = int(prob * 10)
            progress_bar = "▓" * bar_length + "░" * (10 - bar_length)
            probabilities_text += f"🔹 {class_title}: {prob*100:.2f}%\n   [{progress_bar}]\n"

        # تحديد حالة التقرير
        if "سليم" in result_label:
            report_status = f"🟢 التشخيص الأرجح: الحالة سليمة بنسبة ثقة {max_prob*100:.2f}%."
        else:
            report_status = f"🚨 التشخيص الأرجح: اشتباه بوجود {result_label} بنسبة ثقة {max_prob*100:.2f}%."

        final_output = (
            f"📊 نتائج التحليل:\n\n"
            f"{report_status}\n\n"
            f"📈 توزيع الاحتمالات:\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"{probabilities_text}"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"⚠️ إخلاء مسؤولية طبي: هذا المشروع تعليمي ولا يغني عن استشارة الطبيب."
        )
        await update.message.reply_text(final_output, parse_mode="Markdown")

    except Exception as e:
        await update.message.reply_text(f"حدث خطأ أثناء فحص الصورة: {str(e)}")
    finally:
        # حذف الصورة المؤقتة
        if os.path.exists(file_name):
            os.remove(file_name)

# ---------- استقبال الصور ----------
async def handle_mri_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("📥 جاري استقبال الصورة وفحصها... ⏳")
    photo_file = await update.message.photo[-1].get_file()
    file_name = f"temp_images/{update.message.chat_id}_{photo_file.file_id}.jpg"
    await photo_file.download_to_drive(file_name)
    await process_and_respond(update, context, file_name)

async def handle_mri_document(update: Update, context: ContextTypes.DEFAULT_TYPE):
    document = update.message.document
    if not document.mime_type.startswith('image/'):
        await update.message.reply_text("⚠️ يرجى إرسال ملف صورة صالح (JPEG/PNG).")
        return

    await update.message.reply_text("📥 جاري استقبال الملف الأصلي وفحصه... ⏳")
    doc_file = await document.get_file()
    file_name = f"temp_images/{update.message.chat_id}_{document.file_id}.jpg"
    await doc_file.download_to_drive(file_name)
    await process_and_respond(update, context, file_name)

# ---------- التشغيل ----------
def main():
    # ⚠️ ضع توكن البوت الخاص بك هنا
    TOKEN = "8815729665:AAEP8yf4Uk0ZGqcPutpY75ln9vU2cNflZK0"
    application = Application.builder().token(TOKEN).build()

    application.add_handler(CommandHandler("start", start))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text_buttons))
    application.add_handler(MessageHandler(filters.PHOTO, handle_mri_photo))
    application.add_handler(MessageHandler(filters.Document.IMAGE, handle_mri_document))

    print("🚀 البوت يعمل الآن...")
    application.run_polling()

if __name__ == '__main__':
    main()