import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

# 1. تحميل المفاتيح السرية من ملف .env
load_dotenv()

# التحقق من وجود المفاتيح
if not os.getenv("PINECONE_API_KEY") or not os.getenv("OPENAI_API_KEY"):
    raise ValueError("الرجاء التأكد من وضع مفاتيح Pinecone و OpenAI في ملف .env")

print("تم تحميل المفاتيح بنجاح. بدء مسار البيانات (Vector Pipeline)...")

# 2. تحديد مسار ملف الـ PDF (مشروع تخرجك)
pdf_path = "data/docs/AuraAlert-FinalDoc (1).pdf"

if not os.path.exists(pdf_path):
    raise FileNotFoundError(f"لم يتم العثور على الملف في المسار: {pdf_path}")

# 3. قراءة الملف باستخدام PyMuPDF (الأسرع والأدق للشركات)
print("جاري قراءة ملف الـ PDF...")
loader = PyMuPDFLoader(pdf_path)
documents = loader.load()
print(f"تمت قراءة {len(documents)} صفحة بنجاح.")

# 4. استراتيجية التقطيع (Chunking Strategy)
# لا يمكننا رمي 81 صفحة للنموذج دفعة واحدة. سنقطعها إلى أجزاء ذكية.
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, # كل قطعة تحتوي على حوالي 1000 حرف
    chunk_overlap=200, # تداخل بمقدار 200 حرف لضمان عدم ضياع السياق بين القطع
    length_function=len,
)

print("جاري تقطيع النصوص (Chunking)...")
chunks = text_splitter.split_documents(documents)
print(f"تم تقسيم الملف إلى {len(chunks)} قطعة نصية متداخلة.")

# 5. الاتصال بنموذج Embeddings عبر خوادم OpenRouter
embeddings = OpenAIEmbeddings(
    openai_api_key=os.getenv("OPENAI_API_KEY"), # تأكد أن هذا المتغير في ملف .env يحتوي على مفتاح OpenRouter
    openai_api_base="https://openrouter.ai/api/v1", # هذا السطر إلزامي لتوجيه الطلب لـ OpenRouter
    model="openai/text-embedding-3-small" # اسم النموذج بالصيغة المعتمدة لديهم
)
# 6. رفع البيانات إلى Pinecone
index_name = "eeg-clinical-index" # نفس الاسم الذي أنشأته في الموقع

print(f"جاري تحويل النصوص إلى متجهات ورفعها إلى Pinecone (الفهرس: {index_name})...")
print("قد تستغرق هذه العملية دقيقة أو دقيقتين حسب حجم الملف...")

# تقوم هذه الدالة بتوليد المتجهات ورفعها مباشرة إلى Pinecone
vectorstore = PineconeVectorStore.from_documents(
    documents=chunks,
    embedding=embeddings,
    index_name=index_name
)

print("تم الانتهاء بنجاح! قاعدة بيانات المتجهات (Vector Database) جاهزة الآن.")