import os
from dotenv import load_dotenv
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain_pinecone import PineconeVectorStore
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.tools import tool 

load_dotenv()

# 1. إعداد أداة البيانات غير المهيكلة (Pinecone - الأبحاث)

embeddings = OpenAIEmbeddings(
    openai_api_key=os.getenv("OPENAI_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
    model="openai/text-embedding-3-small"
)

vectorstore = PineconeVectorStore(index_name="eeg-clinical-index", embedding=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# هنا يكمن الذكاء الهندسي: صنعنا الأداة يدوياً بدلاً من الاعتماد على دوال جاهزة
@tool
def eeg_clinical_research_tool(query: str) -> str:
    """
    استخدم هذه الأداة حصرياً للبحث في الأبحاث الطبية المتعلقة بإشارات تخطيط الدماغ (EEG)، 
    نوبات الصرع، وطرق التنبؤ بها. قم بتمرير سؤال البحث كـ Text.
    """
    docs = retriever.invoke(query)
    # دمج النصوص المستخرجة وإعادتها للنموذج ليفهمها
    return "\n\n".join([doc.page_content for doc in docs])

# تعيين الأداة للمتغير الذي يتوقعه ملف Router
pdf_tool = eeg_clinical_research_tool

# ---------------------------------------------------------
# 2. إعداد أداة البيانات المهيكلة (PostgreSQL - جداول المستشفى)
# ---------------------------------------------------------
DB_URL = "postgresql://admin:strongpassword123@localhost:5432/hospital_db"
db = SQLDatabase.from_uri(DB_URL)

llm = ChatOpenAI(
    openai_api_key=os.getenv("OPENAI_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
    model_name="openai/gpt-4o-mini", 
    temperature=0 # صفر لضمان دقة الاستعلامات
)

sql_toolkit = SQLDatabaseToolkit(db=db, llm=llm)
sql_tools = sql_toolkit.get_tools()