import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent 

from langgraph.prebuilt import create_react_agent
from .tools import pdf_tool, sql_tools, llm  

load_dotenv()

print("جاري تهيئة العقل المدبر (LangGraph Agent)...")

# 1. دمج جميع الأدوات في قائمة واحدة للوكيل الذكي
tools = [pdf_tool] + sql_tools

# 2. بناء الوكيل الذكي (Agent) باستخدام LangGraph
agent_executor = create_react_agent(llm, tools)

print("✅ تم تجهيز الوكيل. النظام جاهز لاستقبال أسئلة الطبيب.\n")
print("=" * 60)

# 3. دالة المحادثة
def ask_hospital_agent(question: str):
    print(f"الطبيب يسأل: {question}")
    print("الوكيل يحلل ويقرر أي قاعدة بيانات سيستخدم...\n")
    
    # إرسال السؤال للوكيل
    response = agent_executor.invoke({"messages": [HumanMessage(content=question)]})
    
    # طباعة الإجابة النهائية
    final_answer = response["messages"][-1].content
    print(f" إجابة النظام (Hybrid RAG):\n{final_answer}\n")
    print("=" * 60)

# 4. الاختبار الفعلي
if __name__ == "__main__":
    # هذا السؤال مصمم لاختبار كفاءة الـ Router. 
    # سيجبره على الذهاب للـ SQL لحساب المرضى، ثم الذهاب لـ Pinecone للبحث عن خوارزميات EEG.
    test_question = """
    أريد منك إجابتي على نقطتين:
    1. كم عدد المرضى المسجلين لدينا في المستشفى (استخدم قاعدة البيانات)؟
    2. بناءً على الأبحاث المرفقة، ما هي أبرز التقنيات المستخدمة في استخراج الخصائص من إشارات EEG؟
    """
    
    ask_hospital_agent(test_question)