from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_core.messages import HumanMessage

# استيراد العقل المدبر الذي بنيناه
from agent_router import agent_executor

# تهيئة خادم FastAPI
app = FastAPI(
    title="Hospital Hybrid RAG API",
    description="واجهة برمجية احترافية للوكيل الذكي المدمج مع قواعد بيانات SQL و Pinecone.",
    version="1.0.0"
)

# تعريف هيكل البيانات المستقبلة (Data Validation)
class QueryRequest(BaseModel):
    question: str

# بناء الـ Endpoint (نقطة الاتصال)
@app.post("/ask")
async def ask_agent(request: QueryRequest):
    try:
        print(f"\n[API] استلام سؤال جديد: {request.question}")
        
        # تمرير السؤال إلى LangGraph
        response = agent_executor.invoke({"messages": [HumanMessage(content=request.question)]})
        
        # استخراج الإجابة النهائية
        final_answer = response["messages"][-1].content
        
        return {
            "status": "success",
            "agent_response": final_answer
        }
        
    except Exception as e:
        print(f"[API] حدث خطأ: {str(e)}")
        raise HTTPException(status_code=500, detail="حدث خطأ داخلي أثناء معالجة الطلب.")