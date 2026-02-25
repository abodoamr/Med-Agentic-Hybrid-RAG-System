import streamlit as st
import requests

# 1. إعدادات الصفحة (يجب أن تكون أول سطر)
st.set_page_config(
    page_title="نظام الاستعلام الطبي | Hybrid RAG",
    page_icon="🧠",
    layout="centered"
)

# 2. تصميم الواجهة (RTL للغة العربية)
st.markdown("""
    <style>
    body { direction: RTL; text-align: right; }
    .stTextInput > div > div > input { direction: RTL; text-align: right; }
    .stMarkdown p { direction: RTL; text-align: right; font-size: 18px; line-height: 1.6;}
    </style>
""", unsafe_allow_html=True)

st.title("🏥 المساعد الطبي الذكي (Hybrid RAG)")
st.caption("نظام متكامل يدمج بيانات المستشفى (SQL) مع أبحاث تخطيط الدماغ (Pinecone)")
st.divider()

# 3. إعداد الاتصال بالخادم (Backend URL)
API_URL = "http://127.0.0.1:8000/ask"

# 4. بناء نموذج الإدخال
question = st.text_area("✍️ تفضل بطرح سؤالك الطبي أو الاستعلام عن بيانات المرضى:", height=100)

if st.button("🔍 تحليل واستخراج الإجابة", type="primary"):
    if not question.strip():
        st.warning("الرجاء إدخال سؤال أولاً.")
    else:
        # 5. الاتصال بالـ API مع تأثير التحميل (UX)
        with st.spinner("الوكيل الذكي يقوم بالبحث في قواعد البيانات وتحليل الأبحاث..."):
            try:
                # إرسال الطلب بصيغة JSON
                payload = {"question": question}
                response = requests.post(API_URL, json=payload, timeout=60)
                
                # التحقق من نجاح الطلب (Status Code 200)
                if response.status_code == 200:
                    data = response.json()
                    st.success("✅ اكتمل التحليل!")
                    
                    # عرض الإجابة في صندوق أنيق
                    st.markdown("### 📄 التقرير الطبي:")
                    st.info(data.get("agent_response", "لم يتم العثور على إجابة."))
                else:
                    st.error(f"❌ خطأ من الخادم: {response.status_code} - {response.text}")
                    
            except requests.exceptions.ConnectionError:
                st.error("❌ فشل الاتصال بالخادم. تأكد أن خادم FastAPI يعمل (uvicorn main:app).")
            except Exception as e:
                st.error(f"❌ حدث خطأ غير متوقع: {str(e)}")