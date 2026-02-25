# 🏥 Med-Agentic RAG: Hybrid Intelligence for Epilepsy Care

![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-green.svg)
![LangChain](https://img.shields.io/badge/Orchestration-LangChain-orange.svg)
![MLOps](https://img.shields.io/badge/LLMOps-LangSmith-black.svg)

An enterprise-grade Hybrid RAG system designed to bridge the gap between **Structured Clinical Records** (PostgreSQL) and **Unstructured Neural Research** (Pinecone Vector DB). 

This project was developed as part of a graduation focus on **EEG Seizure Prediction** at Petra University.

## 🌟 Key Features (The Senior Approach)
- **Hybrid Retrieval**: Seamlessly switches between SQL querying and Semantic Vector Search using a ReAct Agentic workflow.
- **LLMOps Integration**: Full observability and tracing via **LangSmith** to monitor latency, token usage, and tool accuracy.
- **Asynchronous Architecture**: Scalable Backend powered by FastAPI, separated from the Streamlit Frontend for professional microservices decoupling.
- **EEG Domain Expertise**: Optimized for analyzing complex signal processing papers and patient seizure history.

## 🏗️ Technical Architecture


1. **The Brain**: A LangGraph-powered agent that maintains state and reasons through complex medical queries.
2. **The Tools**: 
   - **Custom SQL Toolkit**: For real-time patient data retrieval.
   - **Vector Retriever**: High-dimensional search on 157+ indexed chunks of EEG clinical research.
3. **The Guardrails**: Pre-execution SQL checking and LLM tracing for medical safety.

## 📸 System in Action
## 📸 System in Action

### 1. الاستعلام من خلال واجهة المستخدم (Streamlit UI)
توضح هذه الصورة كيفية معالجة اللغة العربية وتقديم التقرير الطبي بشكل منسق:
![واجهة المستخدم للمساعد الطبي](assets/forntend1.jpeg)
![الاجابة](assets/forntend2.jpeg)
### 2. تتبع العمليات (LangSmith Tracing)
هنا يظهر "العقل المدبر" وكيفية اتخاذ القرار بين البحث في قاعدة بيانات PostgreSQL والأبحاث الطبية في Pinecone:
![تتبع عمليات الوكيل الذكي](assets/langsmith.png)

## 🛠️ How to Run
1. Clone the repo: `git clone ...`
2. Spin up the environment: `docker-compose up -d`
3. Launch Backend: `python -m uvicorn src.main:app --reload`
4. Launch Frontend: `python -m streamlit run frontend/app.py`
