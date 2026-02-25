import pandas as pd
from sqlalchemy import create_engine
import os

# إعداد الاتصال بقاعدة البيانات في Docker
DB_URL = "postgresql://admin:strongpassword123@localhost:5432/hospital_db"
engine = create_engine(DB_URL)

# أسماء الملفات مع مسار المجلد الجديد (data/)
csv_files = {
    "patients": "data/patients.csv",
    "doctors": "data/doctors.csv",
    "appointments": "data/appointments.csv",
    "treatments": "data/treatments.csv",
    "billing": "data/billing.csv"
}

print("بدء رفع البيانات إلى خادم PostgreSQL...")

for table_name, file_path in csv_files.items():
    # نتحقق من وجود الملف في المسار الجديد
    if os.path.exists(file_path):
        print(f"جاري معالجة وهندسة جدول {table_name}...")
        
        # قراءة البيانات
        df = pd.read_csv(file_path)
        
        # رفع البيانات إلى قاعدة البيانات
        df.to_sql(table_name, engine, if_exists='replace', index=False)
        print(f"تم إنشاء جدول '{table_name}' بنجاح.")
    else:
        # رسالة خطأ واضحة في حال عدم وجود الملف
        print(f"تحذير: الملف '{file_path}' غير موجود! تأكد أنك وضعته داخل مجلد 'data'.")

print("تم الانتهاء من تجهيز قاعدة البيانات بالكامل. البنية التحتية جاهزة.")