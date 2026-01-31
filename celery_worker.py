from celery import Celery
import os

# آدرس Redis (در صورت نیاز قابل تغییر است)
REDIS_URL = os.getenv('REDIS_URL', 'redis://localhost:6379/0')

celery_app = Celery('ht_rag_chatbot', broker=REDIS_URL, backend=REDIS_URL)

celery_app.conf.update(
    task_serializer='json',
    result_serializer='json',
    accept_content=['json'],
    timezone='Asia/Tehran',
    enable_utc=True,
)

# برای تست اولیه
@celery_app.task(bind=True)
def debug_task(self):
    print(f'Request: {self.request!r}') 