import os
from flask import Flask, render_template, request, redirect, url_for, session, jsonify, send_file
# from langchain.vectorstores import Chroma # No longer needed for direct querying
from langchain.embeddings import SentenceTransformerEmbeddings
# Removed RetrievalQA
from dotenv import load_dotenv
import pandas as pd # Import pandas
import markdown # Import the markdown library
from werkzeug.utils import secure_filename
import tempfile
import PyPDF2
import docx
import fitz  # PyMuPDF
import io
import base64
import time

# Import the specific LLM class and prompt template
from langchain_openai import OpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document # Import Document class

# Import chromadb for direct client interaction
import chromadb

# Import celery_app from celery_worker.py
from celery_worker import celery_app
import redis
import json
import numpy as np

# --- Configuration ---
# Load environment variables from .env file
load_dotenv()

# Get API key and base URL from environment variables/config
AVALAI_API_KEY = os.getenv("AVALAI_API_KEY")
# Assuming the base_url for avalai.ir - please verify this if you have a specific one
AVALAI_BASE_URL = os.getenv("AVALAI_BASE_URL", "https://api.avalai.ir/v1") # Allow override from .env

# Get the base directory of the Flask app
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MED_DOC_DIR = os.path.join(BASE_DIR, "Med_doc") # Directory containing doctor folders
CHROMA_DB_DIR = os.path.join(BASE_DIR, "chroma_db") # Directory where ChromaDB is persisted

# List of doctors (dynamically get from subdirectories)
# This is kept for potential future use but is not directly used in the current filtering flow
doctor_folders = [d for d in os.listdir(MED_DOC_DIR) if os.path.isdir(os.path.join(MED_DOC_DIR, d))]
DOCTORS = [(d, d.replace('_', ' ').title()) for d in doctor_folders] # (value, display_name)

# Lists for filter options (English key, Persian display)
CITIES = [('all', 'همه'), ('tehran', 'تهران'), ('shiraz', 'شیراز'), ('hamedan', 'همدان'), ('mashhad', 'مشهد'), ('isfahan', 'اصفهان'), ('tabriz', 'تبریز'), ('kermanshah', 'کرمانشاه')]
SPECIALTIES = [('all', 'همه'), ('general', 'پزشک عمومی'), ('cardiologist', 'قلب و عروق'), ('neurologist', 'مغز و اعصاب'), ('pediatrician', 'اطفال'), ('oncologist', 'آنکولوژی')]
EXPERIENCE_RANGES = [('all', 'همه'), ('1-5', '1 تا 5 سال'), ('5-10', '5 تا 10 سال'), ('10+', 'بیشتر از 10 سال')]


# Define doctor information (using English keys matching form values and including image)
doctors_info = {
    "doctor_abbasi": {
        "name": "دکتر فاطمه السادات عباسی",
        "city": "همدان", # Use English key
        "specialty": "آنکولوژی", # Use English key
        "experience": "10+", # Use English key
        "image": "doctor_abbasi.jpg" # Added image field
    },
    "doctor_mohammadi": {
        "name": "دکتر پژمان محمدی",
        "city": "همدان", # Use English key
        "specialty": "اطفال", # Use English key
        "experience": "10+", # Use English key
        "image": "doctor_mohammadi.jpg" # Added image field
    },
    "doctor_sharifi": {
        "name": "دکتر محسن شریفی", # Corrected name based on user's last manual edit
        "city": "شیراز", # Use English key
        "specialty": "اطفال", # Use English key
        "experience": "10+", # Use English key
        "image": "doctor_sharifi.jpg" # Added image field
    }
}


# --- Flask App Setup ---
app = Flask(__name__)
app.secret_key = 'your_secret_key_here' # Replace with a strong secret key

# --- RAG Setup ---
# Initialize embedding model (must match the one used in process_docs.py)
# Note: This is primarily used for creating embeddings if needed elsewhere,
#       Chroma client uses its own embedding function configured during persistence.
embedding_model = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

# Initialize the LLM with avalai.ir settings
llm = None # Initialize LLM as None by default
if not AVALAI_API_KEY:
    print("Error: AVALAI_API_KEY not found in environment variables. Please add it to your .env file.")
elif not AVALAI_BASE_URL:
     print("Error: AVALAI_BASE_URL not found. Please check your .env file or use default.")
else:
    try:
        # Use OpenAI class with api_key and base_url for compatibility
        llm = OpenAI(
            api_key=AVALAI_API_KEY, # Use api_key parameter for newer Langchain versions
            base_url=AVALAI_BASE_URL,
            model_name="gpt-4.1-mini", # Specify the model name
            temperature=0.7 # Example temperature
        )
        print("LLM initialized successfully with avalai.ir settings.")
    except Exception as e:
        print(f"Error initializing LLM: {e}")
        llm = None

# Initialize ChromaDB Client (persistent)
# The collection will be retrieved within the chat route
chroma_client = None
try:
    chroma_client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    print("ChromaDB client initialized successfully.")
except Exception as e:
    print(f"Error initializing ChromaDB client: {e}")

# Define a simple prompt template for the LLM
# This template includes context from retrieved documents
prompt_template = PromptTemplate(
    input_variables=["context", "question"],
    template=(
        "You are a helpful medical assistant. Use the following pieces of context to answer the question.\\n\\n"
        "If you don\'t know the answer, just say that you don\'t know, don\'t try to make up an answer.\\n\\n"
        "Context: {context}\\n\\n"
        "Question: {question}\\n\\n"
        "Answer:"
    )
)

# Initialize redis client
REDIS_URL = os.getenv('REDIS_URL', 'redis://localhost:6379/0')
redis_client = redis.Redis.from_url(REDIS_URL)

@celery_app.task(bind=True)
def translate_pdf_task(self, pdf_bytes, src_lang, tgt_lang, output_format, options):
    """
    تسک Celery برای ترجمه PDF با بروزرسانی وضعیت پیشرفت در Redis.
    """
    task_id = self.request.id
    status_key = f"pdf_translate_status:{task_id}"
    try:
        # مرحله 1: استخراج صفحات
        redis_client.set(status_key, json.dumps({'progress': 10, 'status': 'در حال استخراج صفحات...'}))
        import fitz
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        extracted_texts = [page.get_text() for page in doc]
        # مرحله 2: ترجمه صفحات
        redis_client.set(status_key, json.dumps({'progress': 40, 'status': 'در حال ترجمه صفحات...'}))
        from app import llm
        translated_texts = []
        for i, text in enumerate(extracted_texts):
            if llm:
                prompt = f"ترجمه کن از {src_lang} به {tgt_lang}:\n{text}"
                translated = llm.invoke(prompt)
            else:
                translated = text
            translated_texts.append(translated)
            redis_client.set(status_key, json.dumps({'progress': 40 + int(50 * (i+1)/len(extracted_texts)), 'status': f'در حال ترجمه صفحه {i+1} از {len(extracted_texts)}...'}))
        # مرحله 3: بازسازی فایل خروجی
        redis_client.set(status_key, json.dumps({'progress': 95, 'status': 'در حال تولید فایل خروجی...'}))
        import io
        output_bytes = io.BytesIO()
        if output_format == 'pdf':
            from reportlab.pdfgen import canvas
            from reportlab.lib.pagesizes import A4
            can = canvas.Canvas(output_bytes, pagesize=A4)
            for i, translated in enumerate(translated_texts):
                can.setFont("Helvetica", 12)
                can.drawString(50, 800, f"صفحه {i+1}")
                textobject = can.beginText(50, 780)
                for line in translated.split('\n'):
                    textobject.textLine(line)
                can.drawText(textobject)
                can.showPage()
            can.save()
        else:  # docx
            from docx import Document
            docx_doc = Document()
            for i, translated in enumerate(translated_texts):
                docx_doc.add_heading(f"صفحه {i+1}", level=2)
                for line in translated.split('\n'):
                    docx_doc.add_paragraph(line)
            docx_doc.save(output_bytes)
        output_bytes.seek(0)
        redis_client.set(status_key, json.dumps({'progress': 100, 'status': 'اتمام', 'ready': True}))
        # فایل را در Redis ذخیره نمی‌کنیم، فقط وضعیت را بروزرسانی می‌کنیم
        return {'result': output_bytes.getvalue().hex()}
    except Exception as e:
        redis_client.set(status_key, json.dumps({'progress': 100, 'status': f'خطا: {e}', 'error': True}))
        raise

@app.route('/')
def index():
    """Render the landing page with two main options."""
    return render_template(
        'index.html',
        cities=CITIES,
        specialties=SPECIALTIES,
        experience_ranges=EXPERIENCE_RANGES
    )

@app.route('/chat_interface')
def chat_interface():
    """Render the main chat interface page."""
    return render_template('index.html',
                         cities=CITIES,
                         specialties=SPECIALTIES,
                         experience_ranges=EXPERIENCE_RANGES)

@app.route('/find_doctors', methods=['POST'])
def find_doctors():
    """Handle filtering doctors based on criteria and display results."""
    city = request.form.get('city')
    specialty = request.form.get('specialty')
    experience = request.form.get('experience')

    # Store filtering criteria in session
    session['filter_criteria'] = {
        'city': city,
        'specialty': specialty,
        'experience': experience
    }

    # Filter doctors based on criteria
    matching_doctors = {}
    for folder_name, info in doctors_info.items():
        # Check if the doctor matches the criteria, considering 'all' as no filter
        # Compare using the English keys received from the form directly with doctors_info keys
        city_match = (city == 'all' or info['city'] == city)
        specialty_match = (specialty == 'all' or info['specialty'] == specialty)
        experience_match = (experience == 'all' or info['experience'] == experience)

        if city_match and specialty_match and experience_match:
            matching_doctors[folder_name] = info

    # Render template to display matching doctors
    return render_template('select_doctor.html', matching_doctors=matching_doctors, criteria=session['filter_criteria'])


@app.route('/select_doctor', methods=['POST'])
def select_doctor():
    """Handle selected doctor and redirect to chat page."""
    selected_doctor_folder = request.form.get('selected_doctor')

    # Check if a doctor was selected and if it's a valid key in doctors_info
    if not selected_doctor_folder or selected_doctor_folder not in doctors_info:
        # Handle error if doctor is not selected or invalid
        # TODO: Add a proper error message to the user on the select doctor page
        print(f"Invalid doctor selected: {selected_doctor_folder}")
        return redirect(url_for('index')) # Redirect to index for now

    # Store selected doctor in session
    session['selected_doctor'] = selected_doctor_folder
    # Re-initialize chat history for a new chat session with this doctor
    session['chat_history'] = []

    # Redirect to the chat page
    return redirect(url_for('chat'))


@app.route('/chat', methods=['GET', 'POST'])
def chat():
    """Render the chat page and handle chat messages."""
    # Ensure selected_doctor is in session to proceed to chat
    if 'selected_doctor' not in session:
        # Redirect to index if selected_doctor is missing
        print("Redirecting from /chat to index because selected_doctor is not in session.") # Debug print (keep for now)
        return redirect(url_for('index'))

    # Get necessary information from session
    selected_doctor = session['selected_doctor']
    # Retrieve filter criteria from session for display on the chat page if needed
    criteria = session.get('filter_criteria', {})
    # You might want to add language selection back in the chat if needed
    # selected_language = session.get('selected_language', 'fa') # Assuming a default language

    chat_history = session.get('chat_history', [])

    user_input = None
    bot_response = ""

    # Check if LLM and chroma client were initialized successfully
    global llm, chroma_client
    if llm is None or chroma_client is None:
        bot_response = "Error: Application not configured properly. Language Model or Document Database client is not available."
        if request.method == 'POST' and request.form.get('user_input'):
             chat_history.append({'speaker': 'user', 'text': request.form.get('user_input')})
             chat_history.append({'speaker': 'bot', 'text': bot_response})
             session['chat_history'] = chat_history
        return render_template('chat.html',
                               doctor_name=doctors_info.get(selected_doctor, {}).get('name', selected_doctor), # Get display name
                               # language=next((item[1] for item in LANGUAGES if item[0] == selected_language), selected_language), # Get display name if language added back
                               chat_history=chat_history,
                               criteria=criteria # Pass criteria to chat template for display
                               )

    if request.method == 'POST':
        user_input = request.form.get('user_input')
        if user_input:
            # Add user message to history immediately
            chat_history.append({'speaker': 'user', 'text': user_input})

            # --- RAG Query Logic (Direct Chroma Client) ---
            try:
                # Get the collection (assuming default name "langchain")
                collection = chroma_client.get_collection(name="langchain")

                # Define the base where filter (always filter by doctor)
                where_filter = {'doctor': selected_doctor}

                # Although criteria are stored, we currently only filter by doctor metadata in ChromaDB.
                # If city, specialty, experience were added as metadata during processing,
                # you could add them to the where_filter here:
                # if 'city' in criteria and criteria['city'] != 'all':
                #     where_filter['city'] = criteria['city']
                # etc.

                # Manually perform query with doctor-specific filtering using Chroma client's query method
                # Added timeout for query
                results = collection.query(
                    query_texts=[user_input],
                    n_results=3, # Number of results to retrieve
                    where=where_filter, # Apply metadata filter
                    # include=['documents', 'metadatas', 'distances'] # Specify what to include
                )

                # Process results and format retrieved documents for the LLM context
                retrieved_docs = []
                if results and results.get('documents') and results['documents'][0]:
                    for i in range(len(results['documents'][0])):
                        page_content = results['documents'][0][i]
                        metadata = results['metadatas'][0][i] if results.get('metadatas') and results['metadatas'][0] else {}
                        retrieved_docs.append(Document(page_content=page_content, metadata=metadata))

                context_text = "\n\n---\n\n".join([doc.page_content for doc in retrieved_docs])

                # Create the final prompt
                prompt = prompt_template.format(context=context_text, question=user_input)

                # --- LLM Interaction ---
                # Use the invoke method for the LLM chain
                if llm:
                     try:
                         # The invoke method directly returns the response content as a string
                         bot_response_content = llm.invoke(prompt)
                         bot_response = bot_response_content # Use the string content directly
                     except Exception as e:
                         bot_response = f"Error during LLM invocation: {e}"
                         print(bot_response)
                else:
                     bot_response = "LLM is not initialized."


            except Exception as e:
                bot_response = f"Error during document retrieval or processing: {e}"
                print(bot_response)

            # Add bot response to history
            chat_history.append({'speaker': 'bot', 'text': bot_response})

            # Update chat history in session
            session['chat_history'] = chat_history

            # Return JSON response for AJAX if using AJAX for chat (optional)
            # return jsonify({'response': bot_response})

    # Render chat template (for GET or non-AJAX POST)
    # Pass the full doctor info object to the template
    doctor_info = doctors_info.get(selected_doctor, {})
    return render_template('chat.html',
                           doctor_name=doctor_info.get('name', selected_doctor), # Get display name
                           doctor_details=doctor_info, # Pass the full info object
                           # language=next((item[1] for item in LANGUAGES if item[0] == selected_language), selected_language), # Get display name if language added back
                           chat_history=chat_history,
                           criteria=criteria # Still pass criteria in case it's needed elsewhere, but not displayed by default
                           )

@app.route('/patient_prompt')
def patient_prompt():
    return render_template('patient_form.html')

@app.route('/generate_prompt', methods=['POST'])
def generate_prompt():
    language = request.form.get('language')
    city = request.form.get('city')
    country = request.form.get('country')
    initial_problem = request.form.get('initial_problem')
    illness_status = request.form.get('illness_status')

    prompt = f"""**اطلاعات دریافت شده از بیمار:**
    - **زبان محاوره ای:** {language}
    - **محل سکونت:** {city}, {country}
    - **تشخیص/مشکل اولیه:** {initial_problem}
    - **وضعیت بیماری:** {illness_status}
    """

    # Convert markdown to HTML
    prompt_html = markdown.markdown(prompt)
    return render_template('prompt_result.html', prompt=prompt_html)

@app.route('/get_doctor_suggestions', methods=['POST'])
def get_doctor_suggestions():
    patient_prompt = request.form.get('patient_prompt')

    # Read doctors data from Excel
    try:
        doctors_df = pd.read_excel('doctors_data.xlsx')
        doctors_info_text = doctors_df.to_string(index=False)
    except FileNotFoundError:
        return "خطا: فایل doctors_data.xlsx یافت نشد."
    except Exception as e:
        return f"خطا در خواندن فایل اکسل: {e}"

    # Prepare prompt for LLM
    llm_query_prompt = f"""پرامت بیمار:
{patient_prompt}

لیست پزشکان متخصص:
{doctors_info_text}

با توجه به پرامت بیمار و لیست پزشکان، لطفا 1 تا 3 پزشک متخصص مناسب با شرایط ایشان را با زبان انتخاب شده کاربر (زبان محاوره ای او) پیشنهاد دهید. 
پاسخ شما باید شامل نام و نام خانوادگی و تخصص و رشته و شهر و تسلط به زبان و پروفایل آکسایا پزشکان پیشنهادی باشد.
مثال با زبان فارسی (فرمت پاسخ):
<br/><br/>
پیشنهاد 1: <br/>- <span style="font-weight: bold; color: red;">دکتر علی محمدی</span><br/>- <span style="font-weight: bold; color: orange;">متخصص قلب و عروق</span><br/>- <span style="font-weight: bold; color: orange;">شهر همدان</span><br/>- <span style="font-weight: bold; color: orange;">فقط فارسی</span><br/><a href="#" class="aksaya-profile-button">پروفایل آکسایا</a>
<br/><br/>
پیشنهاد 2: <br/>- <span style="font-weight: bold; color: red;">دکتر فاطمه حسینی</span><br/>- <span style="font-weight: bold; color: orange;">متخصص گوش و حلق وبینی</span><br/>- <span style="font-weight: bold; color: orange;">تهران</span><br/>- <span style="font-weight: bold; color: orange;">فارسی و انگلیسی</span><br/><a href="#" class="aksaya-profile-button">پروفایل آکسایا</a>
<br/><br/>
پیشنهاد 3: <br/>- <span style="font-weight: bold; color: red;">دکتر رضا کریمی</span><br/>- <span style="font-weight: bold; color: orange;">متخصص ارتوپدی</span><br/>- <span style="font-weight: bold; color: orange;">شیراز</span><br/>- <span style="font-weight: bold; color: orange;">فقط فارسی</span><br/><a href="#" class="aksaya-profile-button">پروفایل آکسایا</a>

مثال با زبان انگلیسی (فرمت پاسخ):
<br/><br/>
Suggestion 1: <br/>- <span style="font-weight: bold; color: red;">Dr. Ali Mohammadi</span><br/>- <span style="font-weight: bold; color: orange;">Cardiologist</span><br/>- <span style="font-weight: bold; color: orange;">Hamedan</span><br/>- <span style="font-weight: bold; color: orange;">Persian only</span><br/><a href="https://example.com/aksaya_profile_ali_en" class="aksaya-profile-button">Aksaya Profile</a>
"""

    # Call LLM
    global llm
    if llm is None:
        return "خطا: مدل زبانی LLM راه‌اندازی نشده است."

    try:
        llm_response = llm.invoke(llm_query_prompt)
        suggested_doctors_raw = llm_response.strip()
        
        # Process the LLM response to extract doctor information
        suggested_doctors_list = []
        current_doctor = []
        
        for line in suggested_doctors_raw.split('\n'):
            if line.strip():
                if line.startswith('پیشنهاد') or line.startswith('Suggestion'):
                    if current_doctor:
                        suggested_doctors_list.append('\n'.join(current_doctor))
                        current_doctor = []
                current_doctor.append(line)
        
        if current_doctor:
            suggested_doctors_list.append('\n'.join(current_doctor))

        # Create a list of dictionaries containing doctor info and their corresponding images
        doctors_with_images = []
        for i, doctor_info in enumerate(suggested_doctors_list):
            # Use different images for each doctor
            image_file = f"0006.png" if i == 0 else f"umsha.png" if i == 1 else "umsha_main.png"
            doctors_with_images.append({
                'info': doctor_info,
                'image': image_file
            })

    except Exception as e:
        return f"خطا در برقراری ارتباط با LLM: {e}"

    return render_template('doctor_suggestions.html', doctors=doctors_with_images)

@app.route('/translate', methods=['GET', 'POST'])
def translate():
    translation_result = None
    error = None
    input_text = ''
    src_lang = request.form.get('src_lang', 'en')
    tgt_lang = request.form.get('tgt_lang', 'fa')
    filename = None
    extracted_text = ''

    if request.method == 'POST':
        # دریافت متن یا فایل
        input_text = request.form.get('input_text', '').strip()
        uploaded_file = request.files.get('file')
        extracted_text = ''
        if uploaded_file and uploaded_file.filename:
            filename = secure_filename(uploaded_file.filename)
            ext = filename.split('.')[-1].lower()
            with tempfile.NamedTemporaryFile(delete=False, suffix='.'+ext) as tmp:
                uploaded_file.save(tmp.name)
                if ext == 'pdf':
                    try:
                        with open(tmp.name, 'rb') as f:
                            reader = PyPDF2.PdfReader(f)
                            for page in reader.pages:
                                extracted_text += page.extract_text() or ''
                    except Exception as e:
                        error = f'خطا در خواندن PDF: {e}'
                elif ext in ['docx', 'doc']:
                    try:
                        doc = docx.Document(tmp.name)
                        for para in doc.paragraphs:
                            extracted_text += para.text + '\n'
                    except Exception as e:
                        error = f'خطا در خواندن Word: {e}'
                else:
                    error = 'فرمت فایل پشتیبانی نمی‌شود.'
            input_text = extracted_text
        if not error and input_text:
            # آماده‌سازی prompt برای ترجمه
            prompt = f"ترجمه کن از {src_lang} به {tgt_lang}:\n{input_text}"
            try:
                global llm
                if llm is None:
                    error = 'مدل LLM راه‌اندازی نشده است.'
                else:
                    translation_result = llm.invoke(prompt)
            except Exception as e:
                error = f'خطا در ترجمه: {e}'
        elif not error:
            error = 'متنی برای ترجمه وارد نشده است.'
    return render_template('translate.html', translation_result=translation_result, error=error, input_text=input_text, src_lang=src_lang, tgt_lang=tgt_lang)

@app.route('/pdf_translate_status/<task_id>')
def pdf_translate_status(task_id):
    status_key = f"pdf_translate_status:{task_id}"
    status = redis_client.get(status_key)
    if status:
        return status
    return json.dumps({'progress': 0, 'status': 'در صف انتظار...'})

@app.route('/translate_pdf_advanced', methods=['GET', 'POST'])
def translate_pdf_advanced():
    import numpy as np
    import time
    import random
    translation_result = None
    error = None
    download_url = None
    MAX_PAGES_WARNING = 30
    MAX_PAGES_LIMIT = 50
    MAX_RETRIES = 3
    if request.method == 'POST':
        uploaded_file = request.files.get('file')
        src_lang = request.form.get('src_lang', 'en')
        tgt_lang = request.form.get('tgt_lang', 'fa')
        output_format = request.form.get('output_format', 'pdf')
        llm_model = request.form.get('llm_model', 'gpt-4.1-mini')
        temperature = float(request.form.get('temperature', 0.7))
        max_tokens = int(request.form.get('max_tokens', 1024))
        translation_mode = request.form.get('translation_mode', 'normal')
        translation_style = request.form.get('translation_style', 'general')
        options = {
            'keep_tables': bool(request.form.get('keep_tables')),
            'keep_images': bool(request.form.get('keep_images')),
            'keep_styles': bool(request.form.get('keep_styles')),
        }
        style_map = {
            'general': 'روزمره و عمومی',
            'scientific': 'علمی و دانشگاهی',
            'medical': 'تخصصی پزشکی',
            'literary': 'ادبی و داستانی',
            'news': 'خبری و رسانه‌ای',
            'technical': 'فنی و مهندسی',
            'legal': 'حقوقی و رسمی',
            'business': 'کسب‌وکار و تجاری',
        }
        style_text = style_map.get(translation_style, 'روزمره و عمومی')
        error_list = []
        if uploaded_file and uploaded_file.filename.lower().endswith('.pdf'):
            try:
                pdf_bytes = uploaded_file.read()
                doc = fitz.open(stream=pdf_bytes, filetype="pdf")
                num_pages = doc.page_count
                if num_pages > MAX_PAGES_LIMIT:
                    error = f"تعداد صفحات فایل بسیار زیاد است ({num_pages} صفحه). لطفاً فایل را به بخش‌های کوچک‌تر تقسیم کنید." \
                            " (حداکثر مجاز: ۵۰ صفحه)"
                    return render_template('translate_pdf_advanced.html', translation_result=translation_result, error=error, download_url=download_url)
                elif num_pages > MAX_PAGES_WARNING:
                    error = f"تعداد صفحات فایل زیاد است ({num_pages} صفحه). ترجمه ممکن است زمان‌بر باشد یا با خطا مواجه شود. پیشنهاد می‌شود فایل را به بخش‌های کوچک‌تر تقسیم کنید."
                import io
                output_bytes = io.BytesIO()
                docx_doc = None
                if output_format == 'docx':
                    from docx import Document
                    docx_doc = Document()
                if output_format == 'pdf':
                    from reportlab.pdfgen import canvas
                    from reportlab.lib.pagesizes import A4
                    can = canvas.Canvas(output_bytes, pagesize=A4)
                from langchain_openai import OpenAI
                llm_local = None
                if AVALAI_API_KEY and AVALAI_BASE_URL:
                    llm_local = OpenAI(
                        api_key=AVALAI_API_KEY,
                        base_url=AVALAI_BASE_URL,
                        model_name=llm_model,
                        temperature=temperature,
                        max_tokens=max_tokens
                    )
                for page_num, page in enumerate(doc):
                    images = []
                    if options['keep_images']:
                        for img_index, img in enumerate(page.get_images(full=True)):
                            xref = img[0]
                            base_image = doc.extract_image(xref)
                            image_bytes = base_image['image']
                            ext = base_image['ext']
                            images.append({'bytes': image_bytes, 'ext': ext, 'xref': xref})
                    table_lines = [l for l in page.get_drawings() if l['type'] == 'line']
                    # --- ترجمه جداول ---
                    if options['keep_tables'] and len(table_lines) > 4:
                        h_lines = [l['points'] for l in table_lines if abs(l['points'][1][1] - l['points'][0][1]) < 2]
                        v_lines = [l['points'] for l in table_lines if abs(l['points'][1][0] - l['points'][0][0]) < 2]
                        if len(h_lines) > 1 and len(v_lines) > 1:
                            y_coords = sorted(list(set([int(p[0][1]) for p in h_lines] + [int(p[1][1]) for p in h_lines])))
                            x_coords = sorted(list(set([int(p[0][0]) for p in v_lines] + [int(p[1][0]) for p in v_lines])))
                            table_data = []
                            for row in range(len(y_coords)-1):
                                row_data = []
                                for col in range(len(x_coords)-1):
                                    rect = fitz.Rect(x_coords[col], y_coords[row], x_coords[col+1], y_coords[row+1])
                                    cell_text = page.get_textbox(rect).strip()
                                    # ادغام سلول‌های کوتاه یا خالی
                                    if not cell_text or len(cell_text) < 2:
                                        row_data.append("")
                                        continue
                                    # ترجمه سلول با تلاش مجدد و تاخیر تصادفی
                                    translated = cell_text
                                    if llm_local:
                                        for attempt in range(MAX_RETRIES):
                                            try:
                                                if translation_mode == 'literal':
                                                    prompt = f"ترجمه کلمه به کلمه از {src_lang} به {tgt_lang} به سبک {style_text}:\n{cell_text}"
                                                elif translation_mode == 'formal':
                                                    prompt = f"ترجمه رسمی و اداری از {src_lang} به {tgt_lang} به سبک {style_text}:\n{cell_text}"
                                                else:
                                                    prompt = f"لطفاً متن زیر را از {src_lang} به {tgt_lang} به سبک {style_text} و به صورت روان ترجمه کن:\n{cell_text}"
                                                translated = llm_local.invoke(prompt)
                                                break
                                            except Exception as ex:
                                                if attempt == MAX_RETRIES-1:
                                                    translated = f"[خطا در ترجمه سلول: {ex}]"
                                                    error_list.append(f"صفحه {page_num+1}، جدول، سطر {row+1}، ستون {col+1}: {ex}")
                                                else:
                                                    time.sleep(1.5)
                                            time.sleep(random.uniform(0.5, 1.5))
                                    row_data.append(translated)
                                table_data.append(row_data)
                            if output_format == 'pdf':
                                y0 = 700
                                row_height = 20
                                col_width = 100 if len(x_coords) < 2 else int(500/len(x_coords))
                                for r, row in enumerate(table_data):
                                    for c, cell in enumerate(row):
                                        can.rect(50 + c*col_width, y0 - r*row_height, col_width, row_height)
                                        can.setFont("Helvetica", 10)
                                        can.drawString(55 + c*col_width, y0 - r*row_height + 5, cell if cell else "")
                                can.showPage()
                            else:
                                table = docx_doc.add_table(rows=len(table_data), cols=len(table_data[0]) if table_data else 1)
                                for r, row in enumerate(table_data):
                                    for c, cell in enumerate(row):
                                        table.cell(r, c).text = cell if cell else ""
                                docx_doc.add_paragraph("")
                        else:
                            # --- ترجمه پاراگرافی متن عادی صفحه ---
                            page_text = page.get_text().strip()
                            if page_text:
                                translated = page_text
                                if llm_local:
                                    for attempt in range(MAX_RETRIES):
                                        try:
                                            if translation_mode == 'literal':
                                                prompt = f"ترجمه کلمه به کلمه از {src_lang} به {tgt_lang} به سبک {style_text}:\n{page_text}"
                                            elif translation_mode == 'formal':
                                                prompt = f"ترجمه رسمی و اداری از {src_lang} به {tgt_lang} به سبک {style_text}:\n{page_text}"
                                            else:
                                                prompt = f"لطفاً متن زیر را از {src_lang} به {tgt_lang} به سبک {style_text} و به صورت روان ترجمه کن:\n{page_text}"
                                            translated = llm_local.invoke(prompt)
                                            break
                                        except Exception as ex:
                                            if attempt == MAX_RETRIES-1:
                                                translated = f"[خطا در ترجمه صفحه: {ex}]"
                                                error_list.append(f"صفحه {page_num+1}: {ex}")
                                            else:
                                                time.sleep(1.5)
                                        time.sleep(random.uniform(0.5, 1.5))
                                if output_format == 'pdf':
                                    can.setFont("Helvetica", 12)
                                    can.drawString(50, 800, f"صفحه {page_num+1}")
                                    textobject = can.beginText(50, 780)
                                    for line in translated.split('\n'):
                                        textobject.textLine(line)
                                    can.drawText(textobject)
                                    can.showPage()
                                else:
                                    docx_doc.add_heading(f"صفحه {page_num+1}", level=2)
                                    for line in translated.split('\n'):
                                        docx_doc.add_paragraph(line)
                    else:
                        # --- ترجمه پاراگرافی متن عادی صفحه ---
                        page_text = page.get_text().strip()
                        if page_text:
                            translated = page_text
                            if llm_local:
                                for attempt in range(MAX_RETRIES):
                                    try:
                                        if translation_mode == 'literal':
                                            prompt = f"ترجمه کلمه به کلمه از {src_lang} به {tgt_lang} به سبک {style_text}:\n{page_text}"
                                        elif translation_mode == 'formal':
                                            prompt = f"ترجمه رسمی و اداری از {src_lang} به {tgt_lang} به سبک {style_text}:\n{page_text}"
                                        else:
                                            prompt = f"لطفاً متن زیر را از {src_lang} به {tgt_lang} به سبک {style_text} و به صورت روان ترجمه کن:\n{page_text}"
                                        translated = llm_local.invoke(prompt)
                                        break
                                    except Exception as ex:
                                        if attempt == MAX_RETRIES-1:
                                            translated = f"[خطا در ترجمه صفحه: {ex}]"
                                            error_list.append(f"صفحه {page_num+1}: {ex}")
                                        else:
                                            time.sleep(1.5)
                                    time.sleep(random.uniform(0.5, 1.5))
                            if output_format == 'pdf':
                                can.setFont("Helvetica", 12)
                                can.drawString(50, 800, f"صفحه {page_num+1}")
                                textobject = can.beginText(50, 780)
                                for line in translated.split('\n'):
                                    textobject.textLine(line)
                                can.drawText(textobject)
                                can.showPage()
                            else:
                                docx_doc.add_heading(f"صفحه {page_num+1}", level=2)
                                for line in translated.split('\n'):
                                    docx_doc.add_paragraph(line)
                    # درج تصاویر در خروجی (در انتهای صفحه)
                    if options['keep_images'] and images:
                        if output_format == 'pdf':
                            from reportlab.lib.utils import ImageReader
                            y_img = 600
                            for img in images:
                                img_stream = io.BytesIO(img['bytes'])
                                can.drawImage(ImageReader(img_stream), 50, y_img, width=200, height=120, mask='auto')
                                y_img -= 130
                            can.showPage()
                        else:
                            from docx.shared import Inches
                            for img in images:
                                img_stream = io.BytesIO(img['bytes'])
                                docx_doc.add_picture(img_stream, width=Inches(2.5))
                if output_format == 'pdf':
                    can.save()
                    output_bytes.seek(0)
                    if error_list:
                        error = 'برخی خطاها در ترجمه رخ داد:\n' + '\n'.join(error_list)
                    return send_file(
                        output_bytes,
                        as_attachment=True,
                        download_name="translated.pdf",
                        mimetype="application/pdf"
                    )
                else:
                    docx_doc.save(output_bytes)
                    output_bytes.seek(0)
                    if error_list:
                        error = 'برخی خطاها در ترجمه رخ داد:\n' + '\n'.join(error_list)
                    return send_file(
                        output_bytes,
                        as_attachment=True,
                        download_name="translated.docx",
                        mimetype="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                    )
            except Exception as e:
                error = f"خطا در پردازش PDF: {e}"
        else:
            error = "لطفاً یک فایل PDF معتبر بارگذاری کنید."
    return render_template('translate_pdf_advanced.html', translation_result=translation_result, error=error, download_url=download_url)

@app.route('/extract_tables_images_demo')
def extract_tables_images_demo():
    pdf_path = os.path.join(BASE_DIR, 'Fundamental.pdf')
    doc = fitz.open(pdf_path)
    tables_html = []
    images_html = []
    for page_num, page in enumerate(doc):
        # استخراج تصاویر
        for img_index, img in enumerate(page.get_images(full=True)):
            xref = img[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image['image']
            ext = base_image['ext']
            img_data_uri = f"data:image/{ext};base64," + base64.b64encode(image_bytes).decode()
            images_html.append(f'<div><b>صفحه {page_num+1} - تصویر {img_index+1}:</b><br><img src="{img_data_uri}" style="max-width:400px;max-height:300px;"/></div>')
        # استخراج جداول (ساده: خطوط جدول)
        table_lines = [l for l in page.get_drawings() if l['type'] == 'line']
        if table_lines:
            tables_html.append(f'<div><b>صفحه {page_num+1} - جدول (خطوط یافت شد):</b><br><pre>{table_lines}</pre></div>')
    html = '<h2>تصاویر استخراج‌شده</h2>' + ''.join(images_html) + '<hr><h2>جداول (خطوط جدول)</h2>' + ''.join(tables_html)
    return html

if __name__ == '__main__':
    # Ensure the templates and static folders are correctly located
    app.run(debug=True) # Run in debug mode for development