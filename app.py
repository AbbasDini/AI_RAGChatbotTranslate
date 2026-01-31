import os
from flask import Flask, render_template, request, redirect, url_for, session, jsonify
# from langchain.vectorstores import Chroma # No longer needed for direct querying
from langchain.embeddings import SentenceTransformerEmbeddings
# Removed RetrievalQA
from dotenv import load_dotenv
import pandas as pd # Import pandas
import markdown # Import the markdown library

# Import the specific LLM class and prompt template
from langchain_openai import OpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document # Import Document class

# Import chromadb for direct client interaction
import chromadb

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

# --- Routes ---

@app.route('/')
def index():
    """Render the landing page with two main options."""
    return render_template('landing.html')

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


if __name__ == '__main__':
    # Ensure the templates and static folders are correctly located
    app.run(debug=True) # Run in debug mode for development