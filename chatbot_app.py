import streamlit as st
import spacy
import re
import string
import pandas as pd
import numpy as np
from transformers import pipeline

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ABSA Expert Chatbot · PRT597",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CSS: Clean light theme ─────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Lora:ital,wght@0,400;0,600;1,400&family=IBM+Plex+Sans:wght@300;400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root {
    --white:       #ffffff;
    --bg:          #f7f6f3;
    --bg2:         #eeecea;
    --border:      #dbd9d4;
    --border2:     #c8c5bf;
    --text:        #1a1916;
    --text2:       #4a4845;
    --text3:       #8a8784;
    --blue:        #1d4ed8;
    --blue-light:  #eff6ff;
    --blue-mid:    #bfdbfe;
    --amber:       #b45309;
    --amber-light: #fffbeb;
    --red:         #dc2626;
    --red-light:   #fef2f2;
    --green:       #16a34a;
    --green-light: #f0fdf4;
    --radius:      12px;
    --radius-sm:   8px;
    --shadow:      0 1px 3px rgba(0,0,0,0.08), 0 1px 2px rgba(0,0,0,0.04);
    --shadow-md:   0 4px 12px rgba(0,0,0,0.08), 0 2px 4px rgba(0,0,0,0.04);
}

html, body, [data-testid="stApp"] {
    background: var(--bg) !important;
    font-family: 'IBM Plex Sans', sans-serif;
    color: var(--text);
}

#MainMenu, footer, header { visibility: hidden; }
[data-testid="stToolbar"] { display: none; }
.block-container { padding: 0 !important; max-width: 100% !important; }

[data-testid="stSidebar"] {
    background: var(--white) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] > div:first-child { padding: 0 !important; }

[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
    padding: 2px 0 !important;
}

[data-testid="stChatInput"] {
    background: var(--white) !important;
    border: 1.5px solid var(--border2) !important;
    border-radius: var(--radius) !important;
    color: var(--text) !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
    box-shadow: var(--shadow) !important;
}
[data-testid="stChatInput"]:focus-within {
    border-color: var(--blue) !important;
    box-shadow: 0 0 0 3px rgba(29,78,216,0.1) !important;
}

.stButton > button {
    background: var(--white) !important;
    border: 1px solid var(--border2) !important;
    color: var(--text2) !important;
    border-radius: var(--radius-sm) !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
    font-size: 12px !important;
    font-weight: 500 !important;
    padding: 6px 12px !important;
    transition: all 0.15s ease !important;
    width: 100% !important;
    text-align: left !important;
    box-shadow: var(--shadow) !important;
}
.stButton > button:hover {
    background: var(--blue-light) !important;
    border-color: var(--blue) !important;
    color: var(--blue) !important;
}

[data-testid="stRadio"] label {
    color: var(--text) !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
    font-size: 14px !important;
}

::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border2); border-radius: 4px; }
</style>
""", unsafe_allow_html=True)

# ── Load models ────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading NLP models — first run takes ~30 seconds...")
def load_models():
    nlp = spacy.load("en_core_web_sm")
    roberta = pipeline(
        "sentiment-analysis",
        model="cardiffnlp/twitter-roberta-base-sentiment",
        tokenizer="cardiffnlp/twitter-roberta-base-sentiment",
        max_length=128,
        truncation=True
    )
    return nlp, roberta

nlp_spacy, roberta = load_models()


# ── Load Dataset ───────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading dataset...")
def load_dataset():
    """Load Tweets.csv from Google Drive or local path."""
    import os
    # Try multiple possible locations
    paths = [
        '/content/drive/MyDrive/Tweets.csv',
        '/content/drive/MyDrive/Airline_ABSA/Tweets.csv',
        '/content/Tweets.csv',
        'Tweets.csv',
    ]
    for path in paths:
        if os.path.exists(path):
            df = pd.read_csv(path)
            # Basic cleaning
            df = df.dropna(subset=['text','airline_sentiment'])
            df['text'] = df['text'].astype(str)
            return df, path
    return None, None

df_tweets, data_path = load_dataset()

# ── Compute real stats from dataset if available ───────────────────────────────
def get_real_stats():
    if df_tweets is None:
        return None
    stats = {}
    stats['total']    = len(df_tweets)
    stats['negative'] = (df_tweets['airline_sentiment']=='negative').sum()
    stats['neutral']  = (df_tweets['airline_sentiment']=='neutral').sum()
    stats['positive'] = (df_tweets['airline_sentiment']=='positive').sum()
    stats['neg_pct']  = stats['negative']/stats['total']*100
    stats['airlines'] = df_tweets['airline'].value_counts().to_dict()
    stats['top_airline'] = df_tweets['airline'].value_counts().index[0]
    stats['top_airline_count'] = df_tweets['airline'].value_counts().iloc[0]
    if 'negativereason' in df_tweets.columns:
        stats['top_reason'] = df_tweets['negativereason'].value_counts().index[0]
        stats['top_reason_count'] = df_tweets['negativereason'].value_counts().iloc[0]
    return stats

REAL_STATS = get_real_stats()

def get_sample_tweets(aspect_keywords, n=3):
    """Get real sample tweets related to an aspect from the dataset."""
    if df_tweets is None:
        return []
    mask = df_tweets['text'].str.lower().str.contains('|'.join(aspect_keywords[:3]), na=False)
    subset = df_tweets[mask & (df_tweets['airline_sentiment']=='negative')]
    if len(subset) == 0:
        return []
    sample = subset.sample(min(n, len(subset)), random_state=42)
    return sample['text'].tolist()


# ══════════════════════════════════════════════════════════════════════════════
# PRAMISHA — AIRLINE DOMAIN
# ══════════════════════════════════════════════════════════════════════════════
AIRLINE_VOCAB = {
    'Customer Service': {
        'service','staff','crew','agent','representative','rude','help',
        'assist','attitude','employee','attendant','manager','support',
        'complaint','apology','customer','personnel','hostile','unhelpful'
    },
    'Flight Delays': {
        'delay','late','cancel','delayed','cancelled','wait','departure',
        'arrival','overbook','connection','rebook','schedule','diverted',
        'grounded','missed','tarmac','postponed','hours','waiting'
    },
    'Baggage Handling': {
        'bag','bags','luggage','baggage','suitcase','lost','missing',
        'damaged','claim','carousel','belongings','checked','broken',
        'handle','wheel','carry','stolen'
    },
    'Check-in & Boarding': {
        'checkin','check-in','boarding','board','gate','line','queue',
        'ticket','booking','reservation','upgrade','priority','kiosk',
        'counter','terminal','security','seat assignment'
    },
    'Seat Comfort': {
        'seat','seats','legroom','cramped','comfort','recline','tight',
        'narrow','cushion','armrest','pitch','aisle','window','economy',
        'premium','spacious','uncomfortable','space'
    },
    'Food & Beverages': {
        'food','drink','drinks','meal','meals','snack','snacks','beverage',
        'coffee','water','eat','hungry','menu','wine','juice','dinner',
        'lunch','breakfast','stale','cold','awful food'
    }
}

AIRLINE_KB = {
    'accuracy':       "Cardiff Twitter-RoBERTa achieved **74.0% accuracy** on a 1,000-tweet sample with a Cohen's kappa of 0.575. The majority-class baseline for this dataset is 62.7%, so the model is 11.3 percentage points above chance.",
    'coverage':       "spaCy noun phrase extraction (Method A) covers **73.8%** of tweets. The remaining 26.2% use implicit complaint language like *'worst flight ever'* — no extractable noun phrase exists in those tweets.",
    'most_negative':  "**Customer Service** is the most negatively discussed aspect at **60.6% negative**. Passengers complain most about staff attitude, unhelpful agents, and poor complaint handling.",
    'least_negative': "**Food and Beverages** is the least negative aspect at **33.3% negative**. Passengers are relatively more satisfied with onboard food and drink compared to other service areas.",
    'dataset':        "The **Twitter US Airline Sentiment** dataset by CrowdFlower (2015) contains **14,640 tweets** across six US carriers: United, American, Southwest, Delta, US Airways, and Virgin America.",
    'agreement':      "Overall agreement between spaCy aspect extraction and the gold-standard negativereason labels is **58.7%** — 42 percentage points above the 16.7% random-chance baseline for six categories.",
    'best_cat':       "**Flight Delays** is the best-performing category at **77.4% agreement** with the gold standard. Passengers use a consistent, small vocabulary: delay, cancel, late, missed connection.",
    'worst_cat':      "**Check-in and Boarding** is the hardest to detect at **24.0% agreement**. Passengers describe boarding problems in many indirect and varied ways.",
    'limitations':    "Key limitations: (1) Data from 2015 only. (2) Median tweet length just 10 tokens. (3) 62.7% class imbalance — negative tweets dominate. (4) 26.2% of tweets have no detectable aspect. (5) Crowd-sourced labels with unknown inter-annotator agreement.",
    'method':         "Aspect extraction uses **spaCy** noun phrase parsing with ASPECT_VOCAB (Method A). A **keyword baseline** (Method B) was also implemented for comparison. Sentiment uses **Cardiff Twitter-RoBERTa** zero-shot.",
    'absa':           "**ABSA (Aspect-Based Sentiment Analysis)** identifies both *what* is being discussed (the aspect) and *how* it is discussed (the sentiment). For example: *'crew was rude but food was great'* → Customer Service: Negative, Food: Positive.",
    'roberta':        "**Cardiff Twitter-RoBERTa** was pre-trained on 124 million tweets using masked language modelling, then fine-tuned on TweetEval. It uses bidirectional self-attention — every token attends to every other token simultaneously.",
    'method_b':       "**Method B (keyword baseline)** uses plain substring matching with no grammatical parsing. It was added to test whether spaCy's linguistic structure adds value beyond vocabulary matching alone. Both methods were evaluated against the same gold standard.",
    'model_compare':  "The same Cardiff RoBERTa model achieves **74.0% on airline tweets** but only **51.5% on movie reviews** — a 22.5 percentage point gap. This is domain fit: RoBERTa was pre-trained on 124 million tweets, so airline language is familiar to it.",
}


# ── Shared maps ────────────────────────────────────────────────────────────────
LABEL_MAP   = {'LABEL_0': 'Negative', 'LABEL_1': 'Neutral', 'LABEL_2': 'Positive'}
LABEL_COLOR = {'LABEL_0': '#dc2626',  'LABEL_1': '#b45309', 'LABEL_2': '#16a34a'}
LABEL_BG    = {'LABEL_0': '#fef2f2',  'LABEL_1': '#fffbeb', 'LABEL_2': '#f0fdf4'}
LABEL_ICON  = {'LABEL_0': '😠',       'LABEL_1': '😐',      'LABEL_2': '😊'}

# ── Core functions ─────────────────────────────────────────────────────────────
def clean_text(text):
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'#(\w+)', r'\1', text)
    text = re.sub(r'<.*?>', '', text)
    text = text.lower().strip()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

def extract_all_aspects(text, vocab):
    cleaned = clean_text(text)
    doc = nlp_spacy(cleaned)
    scores = {asp: 0.0 for asp in vocab}
    for chunk in doc.noun_chunks:
        ct = chunk.text.lower()
        for asp, kws in vocab.items():
            for kw in kws:
                if kw in ct:
                    scores[asp] += 1.5
    for asp, kws in vocab.items():
        for kw in kws:
            if kw in cleaned:
                scores[asp] += 0.5
    found = [(asp, sc) for asp, sc in scores.items() if sc > 0]
    found.sort(key=lambda x: x[1], reverse=True)
    return found

def predict_sentiment(text):
    result = roberta(text[:512])[0]
    return result['label'], result['score']

def is_opinion_text(text):
    t = text.lower().strip()
    if t.endswith('?'):
        return False
    opinion_words = [
        'like','love','hate','terrible','awful','amazing','great','bad','good',
        'horrible','excellent','worst','best','rude','helpful','lost','broken',
        'delayed','cancelled','dirty','clean','comfortable','uncomfortable',
        'disappointed','happy','angry','frustrated','pleased','satisfied',
        'not','never','always','but','however','although','though','really',
        'absolutely','completely','totally','disgusting','fantastic','perfect'
    ]
    words = t.split()
    has_opinion = any(w in words for w in opinion_words)
    return (len(words) >= 3 and has_opinion) or len(words) >= 9

def wants_analysis(text):
    t = text.lower()
    return any(tr in t for tr in [
        'analyse','analyze','check this','classify','sentiment of',
        'what do you think about','evaluate this','test this',
        'this tweet','this review','what about this','look at this'
    ])

def kb_lookup(text, kb):
    t = text.lower()
    keyword_map = {
        'accuracy':    ['accura','performance','how good','how well','74','51','53','kappa','percent'],
        'coverage':    ['coverage','cover','73.8','26.2','detect','find aspect','no aspect'],
        'most_negative':['most negative','worst aspect','biggest complaint'],
        'least_negative':['least negative','best aspect','least complaint'],
        'dataset':     ['dataset','data','how many','crowdflower','imdb','14640','6000','tweets in','reviews in'],
        'agreement':   ['agreement','58.7','gold standard','evaluated against','compare to label'],
        'best_cat':    ['best category','flight delay','77.4','highest agreement'],
        'worst_cat':   ['worst category','check in','boarding','24.0','lowest agreement'],
        'limitations': ['limit','weakness','problem','issue','drawback','what is wrong'],
        'method':      ['how does it work','how do you work','method','approach','pipeline'],
        'absa':        ['what is absa','absa mean','explain absa','aspect based'],
        'roberta':     ['what is roberta','how roberta','cardiff','transformer model','what model'],
        'method_b':    ['method b','keyword baseline','comparison','baseline method'],
        'model':       ['which model','what model','textcategorizer','textcat','two model'],
        'why_lower':   ['why lower','why different','why 51','why worse','movie lower'],
        'neutral':     ['neutral class','f1 score','0.21','0.56','neutral difficult'],
        'aspects':     ['what aspect','which aspect','categories','acting','plot','direction'],
        'training':    ['how trained','15 epoch','training data','train the model'],
        'human_eval':  ['human eval','manual test','9 out of 10','human verification'],
        'comparison':  ['compare','both domain','22.5','gap','difference between'],
        'model_compare':['why different accuracy','same model','74 and 51'],
    }
    scores = {}
    for key, keywords in keyword_map.items():
        if key in kb:
            for kw in keywords:
                if kw in t:
                    scores[key] = scores.get(key, 0) + 1
    if not scores:
        return None
    return kb[max(scores, key=scores.get)]

def handle_small_talk(text):
    t = text.lower().strip()
    words = t.split()
    n = len(words)
    # Airline/opinion words that mean it is a tweet, not small talk
    domain_words = {
        'bag','luggage','flight','service','staff','seat','food','delay','cancel',
        'boarding','gate','crew','airline','plane','ticket','lost','broken','rude',
        'terrible','awful','bad','good','love','hate','never','worst','best',
        'helped','nobody','completely','absolutely','refused','destroyed'
    }
    has_domain = any(w in domain_words for w in words)

    # Greetings — only fire if short AND no domain words
    if not has_domain and n <= 4:
        if any(t == w or t.startswith(w) for w in ['hello','hi','hey','howdy']):
            return "Hello! 👋 Welcome to the **Group ABSA Expert Chatbot**. Paste any airline tweet for live analysis, or ask me about the model results and methodology."
        if t in ['good morning','good afternoon','good evening']:
            return "Good day! 😊 Ready to analyse airline tweets or answer your questions."
        if t in ['thanks','thank you','cheers','ty','thank']:
            return "You're welcome! Feel free to ask anything else about the project."
        if t in ['bye','goodbye','see you','farewell','cya']:
            return "Goodbye! Good luck with the viva! 👋"

    if any(w in t for w in ['how are you','how r you','how are u']) and n <= 6:
        return "Doing well, thank you! Ready to analyse text or answer questions about sentiment analysis."

    if any(w in t for w in ['who are you','what are you','your name','about you']):
        return "I am the **PRT597 Group ABSA Expert Chatbot** developed at Charles Darwin University. I use spaCy noun phrase extraction and Cardiff Twitter-RoBERTa for airline tweet sentiment analysis."

    if any(w in t for w in ['what can you do','what do you do','capabilities','how do you work']) and n <= 8:
        return ("Here is what I can do:\n\n"
                "**1. Analyse any tweet** — paste it and I detect the aspect and sentiment live\n"
                "**2. Answer expert questions** about the model, data, and results\n"
                "**3. Compare both domains** — ask about the 22.5pp accuracy gap\n\n"
                "Ask me anything about airline sentiment analysis.")

    if any(w in t for w in ['compare both','22.5','74 and 51','both domains','difference between domain']):
        return ("**Cross-Domain Finding:**\n\n"
                "The same Cardiff Twitter-RoBERTa model achieves **74.0%** on airline tweets "
                "but only **51.5%** on movie reviews — a 22.5 percentage point gap.\n\n"
                "The cause is domain fit. RoBERTa was pre-trained on 124 million tweets so airline "
                "language is familiar to it. IMDb reviews average 167 words with hedging and irony "
                "that tweet-trained models have never seen in labelled form.")
    return None

def wants_analysis(text):
    t = text.lower()
    return any(tr in t for tr in [
        'analyse','analyze','check this','classify','sentiment of',
        'what do you think about','evaluate this','test this',
        'this tweet','this review','what about this','look at this'
    ])

def kb_lookup(text, kb):
    t = text.lower()
    keyword_map = {
        'accuracy':    ['accura','performance','how good','how well','74','51','53','kappa','percent'],
        'coverage':    ['coverage','cover','73.8','26.2','detect','find aspect','no aspect'],
        'most_negative':['most negative','worst aspect','biggest complaint'],
        'least_negative':['least negative','best aspect','least complaint'],
        'dataset':     ['dataset','data','how many','crowdflower','imdb','14640','6000','tweets in','reviews in'],
        'agreement':   ['agreement','58.7','gold standard','evaluated against','compare to label'],
        'best_cat':    ['best category','flight delay','77.4','highest agreement'],
        'worst_cat':   ['worst category','check in','boarding','24.0','lowest agreement'],
        'limitations': ['limit','weakness','problem','issue','drawback','what is wrong'],
        'method':      ['how does it work','how do you work','method','approach','pipeline'],
        'absa':        ['what is absa','absa mean','explain absa','aspect based'],
        'roberta':     ['what is roberta','how roberta','cardiff','transformer model','what model'],
        'method_b':    ['method b','keyword baseline','comparison','baseline method'],
        'model':       ['which model','what model','textcategorizer','textcat','two model'],
        'why_lower':   ['why lower','why different','why 51','why worse','movie lower'],
        'neutral':     ['neutral class','f1 score','0.21','0.56','neutral difficult'],
        'aspects':     ['what aspect','which aspect','categories','acting','plot','direction'],
        'training':    ['how trained','15 epoch','training data','train the model'],
        'human_eval':  ['human eval','manual test','9 out of 10','human verification'],
        'comparison':  ['compare','both domain','22.5','gap','difference between'],
        'model_compare':['why different accuracy','same model','74 and 51'],
    }
    scores = {}
    for key, keywords in keyword_map.items():
        if key in kb:
            for kw in keywords:
                if kw in t:
                    scores[key] = scores.get(key, 0) + 1
    if not scores:
        return None
    return kb[max(scores, key=scores.get)]

def handle_small_talk(text):
    t = text.lower().strip()
    if any(w in t for w in ['hello','hi','hey','good morning','good afternoon','good evening','howdy']):
        return "Hello! 👋 Welcome to the **Group ABSA Expert Chatbot**. Paste any airline tweet and I will detect the aspect and sentiment. Or ask me about the model results and methodology."
    if any(w in t for w in ['how are you','you okay','how r you','how are u']):
        return "Doing well, thank you for asking! Ready to analyse text or answer your questions about sentiment analysis. 😊"
    if any(w in t for w in ['thank','thanks','cheers','appreciate']):
        return "You're welcome! Feel free to ask anything else about the project."
    if any(w in t for w in ['bye','goodbye','see you','farewell']):
        return "Goodbye! Good luck with the viva! 👋"
    if any(w in t for w in ['who are you','what are you','your name','about you']):
        return "I am the **PRT597 Group ABSA Expert Chatbot** developed at Charles Darwin University. I use spaCy noun phrase extraction and Cardiff Twitter-RoBERTa for airline tweet sentiment analysis."
    if any(w in t for w in ['what can you do','what do you do','capabilities','how do you work','help me understand','can you help me']) and len(t.split()) <= 8:
        return ("Here is what I can do:\n\n"
                "**1. Analyse any text** — paste it and I detect the aspect and sentiment live\n"
                "**2. Answer expert questions** about the model, data, and results\n"
                "**3. Compare both domains** — ask about the 22.5pp accuracy gap\n\n"
                "Ask me anything about airline sentiment analysis.")
    if any(w in t for w in ['compare','both','22.5','74 and 51','difference between domain']):
        return ("**Cross-Domain Finding:**\n\n"
                "The same Cardiff Twitter-RoBERTa model achieves **74.0%** on airline tweets "
                "but only **51.5%** on movie reviews — a 22.5 percentage point gap using identical code.\n\n"
                "The cause is domain fit. RoBERTa was pre-trained on 124 million tweets, so airline "
                "language is familiar to it. IMDb reviews average 167 words with hedging and irony "
                "that tweet-trained models have never encountered in labelled form.")
    return None

# ── Response builders ──────────────────────────────────────────────────────────
def is_out_of_domain(text):
    """Detect questions clearly outside airline/NLP domain."""
    t = text.lower()
    out_keywords = [
        'weather','recipe','football','cricket','rugby','basketball','cook',
        'capital city','president','prime minister','movie recommend','song',
        'music recommend','video game','sport score','stock price','crypto',
        'bitcoin','who invented','history of','translate','poem','joke',
        'horoscope','lottery','fashion','makeup','hairstyle','dating',
        'relationship advice','health advice','medical advice','law advice'
    ]
    return any(kw in t for kw in out_keywords)


def get_airline_response(user_input):
    talk = handle_small_talk(user_input)
    if talk:
        return talk, 'text'

    if wants_analysis(user_input):
        tweet = user_input
        for trigger in ['analyse this:','analyze this:','check this:','classify this:',
                        'this tweet:','analyse:','analyze:','what do you think about:',
                        'sentiment of:','evaluate this:']:
            tweet = tweet.lower().replace(trigger,'').strip()
        tweet = tweet.strip('"\'').strip()
        if len(tweet.split()) < 2:
            return "Please include the tweet text. Example: *the crew was incredibly rude and refused to help*", 'text'
        aspects = extract_all_aspects(tweet, AIRLINE_VOCAB)
        label, score = predict_sentiment(tweet)
        return (tweet, aspects, label, score), 'result'

    if is_opinion_text(user_input):
        kb = kb_lookup(user_input, AIRLINE_KB)
        t = user_input.lower()
        has_question = any(w in t for w in ['what','why','how','when','where','which','who','is','are','do','does'])
        if kb and has_question:
            return kb, 'info'
        aspects = extract_all_aspects(user_input, AIRLINE_VOCAB)
        label, score = predict_sentiment(user_input)
        return (user_input, aspects, label, score), 'result'

    kb = kb_lookup(user_input, AIRLINE_KB)
    if kb:
        return kb, 'info'

    # Check if clearly out of domain
    if is_out_of_domain(user_input):
        return ("That question is outside my domain. I specialise in **airline tweet sentiment analysis** only.\n\n"
                "I can help with:\n"
                "- Analysing any airline tweet live\n"
                "- Questions about the model results and accuracy\n"
                "- Explaining how the ABSA pipeline works\n\n"
                "Try typing: *my flight was delayed and the staff were unhelpful*", 'text')

    return ("I did not quite understand that. Try:\n\n"
            "- Paste a tweet: *my bag was destroyed and staff refused to help*\n"
            "- Ask about results: *What is the most negative aspect?*\n"
            "- Ask about the model: *How accurate is your model?*\n"
            "- Ask about data: *How many tweets are in the dataset?*", 'text')


# ── Card renderers ─────────────────────────────────────────────────────────────
def render_result(text, aspects, label, score):
    color = LABEL_COLOR.get(label, "#4a4845")
    sent  = LABEL_MAP.get(label, label)
    icon  = LABEL_ICON.get(label, "?")
    txt   = text[:160].replace('"', "'") + ("..." if len(text) > 160 else "")
    conf  = f"{score:.0%}"
    if aspects:
        n_asp = len(aspects)
        label_txt = f"{n_asp} ASPECT{'S' if n_asp>1 else ''} DETECTED"
        pills = ""
        for a, _ in aspects[:3]:
            pills += f'<span style="display:inline-block;background:#fff;border:1px solid #dbd9d4;border-radius:20px;padding:3px 12px;font-size:13px;color:#1a1916;margin:2px 4px 2px 0;">{a}</span>'
        asp = f'<div style="margin-bottom:10px;"><p style="font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:1.2px;color:#8a8784;margin:0 0 6px 0;font-family:monospace;">{label_txt}</p>{pills}</div>'
    else:
        asp = '<div style="margin-bottom:10px;"><p style="font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:1.2px;color:#8a8784;margin:0 0 4px 0;font-family:monospace;">NO ASPECT DETECTED</p><p style="font-size:13px;color:#8a8784;font-style:italic;margin:0;">Implicit complaint language</p></div>'
    return (
        f'<div style="background:#ffffff;border:1px solid {color}40;border-left:4px solid {color};border-radius:12px;padding:20px 22px;margin:10px 0;box-shadow:0 2px 8px rgba(0,0,0,0.07);">'
        f'<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:14px;">'
        f'<div style="display:flex;align-items:center;gap:10px;">'
        f'<span style="font-size:28px;">{icon}</span>'
        f'<div><p style="font-size:10px;font-weight:600;text-transform:uppercase;letter-spacing:1.5px;color:#8a8784;margin:0;font-family:monospace;">SENTIMENT</p>'
        f'<p style="font-size:22px;font-weight:700;color:{color};margin:0;">{sent}</p></div></div>'
        f'<div><p style="font-size:10px;font-weight:600;text-transform:uppercase;letter-spacing:1.5px;color:#8a8784;margin:0;text-align:right;font-family:monospace;">CONFIDENCE</p>'
        f'<p style="font-size:28px;font-weight:700;color:{color};margin:0;text-align:right;font-family:monospace;">{conf}</p></div></div>'
        f'<div style="background:#f7f6f3;border-radius:8px;padding:12px 14px;margin-bottom:12px;border:1px solid #eeecea;">'
        f'<p style="font-size:10px;font-weight:600;text-transform:uppercase;letter-spacing:1.2px;color:#8a8784;margin:0 0 4px 0;font-family:monospace;">ANALYSED TEXT</p>'
        f'<p style="font-size:14px;color:#1a1916;font-style:italic;margin:0;">"{txt}"</p></div>'
        f'{asp}'
        f'<p style="font-size:11px;color:#8a8784;border-top:1px solid #eeecea;padding-top:8px;margin:0;font-family:monospace;">spaCy + Cardiff Twitter-RoBERTa</p>'
        f'</div>'
    )

def render_info(text):
    import re as _re
    body = _re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text.replace("\n", "<br>"))
    return f'<div style="background:#eff6ff;border:1px solid #bfdbfe;border-radius:12px;padding:16px 20px;margin:8px 0;font-size:15px;line-height:1.7;color:#1e3a5f;max-width:92%;"><p style="margin:0;">{body}</p></div>'


def render_bot(text):
    import re as _re
    body = _re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text.replace("\n", "<br>"))
    return f'<div style="background:#ffffff;border:1px solid #eeecea;border-radius:12px;padding:14px 18px;margin:6px 0;font-size:15px;line-height:1.7;color:#1a1916;max-width:88%;box-shadow:0 1px 3px rgba(0,0,0,0.07);"><p style="margin:0;">{body}</p></div>'


def render_user(text):
    return f'<div style="background:#1d4ed8;border-radius:12px;padding:12px 16px;margin:6px 0 6px auto;font-size:15px;line-height:1.6;color:#ffffff;max-width:82%;box-shadow:0 1px 3px rgba(0,0,0,0.08);text-align:right;"><p style="margin:0;">{text}</p></div>'



with st.sidebar:
    st.markdown("""
    <div style="padding:24px 20px 16px;border-bottom:1px solid #eeecea;">
        <div style="font-family:'IBM Plex Mono',monospace;font-size:11px;font-weight:500;
                    text-transform:uppercase;letter-spacing:2px;color:#1d4ed8;margin-bottom:6px;">
            PRT597 · CDU · 2026
        </div>
        <div style="font-family:'Lora',serif;font-size:20px;font-weight:600;
                    color:#1a1916;line-height:1.3;">
            ABSA Expert<br>Chatbot
        </div>
        <div style="font-family:'IBM Plex Sans',sans-serif;font-size:13px;
                    color:#8a8784;margin-top:4px;">
            Aspect-Based Sentiment Analysis
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="padding:16px 20px 8px;">
        <div style="font-size:10px;font-weight:600;text-transform:uppercase;
                    letter-spacing:2px;color:#8a8784;margin-bottom:10px;
                    font-family:'IBM Plex Mono',monospace;">AIRLINE DOMAIN</div>
    </div>
    """, unsafe_allow_html=True)

    # Fixed airline domain — no switcher needed
    is_airline = True

    st.markdown('''
    <div style="margin:8px 20px 4px;background:#eff6ff;border:1px solid #bfdbfe;
                border-radius:10px;padding:14px;">
        <div style="font-family:\'IBM Plex Mono\',monospace;font-size:10px;font-weight:600;
                    text-transform:uppercase;letter-spacing:1px;color:#1d4ed8;margin-bottom:10px;">
            Group ABSA Chatbot
        </div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">
            <div style="background:white;border-radius:8px;padding:8px 10px;border:1px solid #dbeafe;">
                <div style="font-size:10px;color:#8a8784;font-family:\'IBM Plex Mono\',monospace;">ACCURACY</div>
                <div style="font-size:18px;font-weight:600;color:#1d4ed8;font-family:\'IBM Plex Mono\',monospace;">74.0%</div>
            </div>
            <div style="background:white;border-radius:8px;padding:8px 10px;border:1px solid #dbeafe;">
                <div style="font-size:10px;color:#8a8784;font-family:\'IBM Plex Mono\',monospace;">AGREEMENT</div>
                <div style="font-size:18px;font-weight:600;color:#1d4ed8;font-family:\'IBM Plex Mono\',monospace;">58.7%</div>
            </div>
            <div style="background:white;border-radius:8px;padding:8px 10px;border:1px solid #dbeafe;">
                <div style="font-size:10px;color:#8a8784;font-family:\'IBM Plex Mono\',monospace;">COVERAGE</div>
                <div style="font-size:18px;font-weight:600;color:#1d4ed8;font-family:\'IBM Plex Mono\',monospace;">73.8%</div>
            </div>
            <div style="background:white;border-radius:8px;padding:8px 10px;border:1px solid #dbeafe;">
                <div style="font-size:10px;color:#8a8784;font-family:\'IBM Plex Mono\',monospace;">TWEETS</div>
                <div style="font-size:18px;font-weight:600;color:#1d4ed8;font-family:\'IBM Plex Mono\',monospace;">14.6K</div>
            </div>
        </div>
    </div>
    ''', unsafe_allow_html=True)

    examples = [
        ("✈️ Analyse tweet",    "My bag was completely destroyed and the staff refused to help me"),
        ("😠 Complex tweet",    "I love the food but the seat was very cramped and uncomfortable"),
        ("📊 Model accuracy?",  "How accurate is your model?"),
        ("😡 Most negative?",   "What is the most negative aspect?"),
        ("❓ What is ABSA?",    "What is ABSA?"),
        ("📋 Show real tweet",  "Show me a real tweet"),
    ]


    # Dataset status
    if df_tweets is not None:
        ds_html = f'<div style="margin:4px 20px 0;background:#f0fdf4;border:1px solid #bbf7d0;border-radius:8px;padding:10px 12px;"><div style="font-size:10px;font-weight:600;text-transform:uppercase;letter-spacing:1px;color:#16a34a;margin-bottom:4px;font-family:monospace;">DATASET LOADED</div><div style="font-size:12px;color:#15803d;font-family:monospace;">{len(df_tweets):,} tweets</div></div>'
    else:
        ds_html = '<div style="margin:4px 20px 0;background:#fef2f2;border:1px solid #fecaca;border-radius:8px;padding:10px 12px;"><div style="font-size:10px;font-weight:600;text-transform:uppercase;letter-spacing:1px;color:#dc2626;margin-bottom:4px;font-family:monospace;">NO DATASET</div><div style="font-size:11px;color:#b91c1c;font-family:monospace;">Mount Drive + Tweets.csv</div></div>'
    st.markdown(ds_html, unsafe_allow_html=True)

    st.markdown("""
    <div style="padding:16px 20px;margin-top:8px;border-top:1px solid #eeecea;">
        <div style="font-size:11px;color:#8a8784;text-align:center;
                    font-family:'IBM Plex Mono',monospace;line-height:1.9;">
            Charles Darwin University<br>
            NLP · PRT597 · May 2026<br>
            Cardiff Twitter-RoBERTa<br>
            + spaCy en_core_web_sm
        </div>
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# MAIN AREA
# ══════════════════════════════════════════════════════════════════════════════
chat_key   = "airline_chat"
accentclr  = "#1d4ed8"
student    = "Group Project · PRT597 · CDU"
domain_lbl = "Airline Tweets"
domain_ico = "✈️"
acc_val    = "74.0%"
data_val   = "14,640 tweets"

# Header bar
st.markdown(f"""
<div style="background:white;border-bottom:1px solid #eeecea;padding:16px 28px;
            display:flex;align-items:center;gap:14px;">
    <div style="width:44px;height:44px;background:{accentclr}18;border:1px solid {accentclr}30;
                border-radius:10px;display:flex;align-items:center;justify-content:center;
                font-size:22px;">{domain_ico}</div>
    <div style="flex:1;">
        <div style="font-family:'Lora',serif;font-size:18px;font-weight:600;color:#1a1916;">
            {domain_lbl} · ABSA Expert Chatbot
        </div>
        <div style="font-size:12px;color:#8a8784;font-family:'IBM Plex Mono',monospace;">
            Group ABSA Chatbot · spaCy + Cardiff Twitter-RoBERTa
        </div>
    </div>
    <div style="display:flex;gap:20px;align-items:center;">
        <div style="text-align:center;">
            <div style="font-family:'IBM Plex Mono',monospace;font-size:20px;
                        font-weight:600;color:{accentclr};">{acc_val}</div>
            <div style="font-size:10px;color:#8a8784;text-transform:uppercase;
                        letter-spacing:1px;font-family:'IBM Plex Mono',monospace;">Accuracy</div>
        </div>
        <div style="text-align:center;">
            <div style="font-family:'IBM Plex Mono',monospace;font-size:20px;
                        font-weight:600;color:{accentclr};">6</div>
            <div style="font-size:10px;color:#8a8784;text-transform:uppercase;
                        letter-spacing:1px;font-family:'IBM Plex Mono',monospace;">Aspects</div>
        </div>
        <div style="text-align:center;">
            <div style="font-family:'IBM Plex Mono',monospace;font-size:20px;
                        font-weight:600;color:{accentclr};">{"14.6K"}</div>
            <div style="font-size:10px;color:#8a8784;text-transform:uppercase;
                        letter-spacing:1px;font-family:'IBM Plex Mono',monospace;">
                {"Tweets"}</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Init chat
if chat_key not in st.session_state:
    opening = ("Hello! ✈️ I\'m the **Airline Tweet ABSA Expert Chatbot**.\n\n"
               "Paste any airline tweet and I will detect the **aspect** and **sentiment** "
               "using spaCy noun phrase extraction and Cardiff Twitter-RoBERTa.\n\n"
               "Or ask me about the model results, evaluation metrics, or methodology.")
    st.session_state[chat_key] = [{"role":"assistant","content":opening,"type":"text"}]

# Chat area — render ALL messages as one single HTML block
def build_chat_html(messages):
    html_parts = ['<div style="padding:18px 28px;font-family:IBM Plex Sans,sans-serif;">']
    for msg in messages:
        if msg['role'] == 'user':
            html_parts.append(render_user(msg['content']))
        else:
            mt = msg.get('type','text')
            if mt == 'result' and isinstance(msg['content'], tuple):
                text, aspects, label, score = msg['content']
                html_parts.append(render_result(text, aspects, label, score))
            elif mt == 'info':
                html_parts.append(render_info(msg['content']))
            else:
                html_parts.append(render_bot(msg['content'].replace('\n','<br>')))
    html_parts.append('</div>')
    return ''.join(html_parts)

chat_html = build_chat_html(st.session_state[chat_key])
st.markdown(chat_html, unsafe_allow_html=True)

# Handle quick button
if 'quick_input' in st.session_state:
    ui = st.session_state.pop('quick_input')
    st.session_state[chat_key].append({"role":"user","content":ui,"type":"text"})
    with st.spinner("Analysing..."):
        resp, rtype = get_airline_response(ui)
    if rtype == 'result':
        text, aspects, label, score = resp
        st.session_state[chat_key].append({"role":"assistant","content":(text,aspects,label,score),"type":"result"})
    else:
        st.session_state[chat_key].append({"role":"assistant","content":resp,"type":rtype})
    st.rerun()

# Chat input
ph = "Paste an airline tweet or ask a question..."
if ui := st.chat_input(ph):
    st.session_state[chat_key].append({"role":"user","content":ui,"type":"text"})
    with st.spinner("Analysing..."):
        resp, rtype = get_airline_response(ui)
    if rtype == 'result':
        text, aspects, label, score = resp
        st.session_state[chat_key].append({"role":"assistant","content":(text,aspects,label,score),"type":"result"})
    else:
        st.session_state[chat_key].append({"role":"assistant","content":resp,"type":rtype})
    st.rerun()
