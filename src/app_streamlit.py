import streamlit as st
import joblib
from preprocess import clean_text
import time
import pandas as pd
from datetime import datetime

st.set_page_config(
    page_title="AI Spam Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: bold;
        padding: 0.75rem 2rem;
        border-radius: 10px;
        border: none;
        font-size: 1.1rem;
        transition: transform 0.2s;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(0,0,0,0.2);
    }
    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .spam-alert {
        background: linear-gradient(135deg, #ff6b6b 0%, #ee5a6f 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        font-size: 1.5rem;
        font-weight: bold;
        text-align: center;
        animation: pulse 2s infinite;
    }
    .ham-alert {
        background: linear-gradient(135deg, #51cf66 0%, #37b24d 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        font-size: 1.5rem;
        font-weight: bold;
        text-align: center;
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.8; }
    }
    .example-chip {
        display: inline-block;
        padding: 0.5rem 1rem;
        margin: 0.25rem;
        background: #e9ecef;
        border-radius: 20px;
        cursor: pointer;
        transition: all 0.3s;
    }
    .example-chip:hover {
        background: #667eea;
        color: white;
        transform: scale(1.05);
    }
    </style>
""", unsafe_allow_html=True)

# Load the trained model
@st.cache_resource
def load_pipeline():
    try:
        return joblib.load("models/svm_spam_pipeline.joblib")
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

pipeline = load_pipeline()

if 'history' not in st.session_state:
    st.session_state.history = []

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/000000/security-shield-green.png", width=80)
    st.title("🛡️ Spam Shield")
    st.markdown("---")
    
    st.subheader("📊 Statistics")
    total_checks = len(st.session_state.history)
    spam_count = sum(1 for h in st.session_state.history if h['prediction'] == 'SPAM')
    ham_count = total_checks - spam_count
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total Scans", total_checks)
        st.metric("🚨 Spam", spam_count)
    with col2:
        st.metric("✅ Safe", ham_count)
        if total_checks > 0:
            spam_rate = (spam_count / total_checks) * 100
            st.metric("Spam Rate", f"{spam_rate:.1f}%")
    
    st.markdown("---")
    st.subheader("ℹ️ About")
    st.info("""
    This AI-powered classifier uses advanced 
    Support Vector Machine (SVM) algorithms to 
    detect spam messages with high accuracy.
    
    **Features:**
    - Real-time detection
    - Confidence scoring
    - Analysis history
    - Example messages
    """)
    
    if st.button("🗑️ Clear History"):
        st.session_state.history = []
        st.rerun()

st.title("🛡️ AI-Powered Spam Detection System")
st.markdown("""
<p style='font-size: 1.2rem; color: #666;'>
    Protect yourself from spam, phishing, and malicious messages with our advanced ML classifier.
</p>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🔍 Classify Message", "📚 Example Messages", "📜 History"])

with tab1:
    st.markdown("### Enter Your Message")
    
    message = st.text_area(
        "Paste or type the message you want to analyze",
        height=200,
        placeholder="Example: Congratulations! You've won $1,000,000! Click here to claim your prize now!",
        help="Enter any email or SMS message to check if it's spam"
    )
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        predict_button = st.button("🔍 Analyze Message", width="stretch")
    
    if predict_button:
        if message.strip() == "":
            st.warning("⚠️ Please enter a message to classify.")

        elif pipeline is None:
            st.error("❌ Model not loaded. Please check your model file.")

        else:
            with st.spinner("🔄 Analyzing message..."):
    
                progress_bar = st.progress(0)
                for i in range(100):
                    time.sleep(0.01)
                    progress_bar.progress(i + 1)
                
                cleaned = clean_text(message)
                prediction = pipeline.predict([cleaned])[0]
                
            
                try:
                    proba = pipeline.predict_proba([cleaned])[0]
                    confidence = max(proba) * 100
                except:
                    confidence = None
                
    
                st.markdown("---")
                if prediction == 1:
                    st.markdown("""
                        <div class='spam-alert'>
                            🚨 SPAM DETECTED 🚨
                        </div>
                    """, unsafe_allow_html=True)
                    
                    st.error("""
                    **⚠️ Warning:** This message has been classified as SPAM.
                    
                    **Recommended Actions:**
                    - Do not click any links
                    - Do not reply to this message
                    - Delete or report as spam
                    - Do not share personal information
                    """)
                    pred_label = "SPAM"
                else:
                    st.markdown("""
                        <div class='ham-alert'>
                            ✅ SAFE MESSAGE
                        </div>
                    """, unsafe_allow_html=True)
                    
                    st.success("""
                    **✅ This message appears to be legitimate (HAM).**
                    
                    However, always exercise caution with:
                    - Unknown senders
                    - Requests for personal information
                    - Suspicious links or attachments
                    """)
                    pred_label = "HAM"
                
                if confidence:
                    st.markdown("### 📊 Confidence Score")
                    st.progress(confidence / 100)
                    st.write(f"**{confidence:.2f}%** confident in this classification")
                
                # Add to history
                st.session_state.history.insert(0, {
                    'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    'message': message[:100] + "..." if len(message) > 100 else message,
                    'prediction': pred_label,
                    'confidence': f"{confidence:.2f}%" if confidence else "N/A"
                })
                
                # Keep only last 20 entries
                st.session_state.history = st.session_state.history[:20]

with tab2:
    st.markdown("### 📚 Try These Example Messages")
    st.write("Click on any example to test the classifier:")
    
    examples = {
        "🎁 Prize Winner": "URGENT! You've been selected as our lucky winner! Claim your $5000 prize NOW by clicking here: bit.ly/claim123. Limited time offer!",
        "💳 Account Alert": "Your bank account has been compromised. Click here immediately to secure your account: secure-bank-login.com",
        "💊 Medication Offer": "Buy generic Viagra and Cialis at 90% discount! No prescription needed. Free shipping worldwide. Order now!",
        "📧 Work Email": "Hi, this is a reminder about tomorrow's team meeting at 2 PM. Please review the attached agenda. Thanks!",
        "📱 Friend Message": "Hey! Want to grab coffee this weekend? Let me know when you're free.",
        "🏦 Bank Notice": "Your monthly statement is ready. Login to your account to view your recent transactions and balance."
    }
    
    cols = st.columns(2)
    for idx, (title, example) in enumerate(examples.items()):
        with cols[idx % 2]:
            if st.button(title, key=f"example_{idx}", width="stretch"):
                st.session_state.example_message = example
                st.rerun()
    
    if 'example_message' in st.session_state:
        st.markdown("---")
        st.markdown("### Selected Example:")
        st.info(st.session_state.example_message)
        
        if st.button("🔍 Analyze This Example", width="stretch"):
            message = st.session_state.example_message
            
            with st.spinner("🔄 Analyzing message..."):
                cleaned = clean_text(message)
                prediction = pipeline.predict([cleaned])[0]
                
                try:
                    proba = pipeline.predict_proba([cleaned])[0]
                    confidence = max(proba) * 100
                except:
                    confidence = None
                
                st.markdown("---")
                if prediction == 1:
                    st.markdown("""
                        <div class='spam-alert'>
                            🚨 SPAM DETECTED 🚨
                        </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                        <div class='ham-alert'>
                            ✅ SAFE MESSAGE
                        </div>
                    """, unsafe_allow_html=True)
                
                if confidence:
                    st.progress(confidence / 100)
                    st.write(f"**{confidence:.2f}%** confidence")

with tab3:
    st.markdown("### 📜 Classification History")
    
    if not st.session_state.history:
        st.info("No classification history yet. Start by analyzing some messages!")
    else:
        df = pd.DataFrame(st.session_state.history)
        
        def highlight_spam(row):
            if row['prediction'] == 'SPAM':
                return ['background-color: #ffe0e0'] * len(row)
            return ['background-color: #e0ffe0'] * len(row)
        
        styled_df = df.style.apply(highlight_spam, axis=1)
        st.dataframe(styled_df, width="stretch", height=400)
        
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Download History (CSV)",
            data=csv,
            file_name=f"spam_classification_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #666; padding: 2rem;'>
        <p>🛡️ <strong>Spam Shield</strong> - Protecting you from malicious messages</p>
        <p style='font-size: 0.9rem;'>Powered by Machine Learning | Built with Streamlit</p>
    </div>
""", unsafe_allow_html=True)