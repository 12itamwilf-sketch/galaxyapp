import streamlit as st
from fastai.vision.all import *
import pathlib
import PIL.Image

# 1. הגדרות דף
st.set_page_config(page_title="Galaxy Morphological Classifier", page_icon="🌌")
st.title("🌌 Galaxy Morphological Classifier")
st.markdown("---")

# 2. טעינת המודל (Caching לביצועים מהירים)
# וודא שהשם כאן זהה בדיוק לשם הקובץ שאתה מעלה ל-Hugging Face
MODEL_FILE = "fastai_classification_model_galaxies_dan_v4.7.pkl"

@st.cache_resource
def load_model():
    return load_learner(MODEL_FILE)

try:
    learn = load_model()
    st.sidebar.success("המודל נטען בהצלחה!")
except Exception as e:
    st.error(f"שגיאה בטעינת המודל: {e}")
    st.stop()

# 3. לשוניות למשתמש
tab1, tab2 = st.tabs(["📁 העלאת קובץ", "📷 מצלמה"])

img_to_process = None

with tab1:
    uploaded_file = st.file_uploader("בחר תמונה מהמחשב...", type=['png', 'jpg', 'jpeg'])
    if uploaded_file:
        img_to_process = uploaded_file

with tab2:
    camera_file = st.camera_input("צלם את הגלקסיה שלך...")
    if camera_file:
        img_to_process = camera_file

# 4. עיבוד התמונה והצגת תוצאות
if img_to_process is not None:
    # הצגת התמונה שנבחרה
    img = PILImage.create(img_to_process)
    st.image(img_to_process, caption="הגלקסיה שנבדקה", use_column_width=True)
    
    # חיזוי
    with st.spinner('מנתח את המבנה הגלקטי...'):
        pred, pred_idx, probs = learn.predict(img)
    
    # הצגת תוצאה
    st.markdown("---")
    st.subheader(f"הסיווג הוא: :green[{pred}]")
    st.progress(float(probs[pred_idx]))
    st.write(f"רמת ביטחון: **{probs[pred_idx]*100:.2f}%**")
    
    # פירוט לכל הקטגוריות
    with st.expander("ראה פירוט הסתברויות"):
        for i, label in enumerate(learn.dls.vocab):
            st.write(f"{label}: {probs[i]*100:.2f}%")