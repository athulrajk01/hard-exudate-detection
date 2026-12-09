import streamlit as st
import torch
import numpy as np
import cv2
import time
import os
import sys
import base64
from torchvision import transforms
from streamlit_image_comparison import image_comparison

# Fix the import path
sys.path.append('src')
from model import build_model

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="RetinaAI Dashboard", layout="wide", initial_sidebar_state="collapsed")

# --- INITIALIZE SESSION STATE FOR NAVIGATION ---
if "page" not in st.session_state:
    st.session_state.page = "Home"

# --- ROBUST IMAGE LOADER ---
def get_base64_image(image_path):
    if os.path.exists(image_path):
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode()
    return ""

img_b64 = get_base64_image("retina_bg.jpg")
if not img_b64:
    img_b64 = get_base64_image("retina_bg.jpeg")

if img_b64:
    img_src = f"data:image/jpeg;base64,{img_b64}"
else:
    img_src = "https://upload.wikimedia.org/wikipedia/commons/thumb/1/1e/Fundus_photograph_of_normal_left_eye.jpg/800px-Fundus_photograph_of_normal_left_eye.jpg"

# --- EXTENSIVE CUSTOM CSS FOR PREMIUM MEDICAL UI ---
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700;800&display=swap');

@keyframes pulse {
    0% { transform: scale(1); opacity: 1; box-shadow: 0 0 10px #FFF; }
    50% { transform: scale(1.1); opacity: 0.7; box-shadow: 0 0 25px #00A8FF; }
    100% { transform: scale(1); opacity: 1; box-shadow: 0 0 10px #FFF; }
}

html, body, [class*="css"] {
    font-family: 'Outfit', sans-serif;
}
.stApp {
    background: linear-gradient(135deg, #050B14 0%, #0A192F 100%);
    color: #E2E8F0;
}

/* --- FORCE SIZES FOR HERO TEXT --- */
.hero-title {
    font-size: 5rem !important;
    line-height: 1.1 !important;
    font-weight: 800 !important;
    color: #FFFFFF !important;
    margin-bottom: 10px;
}
.hero-title span {
    font-size: 5rem !important;
    line-height: 1.1 !important;
    font-weight: 800 !important;
    color: #00A8FF !important;
}
.hero-subtitle {
    font-size: 1.8rem !important;
    font-weight: 400 !important;
    color: #94A3B8 !important;
    margin-top: 0;
    margin-bottom: 20px;
}
.hero-text {
    font-size: 1.2rem !important;
    color: #94A3B8 !important;
    line-height: 1.6;
    max-width: 500px;
}

p, span, label {
    color: #94A3B8 !important;
    font-size: 1.05rem;
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* --- BIGGER, ATTRACTIVE BUBBLE BUTTONS --- */
div.stButton > button {
    background-color: transparent;
    border: 2px solid transparent;
    color: #94A3B8;
    font-weight: 700;
    font-size: 1.5rem !important;
    font-family: 'Outfit', sans-serif !important;
    letter-spacing: 0.5px;
    border-radius: 50px;
    padding: 12px 20px;
    transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
    width: 100%;
}
div.stButton > button:hover {
    color: #FFFFFF !important;
    background-color: rgba(0, 168, 255, 0.15);
    border: 2px solid #00A8FF;
    box-shadow: 0 0 15px rgba(0, 168, 255, 0.4);
    transform: translateY(-3px);
}
div.stButton > button:active {
    transform: translateY(1px);
}

/* --- CARDS & LAYOUT --- */
.custom-card {
    background: #0D1B2A;
    border: 1px solid #1E3A5F;
    border-radius: 12px;
    padding: 25px;
    box-shadow: 0 8px 16px rgba(0,0,0,0.3);
    height: 100%;
}
.custom-card h3 { margin-top: 0; font-size: 1.3rem; display: flex; align-items: center; gap: 10px; color: #00A8FF !important;}
.card-subtitle { font-size: 0.95rem; color: #64748B !important; margin-bottom: 15px; }
[data-testid="stFileUploadDropzone"] {
    background: rgba(0, 168, 255, 0.05);
    border: 2px dashed #1E3A5F;
    border-radius: 10px;
    padding: 30px;
    text-align: center;
    transition: all 0.3s ease;
}
[data-testid="stFileUploadDropzone"]:hover {
    border-color: #00A8FF;
    background: rgba(0, 168, 255, 0.1);
}
[data-testid="stFileUploadDropzone"] div { color: #E2E8F0 !important; }
[data-testid="stFileUploadDropzone"] button { background: #00A8FF !important; color: white !important; border: none !important; }

.status-box {
    padding: 15px;
    border-radius: 8px;
    font-weight: 600;
    text-align: center;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
    font-size: 1.2rem;
}
.status-urgent { background: #2D1A22; color: #FF6B6B !important; border: 1px solid #FF6B6B; }
.status-normal { background: #122A24; color: #4ADE80 !important; border: 1px solid #4ADE80; }

.metric-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 12px 0;
    border-bottom: 1px solid #1E3A5F;
}
.metric-row:last-child { border-bottom: none; }
.metric-label { color: #94A3B8; font-size: 1rem; }
.metric-value { color: #FFFFFF; font-weight: 700; font-size: 1.2rem; }
.metric-value.highlight { color: #00A8FF; font-size: 1.6rem; }

.feature-bar {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 15px;
    margin-top: 40px;
}
.feature-item {
    background: #0D1B2A;
    border: 1px solid #1E3A5F;
    padding: 15px;
    border-radius: 8px;
    display: flex;
    align-items: center;
    gap: 15px;
}
.feature-icon {
    font-size: 1.5rem;
    background: rgba(0, 168, 255, 0.1);
    padding: 10px;
    border-radius: 8px;
    color: #00A8FF;
}
.feature-text h4 { margin: 0; font-size: 1rem; color: #FFFFFF !important; }
.feature-text p { margin: 0; font-size: 0.85rem; color: #64748B !important; }
</style>
""", unsafe_allow_html=True)

# --- WORKING NAVBAR ---
col_logo, col_btn1, col_btn2, col_btn3, col_btn4 = st.columns([1.5, 1, 1, 1, 1])

with col_logo:
    st.markdown('<div style="margin:0; color:white; padding-top:10px; font-weight:800; font-size: 2.5rem;">👁️ Retina<span style="color:#00A8FF;">AI</span></div>', unsafe_allow_html=True)

with col_btn1:
    if st.button("🏠 Home", use_container_width=True):
        st.session_state.page = "Home"
        st.rerun()
with col_btn2:
    if st.button("🖼️ Analyse", use_container_width=True):
        st.session_state.page = "Home"
        st.rerun()
with col_btn3:
    if st.button("ℹ️ About", use_container_width=True):
        st.session_state.page = "About"
        st.rerun()
with col_btn4:
    if st.button("📚 Dataset", use_container_width=True):
        st.session_state.page = "Dataset"
        st.rerun()

st.markdown("<hr style='border-color: #1E3A5F; margin-top: 5px; margin-bottom: 30px;'>", unsafe_allow_html=True)

# --- MODEL LOADING & PREDICTION ---
@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model()
    model_path = "outputs/checkpoints/best_model.pth"
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)
        return model, device
    return None, None

model, device = load_model()

def predict_full_image(model, img_rgb, device):
    h, w, _ = img_rgb.shape
    patch_size = 512
    final_mask = np.zeros((h, w), dtype=np.float32)
    final_uncertainty = np.zeros((h, w), dtype=np.float32)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    for y in range(0, h, patch_size):
        for x in range(0, w, patch_size):
            patch = img_rgb[y:y+patch_size, x:x+patch_size]
            if patch.shape[0] < patch_size or patch.shape[1] < patch_size:
                patch = cv2.resize(patch, (patch_size, patch_size))
                is_padded = True
            else:
                is_padded = False
            img_tensor = transform(patch).unsqueeze(0).to(device)
            model.train() 
            preds = []
            with torch.no_grad():
                for _ in range(10): 
                    probs = torch.sigmoid(model(img_tensor))
                    preds.append(probs.cpu().numpy()[0, 0])
            preds = np.array(preds)
            mean_pred = np.mean(preds, axis=0)
            uncertainty = np.var(preds, axis=0)
            if is_padded:
                new_h, new_w = min(patch_size, h - y), min(patch_size, w - x)
                mean_pred = cv2.resize(mean_pred, (new_w, new_h))
                uncertainty = cv2.resize(uncertainty, (new_w, new_h))
            final_mask[y:y+mean_pred.shape[0], x:x+mean_pred.shape[1]] = mean_pred
            final_uncertainty[y:y+uncertainty.shape[0], x:x+uncertainty.shape[1]] = uncertainty
    return final_mask, final_uncertainty


# --- PAGE ROUTING ---

if st.session_state.page == "Home":
    st.markdown(f"""
<div style="display: flex; align-items: center; justify-content: space-between; padding: 20px 0; flex-wrap: wrap;">
<div style="flex: 1; min-width: 300px; padding-right: 40px;">
<div class="hero-title">Hard Exudate<br><span>Detection</span></div>
<div class="hero-subtitle">in Retinal Fundus Images using<br>Supervised Deep Learning</div>
<div class="hero-text">An AI-powered system for automatic detection of hard exudates in retinal fundus images, aiding in early diagnosis and management of diabetic retinopathy.</div>
</div>

<div style="flex: 1; min-width: 350px; display: flex; justify-content: center;">
<div style="position: relative; width: 400px; height: 350px;">
<div style="position: absolute; top: 10px; left: 0; width: 320px; height: 320px; border-radius: 50%; border: 2px dashed rgba(0,168,255,0.4); box-shadow: 0 0 20px rgba(0,168,255,0.1);"></div>
<div style="position: absolute; top: 0; left: -10px; width: 340px; height: 340px; border-radius: 50%; border: 1px solid rgba(0,168,255,0.2);"></div>
<div style="position: absolute; top: 20px; left: 10px; width: 300px; height: 300px; border-radius: 50%; border: 3px solid #00A8FF; box-shadow: 0 0 40px rgba(0,168,255,0.8), inset 0 0 20px rgba(0,168,255,0.5); overflow: hidden; z-index: 1;">
<img src="{img_src}" style="width: 100%; height: 100%; object-fit: cover;">
<div style="position: absolute; top: 55%; left: 45%; width: 40px; height: 40px; border: 2px dashed #FFF; box-shadow: 0 0 20px #FFF; animation: pulse 2s infinite;"></div>
</div>
<div style="position: absolute; top: 170px; left: 310px; width: 60px; height: 3px; background: #00A8FF; box-shadow: 0 0 10px #00A8FF; z-index: 1;"></div>
<div style="position: absolute; top: 40px; right: -30px; width: 160px; height: 160px; border-radius: 12px; border: 2px solid #00A8FF; background: #000; box-shadow: 0 0 30px rgba(0,168,255,0.8), inset 0 0 15px rgba(0,168,255,0.3); z-index: 2; overflow: hidden;">
<img src="{img_src}" style="width: 400%; height: 400%; object-fit: cover; object-position: 45% 55%;">
<div style="position: absolute; top: 30px; left: 20px; width: 25px; height: 25px; border: 1px dashed #FFF; box-shadow: 0 0 10px #FFF;"></div>
<div style="position: absolute; top: 70px; left: 50px; width: 35px; height: 35px; border: 1px dashed #FFF; box-shadow: 0 0 10px #FFF;"></div>
<div style="position: absolute; bottom: 0; left: 0; right: 0; background: rgba(13, 27, 42, 0.85); backdrop-filter: blur(5px); padding: 10px; text-align: center; color: #FFF; font-size: 0.9rem; font-weight: bold; border-top: 2px solid #00A8FF; text-shadow: 0 0 10px #00A8FF;">
Hard Exudate<br>(Detected)
</div>
</div>
</div>
</div>
</div>
""", unsafe_allow_html=True)

    st.markdown("<hr style='border-color: #1E3A5F; margin: 20px 0;'>", unsafe_allow_html=True)

    col_upload, col_input, col_result = st.columns([1, 1, 1.2], gap="large")

    with col_upload:
        st.markdown('<div class="custom-card">', unsafe_allow_html=True)
        st.markdown('<h3>📤 Upload Image</h3>', unsafe_allow_html=True)
        st.markdown('<div class="card-subtitle">Upload a retinal image to detect hard exudates.</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader("Drag & Drop your image here", type=["jpg", "png", "jpeg"], label_visibility="collapsed")
        st.markdown("<br>", unsafe_allow_html=True)
        threshold = st.slider("Detection Sensitivity", 0.1, 0.9, 0.5, help="Lower threshold catches faint exudates.")
        glucose_level = st.slider("Patient Fasting Glucose (mg/dL)", 70, 300, 100, help="Normal fasting glucose is usually below 100 mg/dL.")
        compare_mode = st.toggle("Before/After Slider Mode", value=False)
        st.markdown('</div>', unsafe_allow_html=True)

    if uploaded_file is not None and model is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        with st.spinner('Analyzing image...'):
            start_time = time.time()
            mean_pred, uncertainty = predict_full_image(model, img_rgb, device)
            inference_time = time.time() - start_time
            
            mask_binary = (mean_pred > threshold).astype(np.float32)
            lesion_percentage = (np.sum(mask_binary) / (img_rgb.shape[0] * img_rgb.shape[1])) * 100
            pred_pixels = mean_pred[mask_binary == 1]
            confidence = (np.mean(pred_pixels) * 100) if len(pred_pixels) > 0 else 100.0

        with col_input:
            st.markdown('<div class="custom-card">', unsafe_allow_html=True)
            st.markdown('<h3>🖼️ Input Image</h3>', unsafe_allow_html=True)
            if compare_mode:
                mask_colored = np.zeros_like(img_rgb)
                mask_colored[mask_binary == 1] = [255, 0, 0]
                blended_img = cv2.addWeighted(img_rgb, 0.6, mask_colored, 0.4, 0)
                image_comparison(img1=img_rgb, img2=blended_img, label1="Original", label2="Detected", width=350, in_memory=True)
            else:
                st.image(img_rgb, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with col_result:
            st.markdown('<div class="custom-card">', unsafe_allow_html=True)
            st.markdown('<h3>📊 Detection Result</h3>', unsafe_allow_html=True)
            
            if lesion_percentage > 2.0 and glucose_level > 140:
                st.markdown('<div class="status-box status-urgent">🚨 URGENT: Severe DR likely (High Glucose + Exudates)</div>', unsafe_allow_html=True)
                severity = "Severe (Diabetic)"
                recommendation = "Immediate ophthalmologist referral required."
            elif lesion_percentage > 2.0 and glucose_level <= 140:
                st.markdown('<div class="status-box status-urgent" style="background:#2D261A; color:#FCD34D !important; border-color:#F59E0B;">⚠️ MODERATE: Exudates present. Check for other causes.</div>', unsafe_allow_html=True)
                severity = "Moderate (Non-Diabetic)"
                recommendation = "Consider Hypertensive Retinopathy or RVO."
            elif lesion_percentage > 0.05 and glucose_level > 140:
                st.markdown('<div class="status-box status-urgent" style="background:#2D261A; color:#FCD34D !important; border-color:#F59E0B;">⚠️ MILD: Early DR suspected based on glucose.</div>', unsafe_allow_html=True)
                severity = "Mild (Diabetic)"
                recommendation = "Monitor glucose and repeat scan in 3 months."
            elif lesion_percentage > 0.05 and glucose_level <= 140:
                st.markdown('<div class="status-box status-normal">✅ Low Risk: Minor exudates, normal glucose.</div>', unsafe_allow_html=True)
                severity = "Mild (Non-Diabetic)"
                recommendation = "Routine follow-up."
            else:
                st.markdown('<div class="status-box status-normal">✅ NORMAL: No exudates detected.</div>', unsafe_allow_html=True)
                severity = "Normal"
                recommendation = "Healthy retina."
                
            st.markdown(f'''
            <div class="metric-row">
            <span class="metric-label">Prediction Confidence</span>
            <span class="metric-value highlight">{confidence:.1f}%</span>
            </div>
            <div class="metric-row">
            <span class="metric-label">Hard Exudate Area</span>
            <span class="metric-value">{lesion_percentage:.2f}%</span>
            </div>
            <div class="metric-row">
            <span class="metric-label">Patient Glucose</span>
            <span class="metric-value">{glucose_level} mg/dL</span>
            </div>
            <div class="metric-row">
            <span class="metric-label">Clinical Assessment</span>
            <span class="metric-value">{severity}</span>
            </div>
            <div class="metric-row">
            <span class="metric-label">Recommendation</span>
            <span class="metric-value" style="color:#00A8FF !important;">{recommendation}</span>
            </div>
            ''', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="custom-card">', unsafe_allow_html=True)
        st.markdown('<h3>🧠 Model Uncertainty Heatmap</h3>', unsafe_allow_html=True)
        st.markdown('<div class="card-subtitle">Blue indicates high confidence. Red/Yellow indicates areas requiring human review.</div>', unsafe_allow_html=True)
        heatmap = cv2.applyColorMap((uncertainty * 255 * 5).astype(np.uint8), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(img_bgr, 0.6, cv2.cvtColor(heatmap, cv2.COLOR_RGB2BGR), 0.4, 0)
        st.image(overlay, use_container_width=True, channels="BGR")
        st.markdown('</div>', unsafe_allow_html=True)

    else:
        with col_input:
            st.markdown('<div class="custom-card" style="display:flex; justify-content:center; align-items:center; min-height:300px;">', unsafe_allow_html=True)
            st.markdown('<p style="color:#64748B;">Input image will appear here.</p>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
        with col_result:
            st.markdown('<div class="custom-card" style="display:flex; justify-content:center; align-items:center; min-height:300px;">', unsafe_allow_html=True)
            st.markdown('<p style="color:#64748B;">Detection result will appear here.</p>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("""
<div class="feature-bar">
<div class="feature-item">
<div class="feature-icon">🎯</div>
<div class="feature-text">
<h4>Hard Exudate Detection</h4>
<p>Identifies and localizes lesions</p>
</div>
</div>
<div class="feature-item">
<div class="feature-icon">🧠</div>
<div class="feature-text">
<h4>Supervised Deep Learning</h4>
<p>Trained on annotated datasets</p>
</div>
</div>
<div class="feature-item">
<div class="feature-icon">👁️</div>
<div class="feature-text">
<h4>Diabetic Retinopathy</h4>
<p>Automated analysis of fundus</p>
</div>
</div>
<div class="feature-item">
<div class="feature-icon">📈</div>
<div class="feature-text">
<h4>Fast & Reliable Analysis</h4>
<p>Supports early decision-making</p>
</div>
</div>
</div>
""", unsafe_allow_html=True)

elif st.session_state.page == "About":
    st.markdown("<div style='font-size: 4rem !important; font-weight: 800; color: #00A8FF !important; margin-bottom: 20px;'>ℹ️ About RetinaAI</div>", unsafe_allow_html=True)
    
    st.markdown("""
<div class="custom-card" style="margin-top: 20px;">
<h3 style="color: #00A8FF !important;">🩺 Clinical Decision Support System</h3>
<p style="font-size: 1.15rem; line-height: 1.7;">
<strong>RetinaAI</strong> is an advanced Deep Learning system designed to assist ophthalmologists in the early detection of <strong>Hard Exudates</strong>, a critical biomarker for Diabetic Macular Edema (DME) and Diabetic Retinopathy (DR). By combining pixel-level image segmentation with patient clinical data, the system provides a comprehensive risk assessment for early clinical intervention.
</p>

<h3 style="margin-top: 30px; color: #00A8FF !important;">🧠 Model Architecture & Features</h3>
<ul style="font-size: 1.1rem; line-height: 1.8; color: #94A3B8;">
<li><strong>U-Net with EfficientNet-B0 Backbone:</strong> Specifically optimized for high-resolution 512x512 retinal patches to detect microscopic lesions.</li>
<li><strong>Monte Carlo Dropout:</strong> Runs 10-15 forward passes during inference to mathematically calculate prediction variance, generating an <strong>Uncertainty Heatmap</strong>. This highlights areas where the AI is unsure, prompting human review.</li>
<li><strong>Multimodal Clinical Fusion:</strong> Goes beyond image analysis by integrating the patient's Fasting Glucose level with the visual findings to differentiate between Diabetic and Non-Diabetic causes.</li>
<li><strong>Sliding Window Inference:</strong> Capable of processing full-sized retinal images of any resolution by seamlessly stitching together 512x512 patches.</li>
</ul>

<h3 style="margin-top: 30px; color: #00A8FF !important;">🎯 Clinical Impact</h3>
<p style="font-size: 1.15rem; line-height: 1.7;">
Diabetic Retinopathy is the leading cause of blindness in working-age adults. Early detection of Hard Exudates allows for timely intervention (such as laser therapy or anti-VEGF injections) before vision loss becomes permanent. RetinaAI serves as an automated, rapid screening tool for primary care clinics, reducing the workload on ophthalmologists.
</p>
</div>
""", unsafe_allow_html=True)

elif st.session_state.page == "Dataset":
    st.markdown("<div style='font-size: 4rem !important; font-weight: 800; color: #00A8FF !important; margin-bottom: 20px;'>📚 Dataset & Training Details</div>", unsafe_allow_html=True)
    
    st.markdown("""
<div class="custom-card" style="margin-top: 20px;">
<h3 style="color: #00A8FF !important;">📊 Dataset Overview</h3>
<p style="font-size: 1.15rem; line-height: 1.7;">
The model was trained and evaluated on a curated dataset of retinal fundus images annotated by medical experts.
</p>
<ul style="font-size: 1.1rem; line-height: 1.8; color: #94A3B8;">
<li><strong>Training Patches:</strong> 847 patches (680 positive)</li>
<li><strong>Validation Patches:</strong> 108 patches</li>
<li><strong>Test Patches:</strong> 499 patches</li>
</ul>

<h3 style="margin-top: 30px; color: #00A8FF !important;">⚙️ Preprocessing Pipeline</h3>
<ul style="font-size: 1.1rem; line-height: 1.8; color: #94A3B8;">
<li><strong>CLAHE:</strong> Contrast Limited Adaptive Histogram Equalization was applied to enhance the visibility of low-contrast exudates.</li>
<li><strong>Patchify:</strong> Images were sliced into 512x512 patches with a stride of 384 to preserve microscopic details without losing edge information.</li>
<li><strong>Augmentation:</strong> Horizontal/Vertical flips, rotations, and brightness/contrast adjustments were used to prevent overfitting.</li>
</ul>

<h3 style="margin-top: 30px; color: #00A8FF !important;">🏋️ Training Strategy</h3>
<ul style="font-size: 1.1rem; line-height: 1.8; color: #94A3B8;">
<li><strong>Custom Combined Loss:</strong> A weighted combination of Dice Loss, Focal Loss, and BCE Loss was used to handle the severe class imbalance (99% background vs. 1% exudates).</li>
<li><strong>Optimizer:</strong> AdamW with Cosine Annealing Warm Restarts for smooth convergence.</li>
</ul>
</div>
""", unsafe_allow_html=True)
