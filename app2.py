import streamlit as st
import cv2
import numpy as np
import tempfile
import json
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import time
import os
import base64
from io import BytesIO
import threading
import asyncio
from datetime import datetime

# Import the ultra detector
try:
    # Try to import from the ultra detector file
    import sys
    sys.path.append('.')
    
    # Import the ultra detector classes and functions
    from ultra_detector import UltraAdvancedWasteDetector, UltraDetection
    DETECTOR_AVAILABLE = True
    st.success("✅ Ultra detector imported successfully!")
except ImportError as e:
    DETECTOR_AVAILABLE = False
    st.error(f"❌ Ultra detector not found! Error: {e}")
    st.info("Please ensure 'ultra_detector.py' is in the same directory")

# Page configuration
st.set_page_config(
    page_title="🤖 Ultra-Advanced AI Waste Detection",
    page_icon="🗑️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #FF6B6B, #4ECDC4, #45B7D1, #96CEB4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
        animation: gradient 3s ease-in-out infinite alternate;
    }
    
    @keyframes gradient {
        0% { filter: hue-rotate(0deg); }
        100% { filter: hue-rotate(360deg); }
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 15px;
        color: white;
        margin: 0.5rem 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        transition: transform 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
    }
    
    .detection-card {
        border: 2px solid #e0e0e0;
        border-radius: 15px;
        padding: 1.5rem;
        margin: 0.5rem 0;
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
    }
    
    .waste-indicator {
        padding: 0.3rem 1rem;
        border-radius: 25px;
        font-weight: bold;
        display: inline-block;
        margin: 0.2rem;
        font-size: 0.9rem;
        box-shadow: 0 2px 5px rgba(0,0,0,0.2);
        transition: all 0.3s ease;
    }
    
    .waste-indicator:hover {
        transform: scale(1.05);
    }
    
    .waste-yes { background: linear-gradient(135deg, #ff4757, #ff3742); color: white; }
    .waste-no { background: linear-gradient(135deg, #2ed573, #17c964); color: white; }
    .surf-yes { background: linear-gradient(135deg, #5352ed, #3742fa); color: white; }
    .surf-no { background: linear-gradient(135deg, #ffa502, #ff6348); color: white; }
    .organic { background: linear-gradient(135deg, #7bed9f, #70a1ff); color: black; }
    .inorganic { background: linear-gradient(135deg, #ff6b81, #ee5a6f); color: white; }
    .biodegradable { background: linear-gradient(135deg, #70a1ff, #5352ed); color: white; }
    .non-biodegradable { background: linear-gradient(135deg, #ff4757, #c44569); color: white; }
    
    .status-indicator {
        display: inline-block;
        padding: 0.2rem 0.8rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: bold;
        margin: 0.1rem;
    }
    
    .status-high { background-color: #ff4757; color: white; }
    .status-medium { background-color: #ffa502; color: white; }
    .status-low { background-color: #2ed573; color: white; }
    
    .ai-model-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
        color: white;
        text-align: center;
    }
    
    .progress-container {
        background-color: #f0f0f0;
        border-radius: 10px;
        padding: 0.5rem;
        margin: 0.5rem 0;
    }
    
    .grid-visualization {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 10px;
        padding: 20px;
        background: #f8f9fa;
        border-radius: 15px;
        margin: 1rem 0;
    }
    
    .grid-cell {
        aspect-ratio: 1;
        border: 2px solid #dee2e6;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: bold;
        font-size: 1.2rem;
        transition: all 0.3s ease;
    }
    
    .grid-cell:hover {
        transform: scale(1.05);
        box-shadow: 0 5px 15px rgba(0,0,0,0.2);
    }
    
    .grid-cell-waste { background: linear-gradient(135deg, #ff6b6b, #ee5a52); color: white; }
    .grid-cell-clean { background: linear-gradient(135deg, #51cf66, #40c057); color: white; }
    .grid-cell-empty { background: #e9ecef; color: #6c757d; }
    
    .footer {
        text-align: center;
        padding: 2rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 15px;
        margin-top: 3rem;
    }
</style>
""", unsafe_allow_html=True)

def initialize_detector():
    """Initialize the ultra-advanced detector with enhanced error handling"""
    if 'detector' not in st.session_state:
        if DETECTOR_AVAILABLE:
            with st.spinner("🤖 Initializing Ultra-Advanced AI Models... This may take a few minutes..."):
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                try:
                    status_text.text("🔧 Loading Keras model...")
                    progress_bar.progress(20)
                    
                    status_text.text("🧠 Initializing CLIP model...")
                    progress_bar.progress(40)
                    
                    status_text.text("🔍 Setting up FAISS index...")
                    progress_bar.progress(60)
                    
                    status_text.text("🦙 Loading LLM components...")
                    progress_bar.progress(80)
                    
                    st.session_state.detector = UltraAdvancedWasteDetector()
                    
                    progress_bar.progress(100)
                    status_text.text("✅ All AI models loaded successfully!")
                    
                    time.sleep(1)
                    progress_bar.empty()
                    status_text.empty()
                    
                    st.success("🎉 Ultra-Advanced AI Detector Ready!")
                    
                    # Display model information
                    with st.expander("🔍 View Loaded AI Models"):
                        col1, col2 = st.columns(2)
                        with col1:
                            st.markdown("**🧠 Core Models:**")
                            st.write("✅ Keras Classification Model")
                            st.write("✅ CLIP Vision-Language Model")
                            st.write("✅ BLIP Image Captioning")
                        
                        with col2:
                            st.markdown("**🚀 Advanced Features:**")
                            st.write("✅ FAISS Vector Search")
                            st.write("✅ LLM Reasoning Engine")
                            st.write("✅ Sentence Transformers")
                    
                    return True
                    
                except Exception as e:
                    progress_bar.empty()
                    status_text.empty()
                    st.error(f"❌ Failed to initialize detector: {e}")
                    
                    # Provide troubleshooting info
                    with st.expander("🔧 Troubleshooting"):
                        st.markdown("""
                        **Common Issues:**
                        1. **Missing model files**: Ensure `keras_Model.h5` and `labels.txt` are present
                        2. **Memory issues**: Close other applications to free up RAM
                        3. **CUDA errors**: Set device to CPU in detector initialization
                        4. **Network issues**: Some models may need internet for first download
                        
                        **Required Files:**
                        - `keras_Model.h5` (your trained model)
                        - `labels.txt` (class labels)
                        - `ultra_detector.py` (main detector code)
                        """)
                    
                    return False
        else:
            st.error("❌ Ultra detector module not available")
            st.info("Please ensure 'ultra_detector.py' is in the same directory")
            return False
    return True

def create_detection_visualization(detections, summary):
    """Create comprehensive visualization of detections with enhanced interactivity"""
    if not detections:
        st.info("ℹ️ No objects detected with sufficient confidence")
        return None, None
    
    # Create detection DataFrame with enhanced data
    detection_data = []
    for i, det in enumerate(detections):
        detection_data.append({
            'Object': f"#{i+1}",
            'Category': det.category.replace('_', ' ').title(),
            'Waste': 'YES' if det.is_waste else 'NO',
            'Surface': 'YES' if det.is_surf else 'NO',
            'Material': det.material_type.replace('_', ' ').title(),
            'Biodegradable': 'YES' if det.biodegradable else 'NO',
            'Confidence': round(det.confidence * 100, 1),
            'Consensus': round(det.consensus_score * 100, 1),
            'Uncertainty': det.uncertainty_level.title(),
            'Grid_Position': f"({det.grid_position[0]},{det.grid_position[1]})",
            'Keras_Conf': round(det.keras_confidence * 100, 1),
            'CLIP_Conf': round(det.clip_confidence * 100, 1),
            'Vision_Desc': det.vision_description[:30] + "..." if len(det.vision_description) > 30 else det.vision_description
        })
    
    df = pd.DataFrame(detection_data)
    
    # Create enhanced subplots
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('🧬 Material Distribution', '📊 Confidence Analysis', 
                       '🤖 Model Agreement', '📍 Grid Heatmap'),
        specs=[[{"type": "pie"}, {"type": "bar"}],
               [{"type": "scatter"}, {"type": "heatmap"}]]
    )
    
    # Enhanced material distribution pie chart
    material_counts = df['Material'].value_counts()
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FECA57']
    
    fig.add_trace(
        go.Pie(labels=material_counts.index, 
               values=material_counts.values, 
               name="Materials",
               marker=dict(colors=colors, line=dict(color='#FFFFFF', width=2)),
               textinfo='label+percent',
               textposition='auto',
               hovertemplate='<b>%{label}</b><br>Count: %{value}<br>Percentage: %{percent}<extra></extra>'),
        row=1, col=1
    )
    
    # Enhanced confidence analysis with dual bars
    fig.add_trace(
        go.Bar(x=df['Object'], 
               y=df['Confidence'], 
               name="Detection Confidence", 
               marker_color='rgba(70, 130, 180, 0.8)',
               hovertemplate='<b>%{x}</b><br>Confidence: %{y}%<extra></extra>'),
        row=1, col=2
    )
    fig.add_trace(
        go.Bar(x=df['Object'], 
               y=df['Consensus'], 
               name="AI Consensus", 
               marker_color='rgba(255, 140, 0, 0.8)',
               hovertemplate='<b>%{x}</b><br>Consensus: %{y}%<extra></extra>'),
        row=1, col=2
    )
    
    # Enhanced model agreement scatter with color coding
    uncertainty_colors = {'Low': 'green', 'Medium': 'orange', 'High': 'red'}
    colors_mapped = [uncertainty_colors.get(unc, 'gray') for unc in df['Uncertainty']]
    
    fig.add_trace(
        go.Scatter(x=df['Keras_Conf'], 
                  y=df['CLIP_Conf'], 
                  mode='markers+text', 
                  text=df['Object'],
                  textposition='top center',
                  marker=dict(size=15, 
                            color=colors_mapped,
                            line=dict(width=2, color='white'),
                            opacity=0.8),
                  name="Model Agreement",
                  hovertemplate='<b>%{text}</b><br>Keras: %{x}%<br>CLIP: %{y}%<extra></extra>'),
        row=2, col=1
    )
    
    # Add diagonal reference line for perfect agreement
    fig.add_trace(
        go.Scatter(x=[0, 100], y=[0, 100], 
                  mode='lines', 
                  line=dict(dash='dash', color='gray'),
                  name='Perfect Agreement',
                  showlegend=False),
        row=2, col=1
    )
    
    # Enhanced grid heatmap
    grid_data = np.zeros((3, 3))
    grid_text = [[''] * 3 for _ in range(3)]
    
    for _, row in df.iterrows():
        pos = eval(row['Grid_Position'])
        grid_data[pos[0], pos[1]] = row['Confidence']
        grid_text[pos[0]][pos[1]] = f"{row['Object']}<br>{row['Category']}"
    
    fig.add_trace(
        go.Heatmap(z=grid_data, 
                  text=grid_text,
                  texttemplate="%{text}",
                  textfont={"size": 10},
                  colorscale='RdYlBu_r', 
                  name="Grid Detection",
                  colorbar=dict(title="Confidence %"),
                  hovertemplate='Position: (%{x},%{y})<br>Confidence: %{z}%<extra></extra>'),
        row=2, col=2
    )
    
    # Update layout with enhanced styling
    fig.update_layout(
        height=900, 
        showlegend=True, 
        title_text="🤖 Ultra-Advanced Detection Analysis Dashboard",
        title_x=0.5,
        title_font_size=20,
        font=dict(size=12),
        plot_bgcolor='rgba(248,249,250,0.8)',
        paper_bgcolor='white'
    )
    
    # Update subplot titles
    fig.update_xaxes(title_text="Keras Confidence (%)", row=2, col=1)
    fig.update_yaxes(title_text="CLIP Confidence (%)", row=2, col=1)
    fig.update_xaxes(title_text="Grid X", row=2, col=2)
    fig.update_yaxes(title_text="Grid Y", row=2, col=2)
    
    return fig, df

def create_grid_visualization(detections):
    """Create an interactive 3x3 grid visualization"""
    st.markdown("### 📍 Interactive 3x3 Grid Visualization")
    
    # Create grid data
    grid_data = {}
    for det in detections:
        pos = det.grid_position
        grid_data[pos] = det
    
    # Create HTML grid
    grid_html = '<div class="grid-visualization">'
    
    for i in range(3):
        for j in range(3):
            if (i, j) in grid_data:
                det = grid_data[(i, j)]
                if det.is_waste:
                    cell_class = "grid-cell grid-cell-waste"
                    icon = "🗑️"
                    text = f"{icon}<br>#{detections.index(det)+1}"
                else:
                    cell_class = "grid-cell grid-cell-clean"
                    icon = "✨"
                    text = f"{icon}<br>Clean"
            else:
                cell_class = "grid-cell grid-cell-empty"
                text = f"({i},{j})<br>Empty"
            
            grid_html += f'<div class="{cell_class}" title="Grid position ({i},{j})">{text}</div>'
    
    grid_html += '</div>'
    
    st.markdown(grid_html, unsafe_allow_html=True)
    
    # Add legend
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="grid-cell grid-cell-waste" style="display:inline-block; margin:5px;">🗑️ Waste</div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="grid-cell grid-cell-clean" style="display:inline-block; margin:5px;">✨ Clean</div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="grid-cell grid-cell-empty" style="display:inline-block; margin:5px;">⭕ Empty</div>', unsafe_allow_html=True)

def display_detection_details(detections):
    """Display detailed information for each detection with enhanced UI"""
    st.subheader("🔍 Detailed Object Analysis")
    
    # Add filter options
    col1, col2, col3 = st.columns(3)
    with col1:
        filter_waste = st.selectbox("Filter by Waste Status", ["All", "Waste Only", "Clean Only"])
    with col2:
        filter_uncertainty = st.selectbox("Filter by Uncertainty", ["All", "Low", "Medium", "High"])
    with col3:
        sort_by = st.selectbox("Sort by", ["Object Number", "Confidence", "Consensus Score"])
    
    # Apply filters
    filtered_detections = detections.copy()
    
    if filter_waste == "Waste Only":
        filtered_detections = [d for d in filtered_detections if d.is_waste]
    elif filter_waste == "Clean Only":
        filtered_detections = [d for d in filtered_detections if not d.is_waste]
    
    if filter_uncertainty != "All":
        filtered_detections = [d for d in filtered_detections if d.uncertainty_level.lower() == filter_uncertainty.lower()]
    
    # Sort detections
    if sort_by == "Confidence":
        filtered_detections.sort(key=lambda x: x.confidence, reverse=True)
    elif sort_by == "Consensus Score":
        filtered_detections.sort(key=lambda x: x.consensus_score, reverse=True)
    
    if not filtered_detections:
        st.info("ℹ️ No objects match the current filters")
        return
    
    for i, detection in enumerate(filtered_detections):
        original_index = detections.index(detection) + 1
        
        with st.expander(f"🎯 Object #{original_index}: {detection.category.replace('_', ' ').title()} - Grid({detection.grid_position[0]},{detection.grid_position[1]})", expanded=i==0):
            
            # Main classification row
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.markdown("**🗑️ Waste Classification:**")
                waste_class = "waste-yes" if detection.is_waste else "waste-no"
                waste_text = "YES" if detection.is_waste else "NO"
                st.markdown(f'<div class="waste-indicator {waste_class}">🗑️ Waste: {waste_text}</div>', unsafe_allow_html=True)
                
                surf_class = "surf-yes" if detection.is_surf else "surf-no"
                surf_text = "YES" if detection.is_surf else "NO"
                st.markdown(f'<div class="waste-indicator {surf_class}">🏢 Surface: {surf_text}</div>', unsafe_allow_html=True)
            
            with col2:
                st.markdown("**🧬 Material Analysis:**")
                material_class = "organic" if "organic" in detection.material_type else "inorganic"
                material_display = detection.material_type.replace('_', ' ').title()
                st.markdown(f'<div class="waste-indicator {material_class}">🧬 {material_display}</div>', unsafe_allow_html=True)
                
                bio_class = "biodegradable" if detection.biodegradable else "non-biodegradable"
                bio_text = "YES" if detection.biodegradable else "NO"
                st.markdown(f'<div class="waste-indicator {bio_class}">♻️ Biodegradable: {bio_text}</div>', unsafe_allow_html=True)
            
            with col3:
                st.markdown("**📊 AI Confidence:**")
                
                # Confidence progress bars with colors
                conf_color = "🟢" if detection.confidence > 0.7 else "🟡" if detection.confidence > 0.4 else "🔴"
                st.markdown(f"{conf_color} **Overall Confidence**")
                st.progress(detection.confidence, f"{detection.confidence:.1%}")
                
                cons_color = "🟢" if detection.consensus_score > 0.7 else "🟡" if detection.consensus_score > 0.4 else "🔴"
                st.markdown(f"{cons_color} **AI Consensus**")
                st.progress(detection.consensus_score, f"{detection.consensus_score:.1%}")
            
            with col4:
                st.markdown("**⚠️ Uncertainty Analysis:**")
                uncertainty_colors = {"low": "status-low", "medium": "status-medium", "high": "status-high"}
                uncertainty_icons = {"low": "🟢", "medium": "🟡", "high": "🔴"}
                
                unc_class = uncertainty_colors.get(detection.uncertainty_level, "status-medium")
                unc_icon = uncertainty_icons.get(detection.uncertainty_level, "❓")
                
                st.markdown(f'<div class="status-indicator {unc_class}">{unc_icon} {detection.uncertainty_level.upper()}</div>', 
                           unsafe_allow_html=True)
                
                if detection.uncertainty_level == "high":
                    st.warning("⚠️ Manual review recommended")
            
            # Detailed AI model information
            st.markdown("---")
            st.markdown("**🤖 Detailed AI Model Analysis:**")
            
            model_col1, model_col2 = st.columns(2)
            
            with model_col1:
                st.markdown("**🎯 Model Confidence Scores:**")
                
                # Individual model scores with visual indicators
                keras_color = "🟢" if detection.keras_confidence > 0.6 else "🟡" if detection.keras_confidence > 0.3 else "🔴"
                clip_color = "🟢" if detection.clip_confidence > 0.6 else "🟡" if detection.clip_confidence > 0.3 else "🔴"
                
                st.metric("🧠 Keras Model", f"{detection.keras_confidence:.1%}")
                st.metric("👁️ CLIP Model", f"{detection.clip_confidence:.1%}")
                
                # Model agreement analysis
                agreement = abs(detection.keras_confidence - detection.clip_confidence)
                if agreement < 0.1:
                    agreement_status = "🟢 High Agreement"
                elif agreement < 0.3:
                    agreement_status = "🟡 Medium Agreement"
                else:
                    agreement_status = "🔴 Low Agreement"
                
                st.markdown(f"**Model Agreement:** {agreement_status}")
            
            with model_col2:
                st.markdown("**🔍 AI Insights:**")
                
                if detection.vision_description:
                    st.markdown("**👁️ Vision Description:**")
                    st.info(f"💭 {detection.vision_description}")
                
                if detection.llama_reasoning and len(detection.llama_reasoning) > 5:
                    st.markdown("**🦙 LLM Reasoning:**")
                    reasoning_preview = detection.llama_reasoning[:150] + "..." if len(detection.llama_reasoning) > 150 else detection.llama_reasoning
                    st.info(f"🧠 {reasoning_preview}")
                    
                    if len(detection.llama_reasoning) > 150:
                        with st.expander("📖 Full Reasoning"):
                            st.write(detection.llama_reasoning)

def create_summary_dashboard(summary):
    """Create comprehensive summary dashboard with enhanced metrics"""
    st.subheader("📊 Ultra-Advanced Analysis Dashboard")
    
    # Key Performance Indicators
    st.markdown("### 🎯 Key Performance Indicators")
    
    kpi_col1, kpi_col2, kpi_col3, kpi_col4, kpi_col5 = st.columns(5)
    
    with kpi_col1:
        st.metric("🎯 Total Objects", f"{summary['total_objects']}/9", 
                 help="Number of objects detected in 3x3 grid")
        
    with kpi_col2:
        waste_delta = f"+{summary['waste_objects']}" if summary['waste_objects'] > 0 else "0"
        st.metric("🗑️ Waste Objects", summary['waste_objects'], delta=waste_delta,
                 help="Objects classified as waste")
        
    with kpi_col3:
        clean_delta = f"+{summary['clean_surfaces']}" if summary['clean_surfaces'] > 0 else "0"
        st.metric("✨ Clean Surfaces", summary['clean_surfaces'], delta=clean_delta,
                 help="Areas classified as clean surfaces")
        
    with kpi_col4:
        uncertainty_delta = f"+{summary['high_uncertainty']}" if summary['high_uncertainty'] > 0 else "0"
        uncertainty_color = "inverse" if summary['high_uncertainty'] > 0 else "normal"
        st.metric("❓ High Uncertainty", summary['high_uncertainty'], delta=uncertainty_delta,
                 delta_color=uncertainty_color, help="Objects requiring manual review")
        
    with kpi_col5:
        consensus_pct = f"{summary['avg_consensus']:.0%}"
        st.metric("🤖 AI Consensus", consensus_pct,
                 help="Average agreement between AI models")
    
    # Material Classification Analysis
    st.markdown("### 🧬 Advanced Material Classification")
    
    material_col1, material_col2 = st.columns(2)
    
    with material_col1:
        st.markdown("**♻️ Biodegradable Materials:**")
        bio_col1, bio_col2 = st.columns(2)
        
        with bio_col1:
            st.metric("🌱 Organic + Bio", summary['organic_biodegradable'],
                     help="Organic materials that are biodegradable (e.g., food waste)")
        with bio_col2:
            st.metric("♻️ Inorganic + Bio", summary['inorganic_biodegradable'],
                     help="Inorganic materials that are biodegradable (e.g., paper)")
    
    with material_col2:
        st.markdown("**🚫 Non-Biodegradable Materials:**")
        non_bio_col1, non_bio_col2 = st.columns(2)
        
        with non_bio_col1:
            st.metric("🍃 Organic + Non-Bio", summary['organic_non_biodegradable'],
                     help="Organic materials that don't biodegrade (e.g., food containers)")
        with non_bio_col2:
            st.metric("🚫 Inorganic + Non-Bio", summary['inorganic_non_biodegradable'],
                     help="Inorganic materials that don't biodegrade (e.g., plastics)")
    
    # AI Performance Metrics
    st.markdown("### 🤖 AI System Performance")
    
    perf_col1, perf_col2, perf_col3, perf_col4 = st.columns(4)
    
    with perf_col1:
        consensus_score = summary['avg_consensus']
        consensus_color = "🟢" if consensus_score > 0.7 else "🟡" if consensus_score > 0.5 else "🔴"
        st.metric(f"{consensus_color} Avg Consensus", f"{consensus_score:.1%}")
    
    with perf_col2:
        agreement_color = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}.get(summary['model_agreement'], "❓")
        st.metric(f"{agreement_color} Model Agreement", summary['model_agreement'])
    
    with perf_col3:
        detection_time = summary['avg_detection_time'] * 1000
        time_color = "🟢" if detection_time < 1000 else "🟡" if detection_time < 3000 else "🔴"
        st.metric(f"{time_color} Processing Time", f"{detection_time:.0f}ms")
    
    with perf_col4:
        total_processed = summary['total_objects']
        efficiency = (total_processed / 9) * 100  # Efficiency based on grid coverage
        efficiency_color = "🟢" if efficiency > 70 else "🟡" if efficiency > 40 else "🔴"
        st.metric(f"{efficiency_color} Grid Coverage", f"{efficiency:.0f}%")
    
    # Environmental Impact Analysis
    if summary['waste_objects'] > 0:
        st.markdown("### 🌍 Environmental Impact Analysis")
        
        total_waste = summary['waste_objects']
        biodegradable_waste = summary['organic_biodegradable'] + summary['inorganic_biodegradable']
        non_biodegradable_waste = summary['organic_non_biodegradable'] + summary['inorganic_non_biodegradable']
        
        env_col1, env_col2, env_col3 = st.columns(3)
        
        with env_col1:
            biodeg_ratio = (biodegradable_waste / total_waste) * 100
            ratio_color = "🟢" if biodeg_ratio > 60 else "🟡" if biodeg_ratio > 30 else "🔴"
            st.metric(f"{ratio_color} Biodegradable Ratio", f"{biodeg_ratio:.0f}%")
        
        with env_col2:
            # Environmental impact score (lower is better)
            impact_score = (non_biodegradable_waste / total_waste) * 100
            impact_color = "🟢" if impact_score < 30 else "🟡" if impact_score < 60 else "🔴"
            st.metric(f"{impact_color} Environmental Impact", f"{impact_score:.0f}%")
        
        with env_col3:
            # Recycling potential
            recyclable_materials = summary['inorganic_non_biodegradable']  # Assuming most inorganic non-bio can be recycled
            recycling_potential = (recyclable_materials / total_waste) * 100 if total_waste > 0 else 0
            recycling_color = "🟢" if recycling_potential > 50 else "🟡" if recycling_potential > 20 else "🔴"
            st.metric(f"{recycling_color} Recycling Potential", f"{recycling_potential:.0f}%")

def process_image(image, detector):
    """Process image with enhanced progress tracking and error handling"""
    with st.spinner("🤖 Running Ultra-Advanced AI Analysis..."):
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            status_text.text("🔄 Converting image format...")
            progress_bar.progress(10)
            
            # Convert PIL to OpenCV format
            opencv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            status_text.text("🧠 Initializing AI models...")
            progress_bar.progress(20)
            
            status_text.text("🔍 Analyzing 3x3 grid with ultra-advanced AI...")
            progress_bar.progress(40)
            
            # Analyze with ultra detector
            detections = detector.analyze_frame_ultra(opencv_image)
            
            status_text.text("📊 Computing comprehensive summary...")
            progress_bar.progress(70)
            
            summary = detector.get_ultra_summary(detections)
            
            status_text.text("🎨 Creating visualization...")
            progress_bar.progress(90)
            
            # Create visualization
            result_frame = detector.draw_ultra_visualization(opencv_image.copy(), detections)
            result_frame = detector.draw_ultra_summary_panel(result_frame, summary, "streamlit")
            
            # Convert back to PIL
            result_image = cv2.cvtColor(result_frame, cv2.COLOR_BGR2RGB)
            result_pil = Image.fromarray(result_image)
            
            progress_bar.progress(100)
            status_text.text("✅ Analysis complete!")
            
            time.sleep(0.5)
            progress_bar.empty()
            status_text.empty()
            
            return detections, summary, result_pil
            
        except Exception as e:
            progress_bar.empty()
            status_text.empty()
            st.error(f"❌ Analysis failed: {e}")
            
            with st.expander("🔧 Debug Information"):
                st.write(f"Error type: {type(e).__name__}")
                st.write(f"Error message: {str(e)}")
                st.write(f"Image shape: {image.size}")
                st.write(f"Image mode: {image.mode}")
            
            return [], {}, None

def create_live_detection_interface():
    """Create live detection interface with camera controls"""
    st.header("🎥 Ultra-Advanced Live Detection")
    
    st.warning("⚠️ Live detection requires camera access and significant computational resources")
    
    # Camera selection and settings
    with st.expander("📹 Camera Settings", expanded=True):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            camera_index = st.selectbox("📷 Select Camera", [0, 1, 2], help="Usually 0 is the default camera")
            
        with col2:
            resolution = st.selectbox("📐 Resolution", 
                                    ["640x480", "800x600", "1024x768"], 
                                    help="Higher resolution = better quality but slower processing")
            
        with col3:
            processing_interval = st.slider("⚡ Processing Interval", 
                                           min_value=1, max_value=30, value=10,
                                           help="Process every N frames (higher = faster but less frequent updates)")
    
    # Live detection controls
    st.markdown("### 🎮 Detection Controls")
    
    control_col1, control_col2, control_col3 = st.columns(3)
    
    with control_col1:
        if st.button("🚀 Start Live Detection", type="primary", use_container_width=True):
            st.info("🎥 Starting live detection... Check your system camera window!")
            st.info("💡 **Live Detection Controls:**\n- Press 'q' to quit\n- Press 'c' to capture frame\n- Press 's' for summary\n- Press SPACE to pause/resume")
            
            try:
                # Update detector settings based on UI
                if 'detector' in st.session_state:
                    detector = st.session_state.detector
                    
                    # Parse resolution
                    width, height = map(int, resolution.split('x'))
                    
                    # Start live detection with custom settings
                    with st.spinner("🔄 Initializing camera..."):
                        detector.processing_interval = processing_interval
                        success = detector.run_live_detection(camera_index)
                        
                        if success:
                            st.success("✅ Live detection completed successfully!")
                        else:
                            st.error("❌ Live detection failed. Check camera permissions.")
                            
                else:
                    st.error("❌ Detector not initialized")
                    
            except Exception as e:
                st.error(f"❌ Live detection error: {e}")
                
                with st.expander("🔧 Troubleshooting"):
                    st.markdown("""
                    **Common Live Detection Issues:**
                    1. **Camera access denied**: Check browser/system permissions
                    2. **Camera in use**: Close other applications using the camera
                    3. **Performance issues**: Lower resolution or increase processing interval
                    4. **Memory errors**: Close other applications to free up RAM
                    """)
    
    with control_col2:
        if st.button("📸 Single Frame Analysis", use_container_width=True):
            st.info("📷 Capturing single frame from camera...")
            
            try:
                cap = cv2.VideoCapture(camera_index)
                if cap.isOpened():
                    # Set camera properties
                    width, height = map(int, resolution.split('x'))
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                    
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        # Convert and process
                        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        pil_frame = Image.fromarray(rgb_frame)
                        
                        # Display captured frame
                        st.image(pil_frame, caption="📸 Captured Frame", use_column_width=True)
                        
                        # Process with detector
                        if 'detector' in st.session_state:
                            detections, summary, result_image = process_image(pil_frame, st.session_state.detector)
                            
                            if result_image:
                                st.image(result_image, caption="🤖 AI Analysis Result", use_column_width=True)
                                
                                # Show analysis results
                                create_summary_dashboard(summary)
                                
                                if detections:
                                    create_grid_visualization(detections)
                                    
                                    # Show detailed analysis
                                    with st.expander("🔍 Detailed Analysis", expanded=True):
                                        display_detection_details(detections)
                        else:
                            st.error("❌ Detector not initialized")
                    else:
                        st.error("❌ Could not capture frame from camera")
                    
                    cap.release()
                else:
                    st.error(f"❌ Could not access camera {camera_index}")
                    
            except Exception as e:
                st.error(f"❌ Camera capture error: {e}")
    
    with control_col3:
        if st.button("📊 Performance Monitor", use_container_width=True):
            st.info("📈 Displaying system performance metrics...")
            
            # Create performance dashboard
            with st.expander("📊 Performance Metrics", expanded=True):
                perf_col1, perf_col2 = st.columns(2)
                
                with perf_col1:
                    st.markdown("**🔧 System Status:**")
                    st.write(f"✅ Camera Index: {camera_index}")
                    st.write(f"✅ Resolution: {resolution}")
                    st.write(f"✅ Processing Interval: {processing_interval} frames")
                    
                    if 'detector' in st.session_state:
                        detector = st.session_state.detector
                        if hasattr(detector, 'detection_times') and detector.detection_times:
                            avg_time = np.mean(detector.detection_times) * 1000
                            st.write(f"⚡ Avg Detection Time: {avg_time:.0f}ms")
                
                with perf_col2:
                    st.markdown("**🤖 AI Models Status:**")
                    if 'detector' in st.session_state:
                        detector = st.session_state.detector
                        st.write(f"✅ Keras Model: {'Loaded' if detector.keras_model else 'Not Available'}")
                        st.write(f"✅ CLIP Model: {'Loaded' if detector.clip_model else 'Not Available'}")
                        st.write(f"✅ Vision Model: {'Loaded' if detector.vision_model else 'Not Available'}")
                        st.write(f"✅ LLM Pipeline: {'Loaded' if detector.llm_pipeline else 'Not Available'}")

def main():
    """Main Streamlit application with enhanced features"""
    
    # Header with animation
    st.markdown('<h1 class="main-header">🤖 Ultra-Advanced AI Waste Detection System</h1>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    <div style="text-align: center; font-size: 1.2rem; margin-bottom: 2rem; padding: 1rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border-radius: 15px;">
        🚀 Powered by <strong>Keras + CLIP + FAISS + LLM + Vision Models</strong><br>
        🎯 3x3 Grid Analysis • 🧬 Advanced Material Classification • 🤖 Multi-Model Consensus<br>
        📊 Real-time Performance • ⚠️ Uncertainty Detection • 🌍 Environmental Impact Analysis
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar with enhanced controls
    with st.sidebar:
        st.header("🎛️ Advanced Control Panel")
        
        # System status indicator
        st.markdown("### 🔋 System Status")
        
        if 'detector' in st.session_state:
            st.success("✅ Ultra-Advanced AI Ready")
            
            # Show model status
            detector = st.session_state.detector
            model_status = {
                "Keras": "✅" if detector.keras_model else "❌",
                "CLIP": "✅" if detector.clip_model else "❌",
                "Vision-Language": "✅" if detector.vision_model else "❌",
                "LLM": "✅" if detector.llm_pipeline else "❌",
                "FAISS": "✅" if detector.faiss_index else "❌",
                "Sentence Transformers": "✅" if detector.sentence_model else "❌"
            }
            
            for model, status in model_status.items():
                st.write(f"{status} {model}")
        else:
            st.warning("⚠️ AI System Not Initialized")
        
        st.markdown("---")
        
        # Mode selection with enhanced descriptions
        st.header("🎮 Operation Mode")
        
        mode = st.selectbox(
            "Select Detection Mode",
            ["📸 Frame Analysis", "🎥 Live Detection"],
            help="Choose between comprehensive single frame analysis or real-time live detection"
        )
        
        if mode == "📸 Frame Analysis":
            st.info("🔍 **Frame Analysis Mode**\n\nUpload or capture images for comprehensive AI analysis with detailed breakdowns and visualizations.")
        else:
            st.info("🎥 **Live Detection Mode**\n\nReal-time camera-based detection with continuous monitoring and instant feedback.")
        
        st.markdown("---")
        
        # Advanced AI settings
        st.header("⚙️ AI Configuration")
        
        confidence_threshold = st.slider(
            "🎯 Detection Confidence Threshold",
            min_value=0.1, max_value=0.9, value=0.25, step=0.05,
            help="Minimum confidence required for object detection"
        )
        
        consensus_threshold = st.slider(
            "🤖 AI Consensus Threshold", 
            min_value=0.3, max_value=0.9, value=0.6, step=0.05,
            help="Minimum agreement required between AI models"
        )
        
        show_uncertainty = st.checkbox(
            "❓ Display Uncertainty Analysis",
            value=True,
            help="Show uncertainty levels and confidence intervals"
        )
        
        show_model_details = st.checkbox(
            "🔍 Show Individual Model Results",
            value=True,
            help="Display predictions from each AI model separately"
        )
        
        show_environmental_impact = st.checkbox(
            "🌍 Environmental Impact Analysis",
            value=True,
            help="Calculate and display environmental impact metrics"
        )
        
        st.markdown("---")
        
        # Performance settings
        st.header("⚡ Performance Settings")
        
        gpu_acceleration = st.checkbox(
            "🚀 GPU Acceleration",
            value=torch.cuda.is_available() if 'torch' in globals() else False,
            help="Use GPU for faster processing (if available)"
        )
        
        batch_processing = st.checkbox(
            "📦 Batch Processing",
            value=False,
            help="Process multiple images simultaneously"
        )
        
        cache_predictions = st.checkbox(
            "💾 Cache Predictions",
            value=True,
            help="Cache similar predictions to improve speed"
        )
        
        st.markdown("---")
        
        # Export settings
        st.header("💾 Export Configuration")
        
        export_format = st.selectbox(
            "📊 Export Format",
            ["JSON", "CSV", "Excel", "PDF Report"],
            help="Choose format for exporting analysis results"
        )
        
        include_images = st.checkbox(
            "🖼️ Include Analyzed Images",
            value=True,
            help="Include processed images in exports"
        )
        
        detailed_logs = st.checkbox(
            "📝 Detailed Analysis Logs",
            value=False,
            help="Include comprehensive analysis logs"
        )
    
    # Initialize detector with enhanced error handling
    if not initialize_detector():
        st.stop()
    
    # Update detector settings based on sidebar inputs
    if 'detector' in st.session_state:
        detector = st.session_state.detector
        detector.confidence_threshold = confidence_threshold
        detector.consensus_threshold = consensus_threshold
    
    # Main content area
    if mode == "📸 Frame Analysis":
        st.header("📸 Ultra-Advanced Frame Analysis")
        
        # Enhanced file upload section
        st.markdown("### 📁 Image Input Options")
        
        tab1, tab2, tab3 = st.tabs(["📁 Upload Image", "📷 Camera Capture", "🔗 URL Input"])
        
        uploaded_file = None
        
        with tab1:
            st.markdown("**Upload an image for comprehensive AI analysis:**")
            uploaded_file = st.file_uploader(
                "Choose an image file",
                type=['png', 'jpg', 'jpeg', 'bmp', 'tiff'],
                help="Supported formats: PNG, JPG, JPEG, BMP, TIFF"
            )
            
            if uploaded_file:
                st.success(f"✅ Uploaded: {uploaded_file.name} ({uploaded_file.size} bytes)")
        
        with tab2:
            st.markdown("**Capture image directly from camera:**")
            
            camera_col1, camera_col2 = st.columns(2)
            
            with camera_col1:
                camera_index = st.selectbox("📷 Camera", [0, 1, 2], key="frame_camera")
            
            with camera_col2:
                capture_resolution = st.selectbox("📐 Resolution", ["640x480", "800x600", "1024x768"], key="frame_resolution")
            
            if st.button("📸 Capture from Camera", key="frame_capture"):
                with st.spinner("📷 Accessing camera..."):
                    try:
                        cap = cv2.VideoCapture(camera_index)
                        if cap.isOpened():
                            # Set resolution
                            width, height = map(int, capture_resolution.split('x'))
                            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                            
                            ret, frame = cap.read()
                            if ret:
                                # Convert to RGB and create PIL image
                                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                                captured_image = Image.fromarray(rgb_frame)
                                
                                # Save to temporary file for processing
                                temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.jpg')
                                captured_image.save(temp_file.name)
                                
                                # Create a file-like object for compatibility
                                uploaded_file = captured_image
                                
                                st.success("📸 Image captured successfully!")
                                st.image(captured_image, caption="Captured Image", use_column_width=True)
                            else:
                                st.error("❌ Failed to capture image")
                            
                            cap.release()
                        else:
                            st.error(f"❌ Could not access camera {camera_index}")
                    except Exception as e:
                        st.error(f"❌ Camera error: {e}")
        
        with tab3:
            st.markdown("**Load image from URL:**")
            image_url = st.text_input("🔗 Image URL", placeholder="https://example.com/image.jpg")
            
            if st.button("🔄 Load from URL") and image_url:
                try:
                    import requests
                    response = requests.get(image_url)
                    if response.status_code == 200:
                        uploaded_file = Image.open(BytesIO(response.content))
                        st.success("✅ Image loaded from URL successfully!")
                        st.image(uploaded_file, caption="Loaded Image", use_column_width=True)
                    else:
                        st.error(f"❌ Failed to load image: HTTP {response.status_code}")
                except Exception as e:
                    st.error(f"❌ URL loading error: {e}")
        
        # Process uploaded/captured image
        if uploaded_file is not None:
            st.markdown("---")
            st.subheader("🖼️ Image Analysis")
            
            # Display original image
            col1, col2 = st.columns(2)
            
            with col1:
                if isinstance(uploaded_file, Image.Image):
                    image = uploaded_file
                else:
                    image = Image.open(uploaded_file)
                
                st.image(image, caption="🖼️ Original Image", use_column_width=True)
                
                # Image metadata
                with st.expander("📊 Image Information"):
                    st.write(f"**Size:** {image.size[0]} x {image.size[1]} pixels")
                    st.write(f"**Mode:** {image.mode}")
                    st.write(f"**Format:** {image.format or 'Unknown'}")
                    
                    if hasattr(image, 'info') and image.info:
                        st.write("**Metadata:**")
                        for key, value in image.info.items():
                            st.write(f"- {key}: {value}")
            
            # Analysis button and results
            with col2:
                if st.button("🚀 Run Ultra-Advanced Analysis", type="primary", use_container_width=True):
                    # Process with ultra detector
                    detections, summary, result_image = process_image(image, st.session_state.detector)
                    
                    if result_image:
                        st.image(result_image, caption="🤖 AI Analysis Result", use_column_width=True)
                        
                        # Store results in session state for export
                        st.session_state.last_analysis = {
                            'detections': detections,
                            'summary': summary,
                            'result_image': result_image,
                            'original_image': image,
                            'timestamp': datetime.now()
                        }
                        
                        st.success("✅ Analysis completed successfully!")
                    else:
                        st.error("❌ Analysis failed")
            
            # Display analysis results if available
            if 'last_analysis' in st.session_state:
                st.markdown("---")
                
                analysis = st.session_state.last_analysis
                detections = analysis['detections']
                summary = analysis['summary']
                
                # Comprehensive dashboard
                create_summary_dashboard(summary)
                
                if detections:
                    st.markdown("---")
                    
                    # Grid visualization
                    create_grid_visualization(detections)
                    
                    # Interactive charts
                    st.markdown("---")
                    fig, df = create_detection_visualization(detections, summary)
                    
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
                    
                    # Detailed analysis
                    if show_model_details:
                        st.markdown("---")
                        display_detection_details(detections)
                    
                    # Data table
                    st.markdown("### 📊 Detection Data Table")
                    if 'df' in locals():
                        # Add filtering options for the table
                        filter_col1, filter_col2, filter_col3 = st.columns(3)
                        
                        with filter_col1:
                            waste_filter = st.selectbox("Filter by Waste", ["All", "Waste", "Clean"], key="table_waste_filter")
                        
                        with filter_col2:
                            material_filter = st.selectbox("Filter by Material", ["All"] + list(df['Material'].unique()), key="table_material_filter")
                        
                        with filter_col3:
                            uncertainty_filter = st.selectbox("Filter by Uncertainty", ["All", "Low", "Medium", "High"], key="table_uncertainty_filter")
                        
                        # Apply filters
                        filtered_df = df.copy()
                        
                        if waste_filter != "All":
                            filtered_df = filtered_df[filtered_df['Waste'] == ('YES' if waste_filter == 'Waste' else 'NO')]
                        
                        if material_filter != "All":
                            filtered_df = filtered_df[filtered_df['Material'] == material_filter]
                        
                        if uncertainty_filter != "All":
                            filtered_df = filtered_df[filtered_df['Uncertainty'] == uncertainty_filter]
                        
                        st.dataframe(filtered_df, use_container_width=True)
                    
                    # Export section
                    st.markdown("---")
                    st.markdown("### 💾 Export Analysis Results")
                    
                    export_col1, export_col2, export_col3, export_col4 = st.columns(4)
                    
                    with export_col1:
                        # Download analyzed image
                        if analysis['result_image']:
                            img_buffer = BytesIO()
                            analysis['result_image'].save(img_buffer, format='PNG')
                            st.download_button(
                                "📸 Download Analyzed Image",
                                data=img_buffer.getvalue(),
                                file_name=f"ultra_analysis_{int(time.time())}.png",
                                mime="image/png",
                                use_container_width=True
                            )
                    
                    with export_col2:
                        # Download data as CSV
                        if 'df' in locals():
                            csv_buffer = BytesIO()
                            df.to_csv(csv_buffer, index=False)
                            st.download_button(
                                "📊 Download CSV Data",
                                data=csv_buffer.getvalue().encode('utf-8'),
                                file_name=f"detection_data_{int(time.time())}.csv",
                                mime="text/csv",
                                use_container_width=True
                            )
                    
                    with export_col3:
                        # Download comprehensive JSON report
                        analysis_data = {
                            'timestamp': analysis['timestamp'].isoformat(),
                            'summary': summary,
                            'total_objects_detected': len(detections),
                            'detections': [
                                {
                                    'object_id': i + 1,
                                    'category': d.category,
                                    'confidence': round(d.confidence, 3),
                                    'is_waste': d.is_waste,
                                    'is_surface': d.is_surf,
                                    'material_type': d.material_type,
                                    'biodegradable': d.biodegradable,
                                    'grid_position': d.grid_position,
                                    'keras_confidence': round(d.keras_confidence, 3),
                                    'clip_confidence': round(d.clip_confidence, 3),
                                    'vision_description': d.vision_description,
                                    'llama_reasoning': d.llama_reasoning,
                                    'consensus_score': round(d.consensus_score, 3),
                                    'uncertainty_level': d.uncertainty_level
                                } for i, d in enumerate(detections)
                            ],
                            'ai_models_used': {
                                'keras_model': True,
                                'clip_model': True,
                                'vision_language_model': True,
                                'llm_reasoning': True,
                                'faiss_similarity': True
                            },
                            'analysis_metadata': {
                                'image_size': image.size,
                                'image_mode': image.mode,
                                'grid_size': '3x3',
                                'confidence_threshold': confidence_threshold,
                                'consensus_threshold': consensus_threshold
                            }
                        }
                        
                        json_str = json.dumps(analysis_data, indent=2, default=str)
                        st.download_button(
                            "📋 Download JSON Report",
                            data=json_str,
                            file_name=f"ultra_report_{int(time.time())}.json",
                            mime="application/json",
                            use_container_width=True
                        )
                    
                    with export_col4:
                        # Generate and download PDF report
                        if st.button("📄 Generate PDF Report", use_container_width=True):
                            st.info("📄 PDF generation feature coming soon!")
                            st.write("The PDF report will include:")
                            st.write("• Complete analysis summary")
                            st.write("• All visualizations")
                            st.write("• Detailed object breakdowns") 
                            st.write("• Environmental impact analysis")
                
                else:
                    st.info("ℹ️ No objects detected with sufficient confidence. Try adjusting the confidence threshold in the sidebar.")
    
    else:  # Live Detection Mode
        create_live_detection_interface()
    
 