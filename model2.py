import cv2
import numpy as np
import torch
import clip
from keras.models import load_model
from PIL import Image, ImageOps
import time
from collections import deque, Counter
import os
import threading
import json
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import base64
import io

# Advanced ML imports
try:
    import faiss
    FAISS_AVAILABLE = True
    print("✅ FAISS available for vector similarity search")
except ImportError:
    FAISS_AVAILABLE = False
    print("⚠️ FAISS not available. Install: pip install faiss-cpu")

try:
    from transformers import (
        BlipProcessor, BlipForConditionalGeneration,
        pipeline, AutoTokenizer, AutoModelForCausalLM
    )
    TRANSFORMERS_AVAILABLE = True
    print("✅ Transformers available for advanced reasoning")
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("⚠️ Transformers not available. Install: pip install transformers")

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
    print("✅ Sentence Transformers available for semantic analysis")
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    print("⚠️ Sentence Transformers not available. Install: pip install sentence-transformers")

@dataclass
class UltraDetection:
    """Ultra-enhanced detection result with multi-model consensus"""
    category: str
    confidence: float
    is_waste: bool
    is_surf: bool  # Surface detection
    material_type: str  # organic/inorganic
    biodegradable: bool
    grid_position: Tuple[int, int]
    bbox: Tuple[int, int, int, int]
    clip_confidence: float = 0.0
    keras_confidence: float = 0.0
    llama_reasoning: str = ""
    vision_description: str = ""
    consensus_score: float = 0.0
    uncertainty_level: str = "low"  # low, medium, high

class UltraAdvancedWasteDetector:
    def __init__(self, keras_model_path="keras_Model.h5", labels_path="labels.txt"):
        """Initialize ultra-advanced multi-AI waste detector"""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🚀 Ultra-Advanced Detector initializing on: {self.device}")
        
        # Initialize all AI models
        self._init_keras_model(keras_model_path, labels_path)
        self._init_clip_model()
        self._init_vision_language_models()
        self._init_sentence_transformers()
        self._init_faiss_index()
        
        # Ultra-advanced waste classification system
        self.ultra_waste_categories = {
            # Organic & Biodegradable
            'food_waste': {
                'keywords': ['food', 'leftover', 'meal', 'sandwich', 'fruit', 'vegetable', 'organic'],
                'type': 'organic', 'biodegradable': True, 'confidence_boost': 1.2
            },
            'fruit_vegetable_waste': {
                'keywords': ['banana', 'apple', 'orange', 'peel', 'core', 'vegetables'],
                'type': 'organic', 'biodegradable': True, 'confidence_boost': 1.3
            },
            'organic_matter': {
                'keywords': ['leaves', 'plant', 'organic', 'compost', 'biological'],
                'type': 'organic', 'biodegradable': True, 'confidence_boost': 1.1
            },
            
            # Organic Non-Biodegradable  
            'food_containers': {
                'keywords': ['container', 'takeaway', 'food', 'plastic', 'styrofoam'],
                'type': 'organic', 'biodegradable': False, 'confidence_boost': 1.1
            },
            'beverage_containers': {
                'keywords': ['cup', 'coffee', 'drink', 'straw', 'lid'],
                'type': 'organic', 'biodegradable': False, 'confidence_boost': 1.2
            },
            
            # Inorganic Biodegradable
            'paper_waste': {
                'keywords': ['paper', 'cardboard', 'newspaper', 'magazine', 'document'],
                'type': 'inorganic', 'biodegradable': True, 'confidence_boost': 1.0
            },
            'natural_materials': {
                'keywords': ['wood', 'cotton', 'natural', 'fabric', 'cloth'],
                'type': 'inorganic', 'biodegradable': True, 'confidence_boost': 0.9
            },
            
            # Inorganic Non-Biodegradable
            'plastic_waste': {
                'keywords': ['plastic', 'bottle', 'bag', 'wrapper', 'packaging'],
                'type': 'inorganic', 'biodegradable': False, 'confidence_boost': 1.3
            },
            'metal_waste': {
                'keywords': ['metal', 'aluminum', 'can', 'tin', 'steel', 'iron'],
                'type': 'inorganic', 'biodegradable': False, 'confidence_boost': 1.2
            },
            'glass_waste': {
                'keywords': ['glass', 'bottle', 'jar', 'broken', 'fragment'],
                'type': 'inorganic', 'biodegradable': False, 'confidence_boost': 1.1
            },
            'electronic_waste': {
                'keywords': ['electronic', 'battery', 'phone', 'device', 'circuit'],
                'type': 'inorganic', 'biodegradable': False, 'confidence_boost': 1.4
            },
            
            # Clean surfaces
            'clean_surface': {
                'keywords': ['clean', 'empty', 'surface', 'floor', 'table', 'background'],
                'type': 'clean', 'biodegradable': None, 'confidence_boost': 0.8
            }
        }
        
        # Surface detection keywords
        self.surface_keywords = [
            'floor', 'ground', 'surface', 'table', 'desk', 'counter',
            'wall', 'ceiling', 'background', 'plain', 'empty', 'clean'
        ]
        
        # Configuration
        self.grid_size = 3  # 3x3 grid = max 9 objects
        self.confidence_threshold = 0.25
        self.consensus_threshold = 0.6
        
        # Performance tracking
        self.detection_times = deque(maxlen=50)
        self.model_performances = {
            'keras': deque(maxlen=100),
            'clip': deque(maxlen=100),
            'vision_language': deque(maxlen=100)
        }
        
        print("🎯 Ultra-Advanced Multi-AI Detector initialized successfully")
        print(f"📊 Using {len(self.ultra_waste_categories)} advanced waste categories")
        print(f"🔬 Multi-model consensus system active")
    
    def _init_keras_model(self, model_path, labels_path):
        """Initialize Keras model"""
        try:
            self.keras_model = load_model(model_path, compile=False)
            self.keras_data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
            
            with open(labels_path, "r") as f:
                self.keras_labels = [line.strip() for line in f.readlines()]
            
            print("✅ Keras model loaded successfully")
        except Exception as e:
            print(f"❌ Keras model error: {e}")
            self.keras_model = None
    
    def _init_clip_model(self):
        """Initialize CLIP model"""
        try:
            self.clip_model, self.clip_preprocess = clip.load("ViT-B/32", device=self.device)
            self.clip_model.eval()
            
            # Create comprehensive text prompts
            self.clip_prompts = []
            for category, info in self.ultra_waste_categories.items():
                prompt = f"a photo of {' '.join(info['keywords'][:3])}"
                self.clip_prompts.append(prompt)
            
            # Add surface detection prompts
            self.clip_prompts.extend([
                "clean empty surface", "floor background", "table surface",
                "wall background", "empty space", "plain surface"
            ])
            
            # Pre-encode prompts
            with torch.no_grad():
                text_tokens = clip.tokenize(self.clip_prompts).to(self.device)
                self.encoded_prompts = self.clip_model.encode_text(text_tokens)
                self.encoded_prompts = self.encoded_prompts / self.encoded_prompts.norm(dim=-1, keepdim=True)
            
            print("✅ CLIP model loaded and prompts encoded")
        except Exception as e:
            print(f"❌ CLIP model error: {e}")
            self.clip_model = None
    
    def _init_vision_language_models(self):
        """Initialize vision-language models"""
        self.vision_processor = None
        self.vision_model = None
        self.llm_pipeline = None
        
        if TRANSFORMERS_AVAILABLE:
            try:
                # BLIP for image captioning
                self.vision_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
                self.vision_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
                self.vision_model.to(self.device)
                self.vision_model.eval()
                
                # Text generation for reasoning
                self.llm_pipeline = pipeline(
                    "text-generation",
                    model="microsoft/DialoGPT-medium",
                    device=0 if self.device == "cuda" else -1,
                    torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
                )
                
                print("✅ Vision-Language models loaded")
            except Exception as e:
                print(f"⚠️ Vision-Language models failed: {e}")
    
    def _init_sentence_transformers(self):
        """Initialize sentence transformers for semantic analysis"""
        self.sentence_model = None
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            try:
                self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
                print("✅ Sentence Transformers loaded")
            except Exception as e:
                print(f"⚠️ Sentence Transformers failed: {e}")
    
    def _init_faiss_index(self):
        """Initialize FAISS for fast similarity search"""
        self.faiss_index = None
        if FAISS_AVAILABLE and self.sentence_model:
            try:
                # Create embeddings for waste categories
                category_descriptions = []
                for category, info in self.ultra_waste_categories.items():
                    desc = f"{category.replace('_', ' ')} {' '.join(info['keywords'])}"
                    category_descriptions.append(desc)
                
                embeddings = self.sentence_model.encode(category_descriptions)
                
                # Create FAISS index
                dimension = embeddings.shape[1]
                self.faiss_index = faiss.IndexFlatIP(dimension)
                self.faiss_index.add(embeddings.astype('float32'))
                
                self.category_descriptions = category_descriptions
                print("✅ FAISS index created with semantic embeddings")
            except Exception as e:
                print(f"⚠️ FAISS initialization failed: {e}")
    
    def get_keras_prediction(self, image_region):
        """Get prediction from Keras model"""
        if not self.keras_model:
            return None, 0.0
        
        try:
            # Preprocess for Keras
            if len(image_region.shape) == 3:
                rgb_image = cv2.cvtColor(image_region, cv2.COLOR_BGR2RGB)
            else:
                rgb_image = image_region
            
            pil_image = Image.fromarray(rgb_image)
            pil_image = ImageOps.fit(pil_image, (224, 224), Image.Resampling.LANCZOS)
            
            image_array = np.asarray(pil_image)
            normalized_image = (image_array.astype(np.float32) / 127.5) - 1
            self.keras_data[0] = normalized_image
            
            predictions = self.keras_model.predict(self.keras_data, verbose=0)
            index = np.argmax(predictions)
            confidence = float(predictions[0][index])
            
            # Clean class name
            class_name = self.keras_labels[index]
            if len(class_name) > 2 and class_name[1] == ' ':
                class_name = class_name[2:].strip()
            
            return class_name.lower(), confidence
            
        except Exception as e:
            print(f"Keras prediction error: {e}")
            return None, 0.0
    
    def get_clip_prediction(self, image_region):
        """Get prediction from CLIP model"""
        if not self.clip_model:
            return None, 0.0, ""
        
        try:
            # Preprocess for CLIP
            if len(image_region.shape) == 3:
                rgb_image = cv2.cvtColor(image_region, cv2.COLOR_BGR2RGB)
            else:
                rgb_image = image_region
            
            pil_image = Image.fromarray(rgb_image)
            processed_image = self.clip_preprocess(pil_image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                image_features = self.clip_model.encode_image(processed_image)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                
                similarities = (100.0 * image_features @ self.encoded_prompts.T).softmax(dim=-1)
                similarities_np = similarities.cpu().numpy()[0]
                
                best_idx = np.argmax(similarities_np)
                confidence = float(similarities_np[best_idx])
                best_prompt = self.clip_prompts[best_idx]
                
                return best_prompt, confidence, similarities_np
                
        except Exception as e:
            print(f"CLIP prediction error: {e}")
            return None, 0.0, ""
    
    def get_vision_description(self, image_region):
        """Get description from vision-language model"""
        if not self.vision_model or not self.vision_processor:
            return "No description available"
        
        try:
            if len(image_region.shape) == 3:
                rgb_image = cv2.cvtColor(image_region, cv2.COLOR_BGR2RGB)
            else:
                rgb_image = image_region
            
            pil_image = Image.fromarray(rgb_image)
            inputs = self.vision_processor(pil_image, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                out = self.vision_model.generate(**inputs, max_new_tokens=30, do_sample=True, temperature=0.7)
                description = self.vision_processor.decode(out[0], skip_special_tokens=True)
                
                # Clean description
                if description.startswith("a picture of "):
                    description = description[13:]
                elif description.startswith("an image of "):
                    description = description[12:]
                
                return description.strip().lower()
                
        except Exception as e:
            print(f"Vision description error: {e}")
            return "Description unavailable"
    
    def get_llm_reasoning(self, description, keras_pred, clip_pred):
        """Get LLM reasoning about the detection"""
        if not self.llm_pipeline:
            return "LLM reasoning unavailable"
        
        try:
            prompt = f"""
Image shows: {description}
Keras detected: {keras_pred}
CLIP detected: {clip_pred}

Analyze if this image contains waste. Consider:
1. Is this trash/waste or clean surface?
2. If waste: organic or inorganic?
3. If waste: biodegradable or not?
4. Confidence level?

Analysis:"""
            
            response = self.llm_pipeline(
                prompt,
                max_new_tokens=80,
                do_sample=True,
                temperature=0.3,
                pad_token_id=self.llm_pipeline.tokenizer.eos_token_id
            )
            
            if response and len(response) > 0:
                full_text = response[0]['generated_text']
                if "Analysis:" in full_text:
                    reasoning = full_text.split("Analysis:")[-1].strip()
                    return reasoning[:200]  # Limit length
            
            return "Reasoning unavailable"
            
        except Exception as e:
            print(f"LLM reasoning error: {e}")
            return "Reasoning failed"
    
    def get_semantic_similarity(self, description):
        """Get semantic similarity using sentence transformers and FAISS"""
        if not self.sentence_model or not self.faiss_index:
            return None, 0.0
        
        try:
            # Encode description
            query_embedding = self.sentence_model.encode([description])
            
            # Search in FAISS
            similarities, indices = self.faiss_index.search(query_embedding.astype('float32'), 1)
            
            best_idx = indices[0][0]
            similarity = similarities[0][0]
            
            # Get corresponding category
            categories = list(self.ultra_waste_categories.keys())
            if best_idx < len(categories):
                return categories[best_idx], float(similarity)
            
            return None, 0.0
            
        except Exception as e:
            print(f"Semantic similarity error: {e}")
            return None, 0.0
    
    def create_consensus_detection(self, image_region, grid_pos):
        """Create ultra-advanced consensus detection using all models"""
        start_time = time.time()
        
        # Get predictions from all models
        keras_pred, keras_conf = self.get_keras_prediction(image_region)
        clip_pred, clip_conf, clip_similarities = self.get_clip_prediction(image_region)
        vision_desc = self.get_vision_description(image_region)
        
        # Get semantic similarity
        semantic_category, semantic_conf = self.get_semantic_similarity(vision_desc)
        
        # Get LLM reasoning
        llm_reasoning = self.get_llm_reasoning(vision_desc, keras_pred, clip_pred)
        
        # Advanced consensus algorithm
        consensus_result = self._compute_advanced_consensus(
            keras_pred, keras_conf,
            clip_pred, clip_conf,
            vision_desc, semantic_category, semantic_conf,
            llm_reasoning
        )
        
        # Create ultra detection
        detection = UltraDetection(
            category=consensus_result['category'],
            confidence=consensus_result['confidence'],
            is_waste=consensus_result['is_waste'],
            is_surf=consensus_result['is_surf'],
            material_type=consensus_result['material_type'],
            biodegradable=consensus_result['biodegradable'],
            grid_position=grid_pos,
            bbox=(0, 0, 0, 0),
            clip_confidence=clip_conf,
            keras_confidence=keras_conf,
            llama_reasoning=llm_reasoning,
            vision_description=vision_desc,
            consensus_score=consensus_result['consensus_score'],
            uncertainty_level=consensus_result['uncertainty_level']
        )
        
        # Track performance
        detection_time = time.time() - start_time
        self.detection_times.append(detection_time)
        
        return detection
    
    def _compute_advanced_consensus(self, keras_pred, keras_conf, clip_pred, clip_conf, 
                                  vision_desc, semantic_cat, semantic_conf, llm_reasoning):
        """Advanced multi-model consensus algorithm"""
        
        # Initialize scores
        waste_score = 0.0
        organic_score = 0.0
        biodegradable_score = 0.0
        surface_score = 0.0
        confidence_scores = []
        
        # Keras model analysis
        if keras_pred:
            confidence_scores.append(keras_conf)
            if any(keyword in keras_pred.lower() for keyword in 
                   ['trash', 'waste', 'garbage', 'bottle', 'can', 'food', 'paper']):
                waste_score += keras_conf * 1.2
            
            if any(keyword in keras_pred.lower() for keyword in 
                   ['food', 'organic', 'fruit', 'vegetable', 'biological']):
                organic_score += keras_conf * 1.1
                biodegradable_score += keras_conf * 1.0
        
        # CLIP model analysis
        if clip_pred:
            confidence_scores.append(clip_conf)
            clip_lower = clip_pred.lower()
            
            if any(keyword in clip_lower for keyword in 
                   ['waste', 'trash', 'garbage', 'litter', 'bottle', 'container']):
                waste_score += clip_conf * 1.3
            
            if any(keyword in clip_lower for keyword in 
                   ['surface', 'background', 'clean', 'empty', 'floor']):
                surface_score += clip_conf * 1.2
                waste_score -= clip_conf * 0.5
        
        # Vision description analysis
        if vision_desc:
            desc_lower = vision_desc.lower()
            
            # Waste indicators
            waste_keywords = ['trash', 'garbage', 'waste', 'litter', 'bottle', 'can', 
                            'wrapper', 'container', 'food', 'leftover']
            waste_indicators = sum(1 for kw in waste_keywords if kw in desc_lower)
            waste_score += waste_indicators * 0.3
            
            # Surface indicators
            surface_indicators = sum(1 for kw in self.surface_keywords if kw in desc_lower)
            surface_score += surface_indicators * 0.25
            
            # Organic indicators
            organic_keywords = ['food', 'fruit', 'vegetable', 'organic', 'plant', 'leaf']
            organic_indicators = sum(1 for kw in organic_keywords if kw in desc_lower)
            organic_score += organic_indicators * 0.3
            
            # Biodegradable indicators
            biodeg_keywords = ['paper', 'cardboard', 'wood', 'natural', 'organic', 'plant']
            biodeg_indicators = sum(1 for kw in biodeg_keywords if kw in desc_lower)
            biodegradable_score += biodeg_indicators * 0.25
        
        # Semantic similarity boost
        if semantic_cat and semantic_conf > 0.5:
            category_info = self.ultra_waste_categories.get(semantic_cat, {})
            boost = category_info.get('confidence_boost', 1.0)
            
            if category_info.get('type') == 'organic':
                organic_score += semantic_conf * boost * 0.4
            
            if category_info.get('biodegradable'):
                biodegradable_score += semantic_conf * boost * 0.3
            
            if semantic_cat != 'clean_surface':
                waste_score += semantic_conf * boost * 0.4
        
        # LLM reasoning analysis
        if llm_reasoning and len(llm_reasoning) > 10:
            reasoning_lower = llm_reasoning.lower()
            
            if any(keyword in reasoning_lower for keyword in 
                   ['waste', 'trash', 'garbage', 'yes']):
                waste_score += 0.3
            
            if any(keyword in reasoning_lower for keyword in 
                   ['organic', 'food', 'biological']):
                organic_score += 0.2
            
            if any(keyword in reasoning_lower for keyword in 
                   ['biodegradable', 'compost', 'natural']):
                biodegradable_score += 0.2
        
        # Normalize scores
        total_confidence = sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0.5
        
        # Final decisions
        is_waste = waste_score > 0.6
        is_surf = surface_score > 0.4 and waste_score < 0.3
        is_organic = organic_score > 0.4
        is_biodegradable = biodegradable_score > 0.4
        
        # Determine material type
        if is_organic and is_biodegradable:
            material_type = "organic_biodegradable"
        elif is_organic and not is_biodegradable:
            material_type = "organic_non_biodegradable"
        elif not is_organic and is_biodegradable:
            material_type = "inorganic_biodegradable"
        elif not is_organic and not is_biodegradable:
            material_type = "inorganic_non_biodegradable"
        else:
            material_type = "unknown"
        
        # Consensus score
        consensus_score = (waste_score + total_confidence) / 2
        
        # Uncertainty level
        confidence_std = np.std(confidence_scores) if len(confidence_scores) > 1 else 0
        if confidence_std > 0.3 or consensus_score < 0.4:
            uncertainty_level = "high"
        elif confidence_std > 0.15 or consensus_score < 0.6:
            uncertainty_level = "medium"
        else:
            uncertainty_level = "low"
        
        # Select best category
        if is_waste:
            if is_organic and 'food' in vision_desc:
                category = "food_waste"
            elif 'plastic' in vision_desc or 'bottle' in vision_desc:
                category = "plastic_waste"
            elif 'metal' in vision_desc or 'can' in vision_desc:
                category = "metal_waste"
            elif 'paper' in vision_desc:
                category = "paper_waste"
            else:
                category = "general_waste"
        else:
            category = "clean_surface"
        
        return {
            'category': category,
            'confidence': min(consensus_score, 0.95),
            'is_waste': is_waste,
            'is_surf': is_surf,
            'material_type': material_type,
            'biodegradable': is_biodegradable,
            'consensus_score': consensus_score,
            'uncertainty_level': uncertainty_level
        }
    
    def analyze_frame_ultra(self, frame):
        """Ultra-advanced 3x3 grid analysis"""
        height, width = frame.shape[:2]
        
        cell_height = height // self.grid_size
        cell_width = width // self.grid_size
        
        detections = []
        
        print(f"🔍 Analyzing {self.grid_size}x{self.grid_size} grid with ultra-advanced AI...")
        
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                y1 = i * cell_height
                y2 = min((i + 1) * cell_height, height)
                x1 = j * cell_width
                x2 = min((j + 1) * cell_width, width)
                
                if (y2 - y1) < 30 or (x2 - x1) < 30:
                    continue
                
                cell = frame[y1:y2, x1:x2]
                print(f"  Processing cell ({i},{j})...")
                
                detection = self.create_consensus_detection(cell, (i, j))
                
                if detection and detection.confidence > self.confidence_threshold:
                    detection.bbox = (x1, y1, x2, y2)
                    detections.append(detection)
        
        print(f"✅ Found {len(detections)} objects with high confidence")
        return detections
    
    def get_ultra_summary(self, detections):
        """Generate ultra-comprehensive summary"""
        if not detections:
            return {
                'total_objects': 0, 'waste_objects': 0, 'clean_surfaces': 0,
                'organic_biodegradable': 0, 'organic_non_biodegradable': 0,
                'inorganic_biodegradable': 0, 'inorganic_non_biodegradable': 0,
                'high_uncertainty': 0, 'avg_consensus': 0.0,
                'model_agreement': 'N/A'
            }
        
        waste_objects = [d for d in detections if d.is_waste]
        surface_objects = [d for d in detections if d.is_surf]
        high_uncertainty = [d for d in detections if d.uncertainty_level == 'high']
        
        # Material type counts
        material_counts = Counter([d.material_type for d in detections])
        
        # Model agreement analysis
        keras_confidences = [d.keras_confidence for d in detections if d.keras_confidence > 0]
        clip_confidences = [d.clip_confidence for d in detections if d.clip_confidence > 0]
        
        if keras_confidences and clip_confidences:
            correlation = np.corrcoef(keras_confidences[:len(clip_confidences)], 
                                    clip_confidences[:len(keras_confidences)])[0,1]
            if correlation > 0.7:
                model_agreement = "High"
            elif correlation > 0.4:
                model_agreement = "Medium"
            else:
                model_agreement = "Low"
        else:
            model_agreement = "Insufficient data"
        
        return {
            'total_objects': len(detections),
            'waste_objects': len(waste_objects),
            'clean_surfaces': len(surface_objects),
            'organic_biodegradable': material_counts.get('organic_biodegradable', 0),
            'organic_non_biodegradable': material_counts.get('organic_non_biodegradable', 0),
            'inorganic_biodegradable': material_counts.get('inorganic_biodegradable', 0),
            'inorganic_non_biodegradable': material_counts.get('inorganic_non_biodegradable', 0),
            'high_uncertainty': len(high_uncertainty),
            'avg_consensus': np.mean([d.consensus_score for d in detections]),
            'model_agreement': model_agreement,
            'avg_detection_time': np.mean(self.detection_times) if self.detection_times else 0
        }
    
    def draw_ultra_visualization(self, frame, detections):
        """Ultra-advanced visualization with all model insights"""
        height, width = frame.shape[:2]
        
        # Draw 3x3 grid
        cell_height = height // self.grid_size
        cell_width = width // self.grid_size
        
        for i in range(1, self.grid_size):
            cv2.line(frame, (i * cell_width, 0), (i * cell_width, height), (100, 100, 100), 2)
            cv2.line(frame, (0, i * cell_height), (width, i * cell_height), (100, 100, 100), 2)
        
        # Color mapping for material types
        material_colors = {
            'organic_biodegradable': (0, 255, 0),           # Bright Green
            'organic_non_biodegradable': (0, 165, 255),     # Orange
            'inorganic_biodegradable': (255, 255, 0),       # Yellow
            'inorganic_non_biodegradable': (0, 0, 255),     # Red
            'unknown': (128, 128, 128),                      # Gray
            'clean_surface': (255, 255, 255)                # White
        }
        
        # Draw each detection
        for idx, detection in enumerate(detections):
            x1, y1, x2, y2 = detection.bbox
            color = material_colors.get(detection.material_type, (128, 128, 128))
            
            # Border thickness based on uncertainty
            if detection.uncertainty_level == "high":
                thickness = 4
                border_color = (255, 165, 0)  # Orange for high uncertainty
                # Draw dashed border
                self._draw_dashed_rectangle(frame, (x1, y1), (x2, y2), border_color, thickness)
            elif detection.uncertainty_level == "medium":
                thickness = 3
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), thickness)  # Yellow
            else:
                thickness = 2
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            # Multi-line label with all information
            labels = [
                f"#{idx+1}: {detection.category}",
                f"{'WASTE' if detection.is_waste else 'CLEAN'} | {'SURF' if detection.is_surf else 'OBJ'}",
                f"{detection.material_type.replace('_', ' ').title()}",
                f"Bio: {'YES' if detection.biodegradable else 'NO'}",
                f"Conf: {detection.confidence:.0%} | Con: {detection.consensus_score:.0%}",
                f"K:{detection.keras_confidence:.0%} C:{detection.clip_confidence:.0%}",
                f"Unc: {detection.uncertainty_level.upper()}"
            ]
            
            # Background for labels
            label_height = len(labels) * 12 + 10
            cv2.rectangle(frame, (x1, y1 - label_height), (x1 + 180, y1), (0, 0, 0), -1)
            cv2.rectangle(frame, (x1, y1 - label_height), (x1 + 180, y1), color, 2)
            
            # Draw labels
            for i, label in enumerate(labels):
                y_pos = y1 - label_height + 12 + (i * 12)
                font_size = 0.3
                cv2.putText(frame, label, (x1 + 3, y_pos), 
                           cv2.FONT_HERSHEY_SIMPLEX, font_size, (255, 255, 255), 1)
            
            # Center indicator with material symbol
            center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
            
            # Material type symbol
            symbols = {
                'organic_biodegradable': '🌱',
                'organic_non_biodegradable': '🍃',
                'inorganic_biodegradable': '♻️',
                'inorganic_non_biodegradable': '🚫',
                'clean_surface': '✨'
            }
            
            symbol = symbols.get(detection.material_type, '❓')
            cv2.circle(frame, (center_x, center_y), 15, color, -1)
            cv2.putText(frame, str(idx + 1), (center_x - 5, center_y + 3), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        return frame
    
    def _draw_dashed_rectangle(self, frame, pt1, pt2, color, thickness):
        """Draw dashed rectangle for high uncertainty"""
        x1, y1 = pt1
        x2, y2 = pt2
        dash_length = 10
        
        # Top and bottom borders
        for i in range(x1, x2, dash_length * 2):
            cv2.line(frame, (i, y1), (min(i + dash_length, x2), y1), color, thickness)
            cv2.line(frame, (i, y2), (min(i + dash_length, x2), y2), color, thickness)
        
        # Left and right borders
        for i in range(y1, y2, dash_length * 2):
            cv2.line(frame, (x1, i), (x1, min(i + dash_length, y2)), color, thickness)
            cv2.line(frame, (x2, i), (x2, min(i + dash_length, y2)), color, thickness)
    
    def draw_ultra_summary_panel(self, frame, summary, mode="live"):
        """Draw ultra-comprehensive summary panel"""
        height, width = frame.shape[:2]
        
        # Large panel for all information
        panel_width = 350
        panel_height = 200
        
        # Background
        cv2.rectangle(frame, (width - panel_width - 10, 10), 
                     (width - 10, panel_height + 10), (0, 0, 0), -1)
        cv2.rectangle(frame, (width - panel_width - 10, 10), 
                     (width - 10, panel_height + 10), (255, 255, 255), 3)
        
        y_offset = 30
        font_scale = 0.35
        
        # Title
        title = f"🤖 ULTRA-ADVANCED AI DETECTION ({mode.upper()})"
        cv2.putText(frame, title, (width - panel_width + 5, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1)
        y_offset += 20
        
        # Object counts
        cv2.putText(frame, f"Total Objects: {summary['total_objects']}/9", 
                   (width - panel_width + 5, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1)
        y_offset += 15
        
        cv2.putText(frame, f"🗑️ Waste: {summary['waste_objects']} | ✨ Clean: {summary['clean_surfaces']}", 
                   (width - panel_width + 5, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale - 0.05, (255, 200, 100), 1)
        y_offset += 18
        
        # Material breakdown
        cv2.putText(frame, "MATERIAL ANALYSIS:", 
                   (width - panel_width + 5, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale - 0.05, (200, 200, 200), 1)
        y_offset += 12
        
        material_info = [
            (f"🌱 Organic+Bio: {summary['organic_biodegradable']}", (0, 255, 0)),
            (f"🍃 Organic: {summary['organic_non_biodegradable']}", (0, 165, 255)),
            (f"♻️ Inorg+Bio: {summary['inorganic_biodegradable']}", (255, 255, 0)),
            (f"🚫 Inorganic: {summary['inorganic_non_biodegradable']}", (0, 0, 255))
        ]
        
        for text, color in material_info:
            cv2.putText(frame, text, (width - panel_width + 10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale - 0.1, color, 1)
            y_offset += 10
        
        y_offset += 8
        
        # AI Performance metrics
        cv2.putText(frame, "AI PERFORMANCE:", 
                   (width - panel_width + 5, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale - 0.05, (200, 200, 200), 1)
        y_offset += 12
        
        cv2.putText(frame, f"Avg Consensus: {summary['avg_consensus']:.0%}", 
                   (width - panel_width + 10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale - 0.1, (100, 255, 255), 1)
        y_offset += 10
        
        cv2.putText(frame, f"Model Agreement: {summary['model_agreement']}", 
                   (width - panel_width + 10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale - 0.1, (255, 100, 255), 1)
        y_offset += 10
        
        cv2.putText(frame, f"High Uncertainty: {summary['high_uncertainty']}", 
                   (width - panel_width + 10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale - 0.1, (255, 165, 0), 1)
        y_offset += 10
        
        cv2.putText(frame, f"Avg Time: {summary['avg_detection_time']*1000:.0f}ms", 
                   (width - panel_width + 10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale - 0.1, (0, 255, 0), 1)
        
        return frame
    
    def print_ultra_analysis(self, detections, summary, mode="Frame"):
        """Print comprehensive ultra analysis"""
        print(f"\n{'='*80}")
        print(f"🤖 ULTRA-ADVANCED MULTI-AI WASTE DETECTION ANALYSIS ({mode.upper()})")
        print(f"{'='*80}")
        
        print(f"📊 DETECTION SUMMARY:")
        print(f"   Grid Analysis: 3x3 (max 9 objects)")
        print(f"   Objects Found: {summary['total_objects']}")
        print(f"   🗑️ Waste Objects: {summary['waste_objects']}")
        print(f"   ✨ Clean Surfaces: {summary['clean_surfaces']}")
        print(f"   ❓ High Uncertainty: {summary['high_uncertainty']}")
        
        print(f"\n🧬 MATERIAL CLASSIFICATION:")
        print(f"   🌱 Organic + Biodegradable: {summary['organic_biodegradable']}")
        print(f"   🍃 Organic + Non-Biodegradable: {summary['organic_non_biodegradable']}")
        print(f"   ♻️ Inorganic + Biodegradable: {summary['inorganic_biodegradable']}")
        print(f"   🚫 Inorganic + Non-Biodegradable: {summary['inorganic_non_biodegradable']}")
        
        print(f"\n🤖 AI PERFORMANCE METRICS:")
        print(f"   Average Consensus Score: {summary['avg_consensus']:.1%}")
        print(f"   Model Agreement Level: {summary['model_agreement']}")
        print(f"   Average Detection Time: {summary['avg_detection_time']*1000:.1f}ms")
        
        if detections:
            print(f"\n🔍 DETAILED OBJECT ANALYSIS:")
            for i, detection in enumerate(detections):
                print(f"   Object #{i+1} - Grid({detection.grid_position[0]},{detection.grid_position[1]}):")
                print(f"      Category: {detection.category}")
                print(f"      Waste: {'YES' if detection.is_waste else 'NO'} | Surface: {'YES' if detection.is_surf else 'NO'}")
                print(f"      Material: {detection.material_type}")
                print(f"      Biodegradable: {'YES' if detection.biodegradable else 'NO'}")
                print(f"      Confidence: {detection.confidence:.1%} | Consensus: {detection.consensus_score:.1%}")
                print(f"      Keras: {detection.keras_confidence:.1%} | CLIP: {detection.clip_confidence:.1%}")
                print(f"      Uncertainty: {detection.uncertainty_level.upper()}")
                print(f"      Vision Description: {detection.vision_description[:50]}...")
                if detection.llama_reasoning and len(detection.llama_reasoning) > 5:
                    print(f"      LLM Reasoning: {detection.llama_reasoning[:60]}...")
                print()
        
        print(f"{'='*80}")
    
    def run_live_detection(self, camera_index=0):
        """Run ultra-advanced live detection"""
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            print(f"❌ Could not open camera {camera_index}")
            return False
        
        # Optimize camera settings
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 720)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        print("🎥 ULTRA-ADVANCED LIVE DETECTION STARTED")
        print("🤖 Using Keras + CLIP + FAISS + LLM + Vision Models")
        print("\nControls:")
        print("  'q' - Quit")
        print("  'c' - Capture and analyze frame")
        print("  's' - Show detailed summary")
        print("  SPACE - Pause/Resume")
        
        frame_count = 0
        fps_counter = deque(maxlen=30)
        last_time = time.time()
        paused = False
        processing_interval = 10  # Process every 10th frame for live mode
        
        current_detections = []
        current_summary = self.get_ultra_summary([])
        
        try:
            while True:
                if not paused:
                    ret, frame = cap.read()
                    if not ret:
                        print("❌ Could not read frame")
                        break
                    
                    # Calculate FPS
                    current_time = time.time()
                    if last_time > 0:
                        fps = 1.0 / (current_time - last_time)
                        fps_counter.append(fps)
                    last_time = current_time
                    
                    # Process frame less frequently for live mode
                    if frame_count % processing_interval == 0:
                        print(f"🔄 Processing frame {frame_count} with ultra AI...")
                        current_detections = self.analyze_frame_ultra(frame)
                        current_summary = self.get_ultra_summary(current_detections)
                    
                    # Draw visualization
                    display_frame = self.draw_ultra_visualization(frame, current_detections)
                    display_frame = self.draw_ultra_summary_panel(display_frame, current_summary, "live")
                    
                    # Add performance info
                    if fps_counter:
                        avg_fps = np.mean(fps_counter)
                        cv2.putText(display_frame, f"FPS: {avg_fps:.1f}", 
                                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    
                    frame_count += 1
                else:
                    display_frame = frame
                    cv2.putText(display_frame, "⏸️ PAUSED - Press SPACE to resume", 
                               (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
                # Control instructions
                cv2.putText(display_frame, "Q:Quit | C:Capture | S:Summary | SPACE:Pause", 
                           (10, display_frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                
                cv2.imshow('🤖 Ultra-Advanced AI Waste Detection', display_frame)
                
                # Handle keys
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('c'):
                    print("\n📸 CAPTURING FRAME FOR ULTRA ANALYSIS...")
                    self.capture_and_analyze_ultra(frame)
                elif key == ord('s'):
                    self.print_ultra_analysis(current_detections, current_summary, "Live")
                elif key == ord(' '):
                    paused = not paused
                    print(f"{'⏸️ Paused' if paused else '▶️ Resumed'}")
                
        except KeyboardInterrupt:
            print("\n🛑 Interrupted by user")
        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("🔚 Ultra-advanced detection stopped")
        
        return True
    
    def capture_and_analyze_ultra(self, frame):
        """Ultra-comprehensive frame analysis"""
        print("🔍 ULTRA-ADVANCED FRAME ANALYSIS STARTING...")
        start_time = time.time()
        
        # Full ultra analysis
        detections = self.analyze_frame_ultra(frame)
        summary = self.get_ultra_summary(detections)
        
        # Create visualization
        result_frame = self.draw_ultra_visualization(frame.copy(), detections)
        result_frame = self.draw_ultra_summary_panel(result_frame, summary, "capture")
        
        # Save results
        timestamp = int(time.time())
        filename = f"ultra_analysis_{timestamp}.jpg"
        cv2.imwrite(filename, result_frame)
        
        # Save detailed analysis data
        analysis_data = {
            'timestamp': timestamp,
            'summary': summary,
            'detections': [
                {
                    'category': d.category,
                    'confidence': d.confidence,
                    'is_waste': d.is_waste,
                    'is_surf': d.is_surf,
                    'material_type': d.material_type,
                    'biodegradable': d.biodegradable,
                    'grid_position': d.grid_position,
                    'keras_confidence': d.keras_confidence,
                    'clip_confidence': d.clip_confidence,
                    'vision_description': d.vision_description,
                    'llama_reasoning': d.llama_reasoning,
                    'consensus_score': d.consensus_score,
                    'uncertainty_level': d.uncertainty_level
                }
                for d in detections
            ],
            'analysis_time': time.time() - start_time
        }
        
        json_filename = f"ultra_analysis_data_{timestamp}.json"
        with open(json_filename, 'w') as f:
            json.dump(analysis_data, f, indent=2, default=str)
        
        print(f"💾 Saved: {filename} and {json_filename}")
        print(f"⏱️ Total analysis time: {time.time() - start_time:.2f} seconds")
        
        # Print detailed analysis
        self.print_ultra_analysis(detections, summary, "Captured Frame")
        
        return result_frame, summary

def main():
    """Main function for ultra-advanced detection system"""
    print("🤖 ULTRA-ADVANCED MULTI-AI WASTE DETECTION SYSTEM")
    print("=" * 70)
    print("🚀 Combining Keras + CLIP + FAISS + LLM + Vision Models")
    print("🔬 3x3 Grid Analysis (0-9 objects max)")
    print("🧬 Advanced Material Classification")
    print("🤖 Multi-Model Consensus Algorithm")
    
    # Check dependencies
    missing_deps = []
    
    try:
        import torch
        import clip
        from keras.models import load_model
        print("✅ Core AI libraries available")
    except ImportError as e:
        missing_deps.append(f"Core libraries: {e}")
    
    if not FAISS_AVAILABLE:
        missing_deps.append("FAISS: pip install faiss-cpu")
    
    if not TRANSFORMERS_AVAILABLE:
        missing_deps.append("Transformers: pip install transformers")
    
    if not SENTENCE_TRANSFORMERS_AVAILABLE:
        missing_deps.append("Sentence Transformers: pip install sentence-transformers")
    
    if missing_deps:
        print("\n⚠️ Some advanced features unavailable:")
        for dep in missing_deps:
            print(f"  - {dep}")
        print("\n📦 For full functionality, install:")
        print("pip install torch transformers sentence-transformers faiss-cpu")
        
        response = input("\nContinue with available features? (y/n): ")
        if response.lower() != 'y':
            return
    
    # Check required files
    if not os.path.exists("keras_Model.h5"):
        print("❌ keras_Model.h5 not found!")
        return
    
    if not os.path.exists("labels.txt"):
        print("❌ labels.txt not found!")
        return
    
    # Initialize ultra detector
    print("\n🔧 Initializing ultra-advanced detector...")
    try:
        detector = UltraAdvancedWasteDetector()
    except Exception as e:
        print(f"❌ Initialization failed: {e}")
        return
    
    # Check cameras
    print("\n📹 Checking cameras...")
    available_cameras = []
    for i in range(3):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                available_cameras.append(i)
                print(f"  ✅ Camera {i}: {frame.shape[1]}x{frame.shape[0]}")
            cap.release()
    
    if not available_cameras:
        print("❌ No cameras found!")
        return
    
    camera_index = available_cameras[0]
    
    print(f"\n🎯 ULTRA-ADVANCED FEATURES ACTIVE:")
    print("  🧠 Keras Model: Trained classification")
    print("  👁️ CLIP Model: Visual-semantic understanding")
    print("  🔍 FAISS: Fast similarity search")
    print("  🤖 LLM: Advanced reasoning")
    print("  📝 Vision-Language: Image descriptions")
    print("  🎯 Multi-Model Consensus: Maximum accuracy")
    print("  📊 3x3 Grid Analysis: Up to 9 objects")
    print("  🧬 Advanced Material Classification")
    
    # Mode selection
    print(f"\n🎮 SELECT MODE:")
    print("1. Live Detection (real-time)")
    print("2. Frame Analysis (capture & analyze)")
    
    try:
        choice = input("Choose mode (1 or 2): ").strip()
        
        if choice == "1":
            print(f"\n🚀 Starting live ultra-advanced detection...")
            detector.run_live_detection(camera_index)
        else:
            print(f"\n📸 Frame analysis mode")
            print("Starting camera for frame capture...")
            
            cap = cv2.VideoCapture(camera_index)
            if cap.isOpened():
                while True:
                    ret, frame = cap.read()
                    if ret:
                        cv2.imshow('Press C to capture, Q to quit', frame)
                        key = cv2.waitKey(1) & 0xFF
                        if key == ord('c'):
                            detector.capture_and_analyze_ultra(frame)
                        elif key == ord('q'):
                            break
                cap.release()
                cv2.destroyAllWindows()
            
    except KeyboardInterrupt:
        print("\n🛑 Stopped by user")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()