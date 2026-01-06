#!/usr/bin/env python3
"""
Meditron AI Inference Service
Handles medical AI analysis using Meditron-70Bmodel
Processes structured triage data and returns clinical insights
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from llama_cpp import Llama
import asyncio
import logging
import os
import json
from datetime import datetime
import hashlib
import time
import re
import glob
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Meditron AI Inference Service",
    description="Medical AI analysis using Meditron-70B model",
    version="1.0.0"
)

# Global model variables
tokenizer = None
model = None
medical_pipeline = None
llama_model = None
model_loaded = False
model_loading = False

# Configuration with 70B model support
MODEL_NAME = os.getenv('MEDITRON_MODEL_NAME', 'hoangtrung1801/meditron-clinical-sum-gguf')  # Default small model
LOCAL_GGUF_PATH = os.getenv('MEDITRON_GGUF_PATH')
TOKENIZER_SOURCE = os.getenv('MEDITRON_TOKENIZER_PATH', os.getenv('MEDITRON_TOKENIZER_NAME', 'epfl-llm/meditron-7b'))
LOCAL_ONLY = os.getenv('MEDITRON_LOCAL_ONLY', '').lower() in ('1', 'true', 'yes')
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Detect model size for dynamic configuration
IS_70B_MODEL = any(x in MODEL_NAME.lower() for x in ['70b', '70-b', 'large'])
IS_LARGE_MODEL = IS_70B_MODEL or any(x in MODEL_NAME.lower() for x in ['13b', '30b', '65b'])

# Dynamic configuration based on model size
if IS_70B_MODEL:
    # 70B model optimized settings
    MAX_LENGTH = int(os.getenv('MAX_LENGTH', '50'))  # Reduced for 70B efficiency
    TEMPERATURE = float(os.getenv('TEMPERATURE', '0.2'))  # Lower for consistency
    TOP_P = float(os.getenv('TOP_P', '0.9'))  # Higher for better quality
    TOP_K = int(os.getenv('TOP_K', '50'))  # Increased for 70B vocabulary
    GENERATION_TIMEOUT = int(os.getenv('GENERATION_TIMEOUT', '30'))  # Longer for 70B
    MAX_CONCURRENT_REQUESTS = int(os.getenv('MAX_CONCURRENT_REQUESTS', '2'))  # Reduced for memory
    N_CTX = int(os.getenv('N_CTX', '512'))  # Larger context for 70B
    N_BATCH = int(os.getenv('N_BATCH', '64'))  # Smaller batches for memory
    N_THREADS = int(os.getenv('N_THREADS', '8'))  # More threads for 70B
    N_GPU_LAYERS = int(os.getenv('N_GPU_LAYERS', '80'))  # Most layers on GPU
elif IS_LARGE_MODEL:
    # Medium model settings
    MAX_LENGTH = int(os.getenv('MAX_LENGTH', '80'))
    TEMPERATURE = float(os.getenv('TEMPERATURE', '0.25'))
    TOP_P = float(os.getenv('TOP_P', '0.85'))
    TOP_K = int(os.getenv('TOP_K', '45'))
    GENERATION_TIMEOUT = int(os.getenv('GENERATION_TIMEOUT', '20'))
    MAX_CONCURRENT_REQUESTS = int(os.getenv('MAX_CONCURRENT_REQUESTS', '3'))
    N_CTX = int(os.getenv('N_CTX', '384'))
    N_BATCH = int(os.getenv('N_BATCH', '96'))
    N_THREADS = int(os.getenv('N_THREADS', '6'))
    N_GPU_LAYERS = int(os.getenv('N_GPU_LAYERS', '40'))
else:
    # Small model settings (current optimized)
    MAX_LENGTH = int(os.getenv('MAX_LENGTH', '100'))
    TEMPERATURE = float(os.getenv('TEMPERATURE', '0.3'))
    TOP_P = float(os.getenv('TOP_P', '0.8'))
    TOP_K = int(os.getenv('TOP_K', '40'))
    GENERATION_TIMEOUT = int(os.getenv('GENERATION_TIMEOUT', '60'))  # Increased timeout for actual AI generation
    MAX_CONCURRENT_REQUESTS = int(os.getenv('MAX_CONCURRENT_REQUESTS', '5'))
    N_CTX = int(os.getenv('N_CTX', '1024'))  # Increased context for better processing
    N_BATCH = int(os.getenv('N_BATCH', '32'))  # Reduced for CPU efficiency
    N_THREADS = int(os.getenv('N_THREADS', '8'))  # Use all available cores
    N_GPU_LAYERS = int(os.getenv('N_GPU_LAYERS', '-1'))  # All layers on GPU

# Memory and performance settings
USE_MMAP = os.getenv('USE_MMAP', 'true').lower() == 'true'
USE_MLOCK = os.getenv('USE_MLOCK', 'false').lower() == 'true'  # Generally false for flexibility
OFFLOAD_KQV = os.getenv('OFFLOAD_KQV', 'true' if IS_70B_MODEL else 'false').lower() == 'true'
LOW_VRAM = os.getenv('LOW_VRAM', 'false').lower() == 'true'

# Initialize ThreadPoolExecutor after configuration
executor = ThreadPoolExecutor(max_workers=MAX_CONCURRENT_REQUESTS)

# Pydantic Models
class TriageAnalysisRequest(BaseModel):
    triage_id: str
    patient_data: Dict[str, Any]
    
class MedicalInsight(BaseModel):
    category: str  # diagnosis, risk_assessment, recommendations, etc.
    confidence_score: float  # 0.0 to 1.0
    content: str
    reasoning: str
    
class TriageAnalysisResponse(BaseModel):
    triage_id: str
    analysis_id: str
    model_version: str
    processing_time_seconds: float
    insights: List[MedicalInsight]
    priority_score: int  # 1-10
    urgency_level: str  # low, medium, high, critical
    recommended_actions: List[str]
    differential_diagnoses: List[Dict[str, Any]]
    clinical_notes: str
    confidence_metrics: Dict[str, float]

# Medical prompts and templates
MEDICAL_ANALYSIS_PROMPT = """Patient has {main_complaint}. What's the most important triage question to ask next?"""

RISK_ASSESSMENT_PROMPT = """Based on this patient presentation, assess the medical risk level:

Patient: {main_complaint}, {severity} severity, {progression} over {duration}
Associated symptoms: {associated_symptoms}

Provide a risk score (1-10) and justify your assessment based on:
- Symptom severity and progression
- Potential for rapid deterioration  
- Need for immediate medical attention
- Clinical red flags present

Risk Score: [1-10]
Justification: [Brief clinical reasoning]"""

TRIAGE_DECISION_PROMPT = """As a medical triage specialist, determine the appropriate care pathway:

Patient presentation: {main_complaint}
Severity: {severity}, Duration: {duration}, Progression: {progression}

Recommend ONE of:
1. Emergency Department (immediate)
2. Urgent Care (within 4 hours)
3. GP Appointment (within 24-48 hours)
4. Routine Care (within 1-2 weeks)
5. Self-Care with monitoring

Provide brief reasoning for your triage decision."""

def _normalize_env_path(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    cleaned = value.strip()
    cleaned = cleaned.replace("\n", "").replace("\r", "").replace("\t", "")
    cleaned = re.sub(r"/\s+", "/", cleaned)
    return cleaned or None

def _hf_cache_dir() -> str:
    hf_home = os.getenv("HF_HOME")
    if hf_home:
        return os.path.join(hf_home, "hub")
    return os.path.expanduser("~/.cache/huggingface/hub")

def _guess_cached_gguf(repo_id: str, filename: str) -> Optional[str]:
    if "/" not in repo_id:
        return None
    owner, repo = repo_id.split("/", 1)
    repo_dir = f"models--{owner}--{repo}"
    base = os.path.join(_hf_cache_dir(), repo_dir, "snapshots")
    candidates = glob.glob(os.path.join(base, "*", filename))
    if not candidates:
        return None
    candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return candidates[0]

async def lazy_load_model():
    """Load model on first request - lazy loading for faster startup"""
    global tokenizer, model, medical_pipeline, llama_model, model_loaded, model_loading
    
    if model_loaded:
        return
    
    if model_loading:
        # Wait for model to load if another request is already loading
        while model_loading and not model_loaded:
            await asyncio.sleep(0.1)
        return
    
    model_loading = True
    try:
        logger.info(f"Lazy loading Meditron model: {MODEL_NAME}")
        await load_model()
    finally:
        model_loading = False

async def load_model():
    """Load Meditron model and tokenizer"""
    global tokenizer, model, medical_pipeline, llama_model, model_loaded
    
    try:
        logger.info(f"Loading Meditron model: {MODEL_NAME}")
        
        model_name = MODEL_NAME
        local_gguf_path = _normalize_env_path(LOCAL_GGUF_PATH)
        tokenizer_source = _normalize_env_path(TOKENIZER_SOURCE) or "epfl-llm/meditron-7b"
        if not local_gguf_path and os.path.isfile(model_name):
            local_gguf_path = model_name
        if not local_gguf_path and "gguf" in model_name.lower():
            local_gguf_path = _guess_cached_gguf(model_name, "unsloth.Q4_K_M.gguf")
            if local_gguf_path:
                logger.info(f"Found cached GGUF model: {local_gguf_path}")
        
        # Check if it's a GGUF model
        if "gguf" in model_name.lower() or local_gguf_path:
            logger.info("Loading GGUF model with llama-cpp-python")
            
            # Load tokenizer from the original model for text preprocessing
            logger.info(f"Loading tokenizer from {tokenizer_source} for text processing")
            tokenizer_kwargs = {"local_files_only": True} if LOCAL_ONLY else {}
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, **tokenizer_kwargs)
            
            # Load GGUF model using the correct API
            try:
                if local_gguf_path:
                    logger.info(f"Loading GGUF model from local path: {local_gguf_path}")
                    llama_model = Llama(
                        model_path=local_gguf_path,
                        n_ctx=N_CTX,  # Dynamic context size based on model
                        n_batch=N_BATCH,  # Dynamic batch size for efficiency
                        n_threads=N_THREADS,  # Optimal thread count for model size
                        verbose=False,
                        n_gpu_layers=1,  # Enable Metal GPU on Mac for partial acceleration
                        use_mlock=USE_MLOCK,  # Configurable memory locking
                        use_mmap=USE_MMAP,  # Memory mapping for access
                        offload_kqv=OFFLOAD_KQV,  # KQV offloading for 70B
                        low_vram=LOW_VRAM,  # Low VRAM mode if needed
                    )
                else:
                    if LOCAL_ONLY:
                        raise FileNotFoundError("Local GGUF model not found; set MEDITRON_GGUF_PATH or disable MEDITRON_LOCAL_ONLY.")
                    logger.info("Loading GGUF model with Llama.from_pretrained()")
                    llama_model = Llama.from_pretrained(
                        repo_id=model_name,
                        filename="unsloth.Q4_K_M.gguf",
                        n_ctx=N_CTX,  # Dynamic context size based on model
                        n_batch=N_BATCH,  # Dynamic batch size for efficiency
                        n_threads=N_THREADS,  # Optimal thread count for model size
                        verbose=False,
                        n_gpu_layers=1,  # Enable Metal GPU on Mac for partial acceleration
                        use_mlock=USE_MLOCK,  # Configurable memory locking
                        use_mmap=USE_MMAP,  # Memory mapping for access
                        offload_kqv=OFFLOAD_KQV,  # KQV offloading for 70B
                        low_vram=LOW_VRAM,  # Low VRAM mode if needed
                    )
                
                model_loaded = True
                logger.info("GGUF Meditron model loaded successfully with llama-cpp-python")
                
            except Exception as e:
                logger.error(f"Failed to load GGUF model: {e}")
                logger.info("Falling back to standard model loading")
                raise
        
        else:
            # Standard Transformers loading for non-GGUF models
            logger.info("Loading standard model with Transformers")
            
            tokenizer_kwargs = {"local_files_only": True} if LOCAL_ONLY else {}
            tokenizer = AutoTokenizer.from_pretrained(model_name, **tokenizer_kwargs)
            
            if DEVICE == "cuda":
                model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    low_cpu_mem_usage=True,
                    **tokenizer_kwargs
                )
            else:
                model = AutoModelForCausalLM.from_pretrained(model_name, **tokenizer_kwargs)
                
            # Create text generation pipeline
            medical_pipeline = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                device=0 if DEVICE == "cuda" else -1,
                torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32
            )
            
            model_loaded = True
            logger.info("Standard Meditron model loaded successfully")
        
    except Exception as e:
        logger.error(f"Failed to load Meditron model: {e}")
        model_loaded = False
        raise

def generate_medical_analysis(prompt: str, max_length: int = MAX_LENGTH) -> str:
    """Generate medical analysis using Meditron model with timeout"""
    import signal
    
    def timeout_handler(signum, frame):
        raise TimeoutError(f"Generation timed out after {GENERATION_TIMEOUT} seconds")
    
    try:
        if not model_loaded:
            raise Exception("Model not loaded")
        
        # Set up timeout
        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(GENERATION_TIMEOUT)
        
        # Use GGUF model if loaded
        if llama_model is not None:
            logger.info("Generating with GGUF model")
            
            # Use simple text completion instead of chat format
            full_prompt = f"Medical Triage Assistant: {prompt}\n\nAnswer:"
            
            response = llama_model(
                full_prompt,
                max_tokens=50,  # Increased for better responses
                temperature=TEMPERATURE,
                top_p=TOP_P,
                top_k=TOP_K,
                stop=["\n\n", "User:", "Question:"],  # Less aggressive stops
                echo=False  # Don't echo the prompt
            )
            
            analysis = response['choices'][0]['text'].strip()
            
            # Clear timeout
            signal.alarm(0)
            return analysis
        
        # Use standard Transformers model
        elif medical_pipeline is not None:
            logger.info("Generating with Transformers model")
            
            response = medical_pipeline(
                prompt,
                max_length=max_length,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                num_return_sequences=1
            )
            
            generated_text = response[0]['generated_text']
            # Extract only the new generated content (remove the prompt)
            analysis = generated_text[len(prompt):].strip()
            return analysis
            
        else:
            raise Exception("No model available for generation")
        
    except TimeoutError as e:
        logger.error(f"Generation timeout: {e}")
        # Return a simple fallback question for timeout cases
        return "How long have you had this symptom?"
    except Exception as e:
        logger.error(f"Error generating medical analysis: {e}")
        # Clear timeout in case of other errors
        try:
            signal.alarm(0)
        except:
            pass
        # Return a simple fallback question
        return "How long have you had this symptom?"
    finally:
        # Ensure timeout is always cleared
        try:
            signal.alarm(0)
        except:
            pass

def calculate_clinical_confidence(analysis_text: str, triage_data: Dict, risk_score: int, processing_time: float) -> Dict[str, float]:
    """
    Calculate evidence-based confidence scores for medical assessments
    Based on clinical validation criteria and data quality metrics
    """
    
    # Data Completeness Score (0.0-1.0)
    essential_fields = ["main_complaint", "severity", "duration"]
    optional_fields = ["progression", "associated_symptoms", "age", "medical_history", "gender"]
    
    essential_provided = sum(1 for field in essential_fields if triage_data.get(field))
    optional_provided = sum(1 for field in optional_fields if triage_data.get(field))
    
    data_completeness = (essential_provided / len(essential_fields)) * 0.8 + \
                       (optional_provided / len(optional_fields)) * 0.2
    
    # Symptom Specificity Score (0.0-1.0)
    main_complaint = triage_data.get("main_complaint", "").lower()
    
    # High-specificity symptoms (clear clinical indicators)
    high_specificity = [
        "chest pain", "severe headache", "difficulty breathing", "shortness of breath",
        "severe abdominal pain", "loss of consciousness", "severe bleeding",
        "stroke symptoms", "heart attack symptoms"
    ]
    
    # Medium-specificity symptoms
    medium_specificity = [
        "neck pain", "back pain", "joint pain", "fever", "nausea", "vomiting",
        "dizziness", "fatigue", "headache"
    ]
    
    # Low-specificity symptoms (vague complaints)
    low_specificity = [
        "pain", "discomfort", "feeling unwell", "not feeling right", "tired"
    ]
    
    if any(symptom in main_complaint for symptom in high_specificity):
        symptom_specificity = 0.95
    elif any(symptom in main_complaint for symptom in medium_specificity):
        symptom_specificity = 0.75
    elif any(symptom in main_complaint for symptom in low_specificity):
        symptom_specificity = 0.45
    else:
        symptom_specificity = 0.60  # Unknown/other symptoms
    
    # Model Response Quality Score (0.0-1.0) with timeout detection
    response_length = len(analysis_text.strip())
    is_timeout_fallback = analysis_text.strip() == "How long have you had this symptom?"
    
    if is_timeout_fallback:
        model_quality = 0.1  # Very low for timeout fallback
        logger.warning(f"Timeout fallback detected: {analysis_text}")
    elif response_length < 15:  # Too brief
        model_quality = 0.2
        logger.warning(f"Very short response - length: {response_length}")
    elif response_length < 60:  # Medical triage appropriate length
        model_quality = 0.9  # High quality for proper medical responses
    elif response_length < 150:  # Good detailed response
        model_quality = 0.95
    else:  # Potentially too verbose for triage
        model_quality = 0.8
    
    # Processing Time Penalty (faster = more confident, slower = less confident)
    if processing_time > 20:  # Timeout occurred
        time_penalty = 0.3
    elif processing_time > 15:  # Slow processing
        time_penalty = 0.7
    elif processing_time > 10:  # Normal processing
        time_penalty = 0.9
    else:  # Fast processing
        time_penalty = 1.0
    
    # Clinical Risk Consistency Check
    severity = triage_data.get("severity", "").lower()
    severity_risk_mapping = {
        "mild": (1, 3),
        "moderate": (4, 6),
        "severe": (7, 10)
    }
    
    expected_range = severity_risk_mapping.get(severity, (1, 10))
    risk_consistency = 1.0 if expected_range[0] <= risk_score <= expected_range[1] else 0.6
    
    # Red Flag Detection (high-risk symptoms that increase confidence)
    red_flags = [
        "chest pain", "difficulty breathing", "severe headache", "confusion",
        "unconscious", "severe bleeding", "stroke", "heart attack"
    ]
    
    red_flag_present = any(flag in main_complaint for flag in red_flags)
    red_flag_modifier = 1.1 if red_flag_present else 1.0
    
    # Calculate Individual Confidence Scores
    
    # Risk Assessment Confidence (most reliable component)
    risk_confidence = min((data_completeness * 0.3 + 
                          symptom_specificity * 0.4 + 
                          risk_consistency * 0.3) * red_flag_modifier, 1.0)
    
    # Diagnosis Confidence (lower due to AI limitations)
    diagnosis_confidence = min((symptom_specificity * 0.5 + 
                               model_quality * 0.3 + 
                               data_completeness * 0.2) * time_penalty, 1.0)
    
    # Recommendation Confidence (based on clinical protocols)
    recommendation_confidence = min((risk_confidence * 0.6 + 
                                    data_completeness * 0.4), 1.0)
    
    # Overall Confidence (weighted average with safety bias)
    overall_confidence = (risk_confidence * 0.4 + 
                         diagnosis_confidence * 0.3 + 
                         recommendation_confidence * 0.3) * 0.95  # Safety margin
    
    # Medical Safety Caps (never exceed these limits for safety)
    if red_flag_present:
        # Cap confidence for high-risk cases to ensure human review
        diagnosis_confidence = min(diagnosis_confidence, 0.85)
        overall_confidence = min(overall_confidence, 0.80)
    
    if data_completeness < 0.6:
        # Cap all confidence if insufficient data
        all_scores = [risk_confidence, diagnosis_confidence, recommendation_confidence, overall_confidence]
        capped_scores = [min(score, 0.70) for score in all_scores]
        risk_confidence, diagnosis_confidence, recommendation_confidence, overall_confidence = capped_scores
    
    # Log confidence calculation for audit trail
    logger.info(f"Confidence calculation: data={data_completeness:.2f}, "
                f"symptom={symptom_specificity:.2f}, model={model_quality:.2f}, "
                f"time_penalty={time_penalty:.2f}, risk_consistency={risk_consistency:.2f}")
    
    return {
        "overall_confidence": round(overall_confidence, 3),
        "diagnosis_confidence": round(diagnosis_confidence, 3),
        "risk_confidence": round(risk_confidence, 3),
        "recommendation_confidence": round(recommendation_confidence, 3),
        "data_completeness": round(data_completeness, 3),
        "symptom_specificity": round(symptom_specificity, 3),
        "model_response_quality": round(model_quality, 3)
    }

def validate_clinical_safety(triage_data: Dict, risk_score: int, confidence_metrics: Dict) -> List[str]:
    """
    Validate clinical safety and generate warnings for healthcare providers
    """
    warnings = []
    main_complaint = triage_data.get("main_complaint", "").lower()
    
    # Critical red flags requiring immediate attention
    critical_symptoms = [
        "chest pain", "difficulty breathing", "severe bleeding", "unconscious",
        "stroke symptoms", "heart attack", "severe headache with confusion"
    ]
    
    if any(symptom in main_complaint for symptom in critical_symptoms):
        warnings.append("⚠️ CRITICAL: Red flag symptoms detected - require immediate medical evaluation")
    
    # High risk score with low confidence
    if risk_score >= 7 and confidence_metrics["overall_confidence"] < 0.7:
        warnings.append("⚠️ HIGH RISK with LOW CONFIDENCE: Human clinical review strongly recommended")
    
    # Insufficient data warning
    if confidence_metrics.get("data_completeness", 0) < 0.6:
        warnings.append("⚠️ INCOMPLETE DATA: Additional patient information needed for reliable assessment")
    
    # Model response quality issues
    if confidence_metrics.get("model_response_quality", 0) < 0.5:
        warnings.append("⚠️ AI MODEL LIMITATION: Response quality insufficient - clinical override recommended")
    
    # Pediatric or geriatric considerations
    age = triage_data.get("age")
    if age and (int(age) < 18 or int(age) > 65):
        warnings.append(f"⚠️ SPECIAL POPULATION: Age {age} requires specialized clinical considerations")
    
    return warnings

def parse_medical_analysis(analysis_text: str, triage_data: Dict, processing_time: float = 0.0) -> TriageAnalysisResponse:
    """Parse and structure the medical analysis response with clinical-grade confidence scoring"""
    try:
        # Extract key information from the generated text
        insights = []
        
        # Calculate risk score first
        risk_score = extract_risk_score(analysis_text, triage_data)
        urgency_level = determine_urgency_level(risk_score, triage_data)
        
        # Calculate evidence-based confidence metrics
        confidence_metrics = calculate_clinical_confidence(analysis_text, triage_data, risk_score, processing_time)
        
        # Generate clinical safety warnings
        safety_warnings = validate_clinical_safety(triage_data, risk_score, confidence_metrics)
        
        # Clinical Assessment (only if meaningful content detected)
        if "clinical assessment" in analysis_text.lower() or "diagnosis" in analysis_text.lower():
            insights.append(MedicalInsight(
                category="clinical_assessment",
                confidence_score=confidence_metrics["diagnosis_confidence"],
                content=extract_section(analysis_text, ["clinical assessment", "diagnosis"]),
                reasoning="Based on symptom pattern analysis and clinical guidelines"
            ))
        
        # Risk Assessment
        insights.append(MedicalInsight(
            category="risk_assessment",
            confidence_score=confidence_metrics["risk_confidence"],
            content=f"Risk level: {risk_score}/10 - {urgency_level} priority",
            reasoning=f"Clinical risk assessment based on severity mapping and symptom analysis"
        ))
        
        # Recommendations
        recommendations = extract_recommendations(analysis_text)
        insights.append(MedicalInsight(
            category="recommendations",
            confidence_score=confidence_metrics["recommendation_confidence"],
            content="; ".join(recommendations),
            reasoning="Based on evidence-based clinical protocols and triage guidelines"
        ))
        
        # Add safety warnings as insights
        if safety_warnings:
            insights.append(MedicalInsight(
                category="safety_warnings",
                confidence_score=0.95,  # High confidence in safety warnings
                content="; ".join(safety_warnings),
                reasoning="Clinical safety validation and risk mitigation"
            ))
        
        # Generate differential diagnoses
        differential_diagnoses = generate_differential_diagnoses(triage_data, analysis_text)
        
        analysis_id = generate_analysis_id(triage_data["triage_id"])
        
        # Add audit trail to clinical notes
        audit_info = f"[Confidence: Overall={confidence_metrics['overall_confidence']:.2f}, " \
                    f"Data={confidence_metrics['data_completeness']:.2f}, " \
                    f"Response Quality={confidence_metrics['model_response_quality']:.2f}] "
        clinical_notes = audit_info + analysis_text[:400]
        
        return TriageAnalysisResponse(
            triage_id=triage_data["triage_id"],
            analysis_id=analysis_id,
            model_version=MODEL_NAME,
            processing_time_seconds=processing_time,
            insights=insights,
            priority_score=risk_score,
            urgency_level=urgency_level,
            recommended_actions=recommendations,
            differential_diagnoses=differential_diagnoses,
            clinical_notes=clinical_notes,
            confidence_metrics=confidence_metrics
        )
        
    except Exception as e:
        logger.error(f"Error parsing medical analysis: {e}")
        # Return safe fallback response with low confidence
        return TriageAnalysisResponse(
            triage_id=triage_data.get("triage_id", "ERROR"),
            analysis_id="ERROR-" + str(int(time.time())),
            model_version=MODEL_NAME,
            processing_time_seconds=processing_time,
            insights=[MedicalInsight(
                category="error",
                confidence_score=0.1,
                content="Analysis failed - human clinical review required",
                reasoning="System error occurred during medical analysis"
            )],
            priority_score=8,  # High priority due to error
            urgency_level="high",
            recommended_actions=["Immediate human clinical review required due to system error"],
            differential_diagnoses=[],
            clinical_notes=f"ERROR: {str(e)} - Requires manual clinical assessment",
            confidence_metrics={
                "overall_confidence": 0.1,
                "diagnosis_confidence": 0.1,
                "risk_confidence": 0.1,
                "recommendation_confidence": 0.1,
                "data_completeness": 0.0,
                "symptom_specificity": 0.0,
                "model_response_quality": 0.0
            }
        )

def extract_section(text: str, keywords: List[str]) -> str:
    """Extract a specific section from the analysis text"""
    text_lower = text.lower()
    for keyword in keywords:
        start = text_lower.find(keyword)
        if start != -1:
            # Find the end of the section (next major keyword or end of text)
            section_end = len(text)
            for end_keyword in ["recommendation", "conclusion", "summary"]:
                end = text_lower.find(end_keyword, start + len(keyword))
                if end != -1 and end < section_end:
                    section_end = end
            
            return text[start:section_end].strip()
    
    return text[:200]  # Fallback: return first 200 chars

def extract_risk_score(analysis_text: str, triage_data: Dict) -> int:
    """Extract or calculate risk score from analysis"""
    # Look for explicit risk score in the text
    import re
    risk_pattern = r'risk.*?(\d+).*?10'
    match = re.search(risk_pattern, analysis_text.lower())
    if match:
        return int(match.group(1))
    
    # Fallback: calculate based on severity and symptoms
    score = 1
    
    severity_map = {"mild": 2, "moderate": 5, "severe": 8}
    score += severity_map.get(triage_data.get("severity", "").lower(), 2)
    
    # High-risk symptoms increase score
    high_risk_symptoms = [
        "chest pain", "shortness of breath", "difficulty breathing",
        "severe headache", "confusion", "unconscious", "bleeding"
    ]
    
    main_complaint = triage_data.get("main_complaint", "").lower()
    for symptom in high_risk_symptoms:
        if symptom in main_complaint:
            score += 2
            break
    
    return min(max(score, 1), 10)

def determine_urgency_level(risk_score: int, triage_data: Dict) -> str:
    """Determine urgency level based on risk score and symptoms"""
    if risk_score >= 9:
        return "critical"
    elif risk_score >= 7:
        return "high" 
    elif risk_score >= 4:
        return "medium"
    else:
        return "low"

def extract_recommendations(analysis_text: str) -> List[str]:
    """Extract action recommendations from analysis"""
    recommendations = []
    
    text_lower = analysis_text.lower()
    
    # Common medical recommendations
    if "emergency" in text_lower or "911" in text_lower:
        recommendations.append("Seek immediate emergency care")
    elif "urgent" in text_lower:
        recommendations.append("Seek urgent medical attention within 4 hours")
    elif "doctor" in text_lower or "physician" in text_lower:
        recommendations.append("Schedule appointment with primary care physician")
    
    if "monitor" in text_lower:
        recommendations.append("Monitor symptoms closely")
    
    if "medication" in text_lower:
        recommendations.append("Review current medications with healthcare provider")
    
    # Default recommendation if none found
    if not recommendations:
        recommendations.append("Follow up with healthcare provider for further evaluation")
    
    return recommendations

def generate_differential_diagnoses(triage_data: Dict, analysis_text: str) -> List[Dict[str, Any]]:
    """Generate differential diagnoses based on symptoms"""
    diagnoses = []
    
    main_complaint = triage_data.get("main_complaint", "").lower()
    
    # Simple rule-based differential diagnosis generation
    # In production, this would be much more sophisticated
    
    if "fever" in main_complaint:
        diagnoses.extend([
            {"diagnosis": "Viral infection", "probability": 0.6, "reasoning": "Most common cause of fever"},
            {"diagnosis": "Bacterial infection", "probability": 0.3, "reasoning": "Requires antibiotic treatment"},
            {"diagnosis": "Other inflammatory condition", "probability": 0.1, "reasoning": "Less common causes"}
        ])
    
    if "chest pain" in main_complaint:
        diagnoses.extend([
            {"diagnosis": "Musculoskeletal pain", "probability": 0.4, "reasoning": "Most common non-cardiac cause"},
            {"diagnosis": "Cardiac condition", "probability": 0.3, "reasoning": "Requires urgent evaluation"},
            {"diagnosis": "Pulmonary condition", "probability": 0.2, "reasoning": "Consider respiratory causes"},
            {"diagnosis": "GI-related pain", "probability": 0.1, "reasoning": "Referred pain possible"}
        ])
    
    if "headache" in main_complaint:
        diagnoses.extend([
            {"diagnosis": "Tension headache", "probability": 0.5, "reasoning": "Most common type"},
            {"diagnosis": "Migraine", "probability": 0.3, "reasoning": "Consider if recurrent pattern"},
            {"diagnosis": "Secondary headache", "probability": 0.2, "reasoning": "Rule out underlying causes"}
        ])
    
    # Default if no specific patterns found
    if not diagnoses:
        diagnoses.append({
            "diagnosis": "Requires clinical evaluation", 
            "probability": 0.8, 
            "reasoning": "Comprehensive assessment needed for accurate diagnosis"
        })
    
    return diagnoses

def generate_analysis_id(triage_id: str) -> str:
    """Generate unique analysis ID"""
    timestamp = str(int(time.time()))
    hash_input = f"{triage_id}-{timestamp}"
    return f"MED-{hashlib.md5(hash_input.encode()).hexdigest()[:8].upper()}"

# API Endpoints
@app.on_event("startup")
async def startup_event():
    """Start service - model will be loaded on first request"""
    logger.info("Starting Meditron AI Service...")
    logger.info("Service ready - model will load on first request")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy" if model_loaded else "model_not_loaded",
        "service": "meditron-ai",
        "model_name": MODEL_NAME,
        "device": DEVICE,
        "model_loaded": model_loaded,
        "timestamp": datetime.utcnow().isoformat()
    }

@app.post("/api/v1/analyze", response_model=TriageAnalysisResponse)
async def analyze_triage(request: TriageAnalysisRequest):
    """
    Analyze triage data using Meditron AI model
    Returns comprehensive medical analysis and recommendations
    """
    start_time = time.time()
    
    try:
        # Lazy load model on first request
        await lazy_load_model()
        
        if not model_loaded:
            raise HTTPException(status_code=503, detail="AI model failed to load")
        
        logger.info(f"Processing triage analysis for {request.triage_id}")
        
        # Prepare the medical analysis prompt
        patient_data = request.patient_data
        prompt_override = patient_data.get("prompt_override") or patient_data.get("prompt")
        if prompt_override:
            prompt = prompt_override
        else:
            prompt = MEDICAL_ANALYSIS_PROMPT.format(
                main_complaint=patient_data.get("main_complaint", "Not specified"),
                gender=patient_data.get("gender", "Not specified"),
                age=patient_data.get("age", "Not specified"),
                severity=patient_data.get("severity", "Not specified"),
                duration=patient_data.get("duration", "Not specified"),
                progression=patient_data.get("progression", "Not specified"),
                associated_symptoms=", ".join(patient_data.get("associated_symptoms", [])) or "None reported",
                medical_history=patient_data.get("medical_history", "Not specified")
            )
        
        # Generate medical analysis
        analysis_text = generate_medical_analysis(prompt)
        
        # Calculate processing time for confidence scoring
        processing_time = time.time() - start_time
        
        # Parse and structure the response with processing time
        analysis_response = parse_medical_analysis(analysis_text, {
            "triage_id": request.triage_id,
            **patient_data
        }, processing_time)
        
        # Update the final processing time
        analysis_response.processing_time_seconds = round(processing_time, 2)
        
        logger.info(f"Completed analysis for {request.triage_id} in {processing_time:.2f}s")
        
        return analysis_response
        
    except Exception as e:
        logger.error(f"Error analyzing triage {request.triage_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

@app.get("/api/v1/model-info")
async def get_model_info():
    """Get information about the loaded model"""
    return {
        "model_name": MODEL_NAME,
        "model_loaded": model_loaded,
        "device": DEVICE,
        "max_length": MAX_LENGTH,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8081)
