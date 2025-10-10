"""
CLIP Image Embedding Extractor
Implements paper's CLIP image embedding for semantic guidance
"""

import torch
import numpy as np
import cv2
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
import logging
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

class CLIPEmbeddingExtractor:
    """
    Extract CLIP image embeddings for semantic guidance
    Implements paper's approach for ornament feature extraction
    """
    
    def __init__(self, model_name: str = "openai/clip-vit-large-patch14"):
        """
        Initialize CLIP model for image embedding
        
        Args:
            model_name: CLIP model name
        """
        try:
            logger.info(f"Loading CLIP model: {model_name}")
            self.model = CLIPModel.from_pretrained(model_name)
            self.processor = CLIPProcessor.from_pretrained(model_name)
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model.to(self.device)
            self.model.eval()
            logger.info(f"CLIP model loaded successfully on {self.device}")
            
        except Exception as e:
            logger.error(f"Error loading CLIP model: {e}")
            self.model = None
            self.processor = None
            self.device = "cpu"
    
    def extract_ornament_embedding(self, ornament_image: np.ndarray) -> Optional[torch.Tensor]:
        """
        Extract CLIP embedding from ornament image
        
        Args:
            ornament_image: Ornament image (BGR format)
            
        Returns:
            CLIP embedding tensor or None if failed
        """
        try:
            if self.model is None or self.processor is None:
                logger.warning("CLIP model not available")
                return None
            
            # Convert BGR to RGB
            rgb_image = cv2.cvtColor(ornament_image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_image)
            
            # Process image
            inputs = self.processor(images=pil_image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Extract features
            with torch.no_grad():
                image_features = self.model.get_image_features(**inputs)
                # Normalize features
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            
            logger.info(f"CLIP embedding extracted: {image_features.shape}")
            return image_features
            
        except Exception as e:
            logger.error(f"Error extracting CLIP embedding: {e}")
            return None
    
    def extract_text_embedding(self, text_prompt: str) -> Optional[torch.Tensor]:
        """
        Extract CLIP embedding from text prompt
        
        Args:
            text_prompt: Text description
            
        Returns:
            CLIP text embedding tensor or None if failed
        """
        try:
            if self.model is None or self.processor is None:
                logger.warning("CLIP model not available")
                return None
            
            # Process text
            inputs = self.processor(text=[text_prompt], return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Extract features
            with torch.no_grad():
                text_features = self.model.get_text_features(**inputs)
                # Normalize features
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            
            logger.info(f"CLIP text embedding extracted: {text_features.shape}")
            return text_features
            
        except Exception as e:
            logger.error(f"Error extracting text embedding: {e}")
            return None
    
    def compute_similarity(self, image_embedding: torch.Tensor, 
                          text_embedding: torch.Tensor) -> float:
        """
        Compute cosine similarity between image and text embeddings
        
        Args:
            image_embedding: Image CLIP embedding
            text_embedding: Text CLIP embedding
            
        Returns:
            Similarity score (0-1)
        """
        try:
            # Compute cosine similarity
            similarity = torch.cosine_similarity(image_embedding, text_embedding, dim=-1)
            return float(similarity.item())
            
        except Exception as e:
            logger.error(f"Error computing similarity: {e}")
            return 0.0
    
    def create_semantic_guidance(self, ornament_image: np.ndarray, 
                                jewelry_type: str) -> Optional[torch.Tensor]:
        """
        Create semantic guidance for inpainting
        
        Args:
            ornament_image: Ornament image
            jewelry_type: Type of jewelry
            
        Returns:
            Semantic guidance tensor
        """
        try:
            # Extract image embedding
            image_emb = self.extract_ornament_embedding(ornament_image)
            if image_emb is None:
                return None
            
            # Create jewelry-specific text prompts
            jewelry_prompts = {
                'necklace': "elegant necklace, jewelry, pendant, chain, gold, luxury",
                'earring': "beautiful earrings, jewelry, ear accessory, gold, luxury",
                'ring': "elegant ring, jewelry, finger ring, band, gold, luxury",
                'bracelet': "beautiful bracelet, jewelry, wrist band, bangle, gold, luxury",
                'bindi': "bindi, forehead decoration, dot, traditional, elegant",
                'nose_ring': "nose ring, nose jewelry, piercing, elegant, traditional"
            }
            
            text_prompt = jewelry_prompts.get(jewelry_type, "jewelry, elegant, luxury")
            
            # Extract text embedding
            text_emb = self.extract_text_embedding(text_prompt)
            if text_emb is None:
                return image_emb  # Fallback to image embedding only
            
            # Combine embeddings for semantic guidance
            combined_emb = torch.cat([image_emb, text_emb], dim=-1)
            
            logger.info(f"Semantic guidance created: {combined_emb.shape}")
            return combined_emb
            
        except Exception as e:
            logger.error(f"Error creating semantic guidance: {e}")
            return None
    
    def cleanup(self):
        """Clean up resources"""
        if hasattr(self, 'model'):
            del self.model
        if hasattr(self, 'processor'):
            del self.processor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
