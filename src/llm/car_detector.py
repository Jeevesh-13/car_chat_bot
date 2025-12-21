import re
from typing import Optional, Dict, List


class CarDetector:
    CAR_MODELS = {
        "mg_astor": {
            "name": "MG Astor",
            "aliases": ["mg astor", "astor", "mg", "morris garages astor"],
            "manual_file": "mg_astor.pdf"
        },
        "tata_tiago": {
            "name": "Tata Tiago",
            "aliases": ["tata tiago", "tiago", "tata"],
            "manual_file": "tata_tiago.pdf"
        }
    }
    
    def __init__(self):
        """Initialize the car detector."""
        self.models = self.CAR_MODELS
    
    def detect_car_model(self, query: str) -> Optional[str]:
        """
        Detect which car model is mentioned in the query.
        
        Args:
            query: User's question
            
        Returns:
            Car model key (e.g., 'mg_astor') or None if not detected
        """
        query_lower = query.lower()
        
        # Score each model based on alias matches
        scores = {}
        for model_key, model_info in self.models.items():
            score = 0
            for alias in model_info["aliases"]:
                if alias in query_lower:
                    # Longer matches get higher scores
                    score = max(score, len(alias))
            scores[model_key] = score
        
        # Return model with highest score (if any)
        if scores:
            best_model = max(scores, key=scores.get)
            if scores[best_model] > 0:
                return best_model
        
        return None
    
    def get_model_info(self, model_key: str) -> Optional[Dict]:
        """
        Get information about a specific car model.
        
        Args:
            model_key: Car model key (e.g., 'mg_astor')
            
        Returns:
            Dictionary with model information or None
        """
        return self.models.get(model_key)
    
    def get_all_models(self) -> List[str]:
        """
        Get list of all available car models.
        
        Returns:
            List of car model names
        """
        return [info["name"] for info in self.models.values()]
    
    def is_model_available(self, model_key: str) -> bool:
        """
        Check if a car model is available.
        
        Args:
            model_key: Car model key
            
        Returns:
            True if model is available, False otherwise
        """
        return model_key in self.models
