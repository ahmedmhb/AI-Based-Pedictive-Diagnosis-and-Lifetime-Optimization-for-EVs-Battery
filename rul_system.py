"""
CALIBRATED UNCERTAINTY ESTIMATOR
Matches uncertainty with actual prediction error (MAE ~59 cycles)
"""

import numpy as np

class CalibratedUncertaintyEstimator:
    """
    Uncertainty estimator calibrated to real prediction error
    Based on actual MAE = 59 cycles from model evaluation
    """
    
    def __init__(self, base_uncertainty=60):
        """
        Parameters:
        -----------
        base_uncertainty : float
            Base uncertainty matching actual MAE (59 cycles)
        """
        self.base_uncertainty = base_uncertainty
        
    def get_uncertainty(self, current_soh, model_confidence=0.7):
        """
        Return prediction interval (± cycles) calibrated to real error
        
        Parameters:
        -----------
        current_soh : float
            Current State of Health (%)
        model_confidence : float
            Confidence from the model (0-1)
            
        Returns:
        --------
        uncertainty : float
            Prediction interval in cycles
        """
        # FIX: Base uncertainty aligned with MAE (59 cycles)
        # Target coverage: >70%
        if current_soh > 75:
            # Early stage: higher uncertainty
            base_unc = self.base_uncertainty * 1.3  # ~78 cycles
        elif current_soh < 70:
            # Late stage: lower uncertainty
            base_unc = self.base_uncertainty * 0.7  # ~42 cycles
        else:
            # Transition stage: medium uncertainty
            base_unc = self.base_uncertainty * 1.0  # ~60 cycles
        
        # Adjust based on model confidence
        # When confidence is high, reduce uncertainty slightly
        # When confidence is low, increase uncertainty
        confidence_factor = 1.2 - 0.5 * model_confidence
        
        uncertainty = base_unc * confidence_factor
        
        # Ensure reasonable bounds
        min_unc = 30  # Minimum 30 cycles uncertainty
        max_unc = 120  # Maximum 120 cycles uncertainty
        
        return np.clip(uncertainty, min_unc, max_unc)
    
    def get_confidence_level(self, uncertainty, current_soh):
        """
        Convert uncertainty to confidence level
        """
        if uncertainty < 40:
            return "High"
        elif uncertainty < 80:
            return "Medium"
        else:
            return "Low"

# ============================================================================
# TEST THE CALIBRATED ESTIMATOR
# ============================================================================

if __name__ == "__main__":
    print("="*80)
    print("🔧 CALIBRATED UNCERTAINTY ESTIMATOR TEST")
    print("="*80)
    
    estimator = CalibratedUncertaintyEstimator(base_uncertainty=60)
    
    print("\n📊 Uncertainty values by stage:")
    print(f"   Early Stage (SOH > 75): ±{estimator.get_uncertainty(80):.0f} cycles")
    print(f"   Mid Stage (SOH 70-75): ±{estimator.get_uncertainty(72):.0f} cycles")
    print(f"   Late Stage (SOH < 70): ±{estimator.get_uncertainty(65):.0f} cycles")
    
    print("\n📊 Confidence levels:")
    for unc in [30, 60, 90, 120]:
        print(f"   Uncertainty ±{unc} cycles → {estimator.get_confidence_level(unc, 70)} confidence")
    
    print("\n✅ Calibrated estimator ready!")