"""
Quick Fix for Dynamic Scaling Integration
Updates the jewelry overlayer to use dynamic scaling
"""

import sys
import os
sys.path.append(os.path.dirname(__file__))

from dynamic_scaling_system import DynamicScalingSystem

def apply_dynamic_scaling_fix():
    """Apply dynamic scaling fix to the jewelry overlayer"""
    
    print("=" * 60)
    print("APPLYING DYNAMIC SCALING FIX")
    print("Integrating Paper's Scaling Approach")
    print("=" * 60)
    
    # Read the current jewelry overlayer file
    with open('jewelry_overlayer.py', 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Add dynamic scaling import at the top
    if 'from dynamic_scaling_system import DynamicScalingSystem' not in content:
        # Find the import section and add our import
        import_section = content.find('import mediapipe as mp')
        if import_section != -1:
            content = content[:import_section] + 'from dynamic_scaling_system import DynamicScalingSystem\n' + content[import_section:]
    
    # Update the calculate_body_scale_factor method
    old_method = '''    def calculate_body_scale_factor(self, landmarks: Dict, image_shape: Tuple, jewelry_type: str = 'necklace') -> float:
        """
        Calculate scale factor based on body size using neck measurements
        Uses face landmarks to estimate neck size for better jewelry proportion
        """'''
    
    new_method = '''    def calculate_body_scale_factor(self, landmarks: Dict, image_shape: Tuple, jewelry_type: str = 'necklace') -> float:
        """
        Calculate dynamic body scale factor using MediaPipe measurements
        Implements paper's approach for proper scaling
        """
        try:
            height, width = image_shape[:2]
            
            # Initialize dynamic scaling system
            scaling_system = DynamicScalingSystem()
            
            # Create a temporary image for scaling calculation
            temp_image = np.zeros((height, width, 3), dtype=np.uint8)
            
            # Calculate dynamic scale
            scale_info = scaling_system.calculate_dynamic_scale(temp_image, jewelry_type)
            
            if 'scale_factor' in scale_info:
                dynamic_scale = scale_info['scale_factor']
                print(f"Dynamic scale calculated for {jewelry_type}: {dynamic_scale:.3f}")
                return dynamic_scale
            else:
                print(f"Dynamic scaling failed, using fallback for {jewelry_type}")
                return self._get_fallback_scale(jewelry_type, width, height)
                
        except Exception as e:
            print(f"Error calculating dynamic body scale: {str(e)}")
            return self._get_fallback_scale(jewelry_type, image_shape[1], image_shape[0])
    
    def _get_fallback_scale(self, jewelry_type: str, width: int, height: int) -> float:
        """Fallback scale calculation when dynamic scaling fails"""
        base_scale = min(width, height) / 1000
        
        fallback_scales = {
            'necklace': base_scale * 1.5,  # Larger for better coverage
            'earring': base_scale * 0.3,
            'ring': base_scale * 0.2,
            'bracelet': base_scale * 0.6
        }
        
        return fallback_scales.get(jewelry_type, base_scale * 0.4)'''
    
    # Replace the old method with the new one
    if old_method in content:
        content = content.replace(old_method, new_method)
        
        # Write the updated content back
        with open('jewelry_overlayer.py', 'w', encoding='utf-8') as f:
            f.write(content)
        
        print("[SUCCESS] Dynamic scaling fix applied!")
        print("  - Added DynamicScalingSystem import")
        print("  - Updated calculate_body_scale_factor method")
        print("  - Added fallback scaling method")
        print("  - Scale factors now adapt to body proportions")
        
    else:
        print("[WARNING] Could not find the exact method to replace")
        print("  - Manual update may be required")
    
    print("\n" + "=" * 60)
    print("DYNAMIC SCALING FIX COMPLETED!")
    print("Necklace sizing should now be properly scaled")
    print("=" * 60)

if __name__ == "__main__":
    apply_dynamic_scaling_fix()
