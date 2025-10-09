# from PIL import Image, ImageEnhance, ImageFilter
# import numpy as np
# from PIL.Image import LANCZOS, BICUBIC, NEAREST

# def enhance_image_clarity(image):
#     """Enhance image clarity and sharpness"""
#     # Convert to RGB if needed
#     if image.mode != 'RGB':
#         image = image.convert('RGB')
    
#     # Apply sharpening filter
#     image = image.filter(ImageFilter.SHARPEN)
    
#     # Enhance contrast slightly
#     enhancer = ImageEnhance.Contrast(image)
#     image = enhancer.enhance(1.1)
    
#     # Enhance sharpness
#     enhancer = ImageEnhance.Sharpness(image)
#     image = enhancer.enhance(1.2)
    
#     return image

# def upscale_image_high_quality(image, target_size):
#     """Upscale image with high quality using multiple methods"""
#     original_size = image.size
    
#     # If image is already larger than target, return as is
#     if original_size[0] >= target_size[0] and original_size[1] >= target_size[1]:
#         return image.resize(target_size, LANCZOS)
    
#     # Calculate scale factor
#     scale_x = target_size[0] / original_size[0]
#     scale_y = target_size[1] / original_size[1]
#     scale_factor = max(scale_x, scale_y)
    
#     # If scale factor is too large, do progressive upscaling
#     if scale_factor > 2:
#         # Progressive upscaling for better quality
#         current_image = image
#         current_scale = 1.0
        
#         while current_scale < scale_factor:
#             next_scale = min(current_scale * 1.5, scale_factor)
#             scale_ratio = next_scale / current_scale
            
#             new_width = int(current_image.width * scale_ratio)
#             new_height = int(current_image.height * scale_ratio)
            
#             current_image = current_image.resize((new_width, new_height), LANCZOS)
#             current_scale = next_scale
            
#             # Apply clarity enhancement at each step
#             current_image = enhance_image_clarity(current_image)
#     else:
#         # Direct upscaling for smaller scale factors
#         new_width = int(original_size[0] * scale_factor)
#         new_height = int(original_size[1] * scale_factor)
#         current_image = image.resize((new_width, new_height), LANCZOS)
#         current_image = enhance_image_clarity(current_image)
    
#     # Final resize to exact target size
#     final_image = current_image.resize(target_size, LANCZOS)
    
#     return final_image

# def convert_to_4k(input_path, output_path, target_resolution=(3840, 2160)):
#     """
#     Convert an image to 4K resolution with enhanced clarity and quality.
    
#     Args:
#         input_path (str): Path to the input image
#         output_path (str): Path to save the 4K image
#         target_resolution (tuple): Desired resolution (default: 3840x2160 for 4K)
#     """
#     try:
#         # Open the image
#         image = Image.open(input_path)
#         print(f"Original image size: {image.size}")
        
#         # Convert to RGB if needed
#         if image.mode != 'RGB':
#             image = image.convert('RGB')
        
#         # Calculate aspect ratio
#         original_width, original_height = image.size
#         target_width, target_height = target_resolution
        
#         # Calculate scale factor to fit within target resolution
#         scale_x = target_width / original_width
#         scale_y = target_height / original_height
#         scale_factor = min(scale_x, scale_y)
        
#         # Calculate new dimensions
#         new_width = int(original_width * scale_factor)
#         new_height = int(original_height * scale_factor)
        
#         print(f"Scaling to: {new_width}x{new_height} (scale factor: {scale_factor:.2f})")
        
#         # Upscale with high quality
#         upscaled_image = upscale_image_high_quality(image, (new_width, new_height))
        
#         # Create a new 4K canvas with white background (better for most images)
#         new_image = Image.new("RGB", target_resolution, (255, 255, 255))
        
#         # Calculate position to center the image
#         paste_x = (target_width - new_width) // 2
#         paste_y = (target_height - new_height) // 2
        
#         # Paste the upscaled image centered on the 4K canvas
#         new_image.paste(upscaled_image, (paste_x, paste_y))
        
#         # Final quality enhancement
#         new_image = enhance_image_clarity(new_image)
        
#         # Save with maximum quality
#         new_image.save(output_path, quality=100, optimize=True)
        
#         print(f"4K image saved to {output_path}")
#         print(f"Final size: {new_image.size}")
        
#     except Exception as e:
#         print(f"Error processing image: {e}")

# def batch_upscale_images(input_dir, output_dir, target_resolution=(3840, 2160)):
#     """
#     Batch upscale all images in a directory
#     """
#     import os
    
#     # Create output directory if it doesn't exist
#     if not os.path.exists(output_dir):
#         os.makedirs(output_dir)
    
#     # Supported image formats
#     image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp')
    
#     # Process all images in the directory
#     for filename in os.listdir(input_dir):
#         if filename.lower().endswith(image_extensions):
#             input_path = os.path.join(input_dir, filename)
#             output_filename = f"4k_{filename}"
#             output_path = os.path.join(output_dir, output_filename)
            
#             print(f"Processing: {filename}")
#             convert_to_4k(input_path, output_path, target_resolution)

# if __name__ == "__main__":
#     # Example usage
#     input_image = "images (1).png"  # Replace with your image path
#     output_image = "output_4k.jpg"  # Output file name
#     convert_to_4k(input_image, output_image)
    
#     # Uncomment to batch process all images in a directory
#     # batch_upscale_images("images", "4k_images")


from PIL import Image, ImageFilter
import numpy as np
from PIL.Image import LANCZOS

def smooth_and_upscale(image, target_size):
    """Gentle smoothing and upscaling for low-quality images"""
    # Step 1: Gentle smoothing to reduce pixelation
    smoothed = image.filter(ImageFilter.SMOOTH_MORE)
    
    # Step 2: Very gentle sharpening (much less aggressive)
    slightly_sharp = smoothed.filter(ImageFilter.SHARPEN)
    
    # Step 3: Blend smoothed and slightly sharp (70% smooth, 30% sharp)
    smoothed_array = np.array(smoothed, dtype=np.float32)
    sharp_array = np.array(slightly_sharp, dtype=np.float32)
    blended_array = 0.7 * smoothed_array + 0.3 * sharp_array
    blended = Image.fromarray(blended_array.astype(np.uint8))
    
    # Step 4: Gentle upscaling with LANCZOS
    upscaled = blended.resize(target_size, LANCZOS)
    
    return upscaled

def convert_to_4k_gentle(input_path, output_path, target_resolution=(3840, 2160)):
    """Gentle 4K conversion for low-quality images"""
    try:
        image = Image.open(input_path)
        print(f"Original image size: {image.size}")
        
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Calculate scale factor
        original_width, original_height = image.size
        target_width, target_height = target_resolution
        
        scale_x = target_width / original_width
        scale_y = target_height / original_height
        scale_factor = min(scale_x, scale_y)
        
        new_width = int(original_width * scale_factor)
        new_height = int(original_height * scale_factor)
        
        print(f"Gentle scaling to: {new_width}x{new_height}")
        
        # Apply gentle smoothing and upscaling
        upscaled_image = smooth_and_upscale(image, (new_width, new_height))
        
        # Create 4K canvas
        canvas = Image.new("RGB", target_resolution, (255, 255, 255))
        
        # Center the image
        paste_x = (target_width - new_width) // 2
        paste_y = (target_height - new_height) // 2
        canvas.paste(upscaled_image, (paste_x, paste_y))
        
        # Save with high quality
        canvas.save(output_path, quality=95, optimize=True)
        
        print(f"Gentle 4K image saved to {output_path}")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    convert_to_4k_gentle("images (1).png", "gentle_4k_output.jpg")