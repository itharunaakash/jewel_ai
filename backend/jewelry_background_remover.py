from rembg import remove
from PIL import Image
import os

def process_jewelry_image(input_path, output_path=None):
    """
    Remove background from jewelry image and save as transparent PNG.
    
    Args:
        input_path: Path to input jewelry image
        output_path: Optional output path, defaults to input_name_transparent.png
    
    Returns:
        str: Path to the processed transparent image
    """
    # Validate input file exists
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input image not found: {input_path}")
    
    # Generate output path if not provided
    if output_path is None:
        base_name = os.path.splitext(os.path.basename(input_path))[0]
        output_dir = "outputs"
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"{base_name}_transparent.png")
    
    try:
        # Load the jewelry image
        print(f"Processing jewelry image: {input_path}")
        input_image = Image.open(input_path)
        
        # Remove background using rembg
        output_image = remove(input_image)
        
        # Save as PNG with transparency
        output_image.save(output_path, "PNG")
        print(f"Background removed and saved: {output_path}")
        
        return output_path
        
    except Exception as e:
        raise Exception(f"Failed to process jewelry image: {e}")

def show_help():
    """Show help information"""
    print("\n=== JEWELRY BACKGROUND REMOVER ===")
    print("This tool removes backgrounds from jewelry images using AI.")
    print("\nUsage:")
    print("  python jewelry_background_remover.py <image_path>")
    print("  python jewelry_background_remover.py")
    print("\nExamples:")
    print("  python jewelry_background_remover.py earring.jpg")
    print("  python jewelry_background_remover.py ring.png")
    print("  python jewelry_background_remover.py necklace.jpeg")
    print("\nOutput:")
    print("  - Creates 'outputs/' directory")
    print("  - Saves as transparent PNG")
    print("  - Example: outputs/earring_transparent.png")
    print("=" * 50)

def main():
    """Main function for standalone jewelry processing."""
    import sys
    
    # Check for help flag
    if len(sys.argv) > 1 and sys.argv[1] in ['-h', '--help', 'help']:
        show_help()
        return True
    
    # Check if image path provided as command line argument
    if len(sys.argv) > 1:
        input_path = sys.argv[1]
        print(f"Using provided image path: {input_path}")
    else:
        # Get user input
        print("\n=== JEWELRY BACKGROUND REMOVER ===")
        print("Enter the path to your jewelry image:")
        input_path = input("Image path: ").strip()
        if not input_path:
            print("No image path provided. Exiting.")
            return False
    
    # Validate the path exists
    if not os.path.exists(input_path):
        print(f"\nError: Image file not found: {input_path}")
        print("Please check the path and try again.")
        print("Use 'python jewelry_background_remover.py --help' for usage info.")
        return False
    
    try:
        print(f"\nProcessing jewelry image...")
        output_path = process_jewelry_image(input_path)
        print(f"\n✅ Successfully processed jewelry!")
        print(f"📁 Output saved to: {output_path}")
        print(f"💡 You can now use this transparent image for jewelry overlay.")
        return True
    except Exception as e:
        print(f"\n❌ Error processing jewelry: {e}")
        return False

if __name__ == "__main__":
    main()
