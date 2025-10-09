import requests
from bs4 import BeautifulSoup
import urllib.request
import os
from urllib.parse import urljoin, urlparse, urlencode, parse_qs
import mimetypes

def get_image_extension(url, content_type=None):
    """Get proper image extension from URL or content type"""
    # Remove URL parameters
    clean_url = url.split('?')[0]
    
    # Get extension from URL
    url_ext = os.path.splitext(clean_url)[1].lower()
    
    # If we have content type, use that
    if content_type and 'image/' in content_type:
        format_map = {
            'image/jpeg': '.jpg',
            'image/jpg': '.jpg',
            'image/png': '.png',
            'image/gif': '.gif',
            'image/webp': '.webp',
            'image/bmp': '.bmp',
            'image/tiff': '.tiff',
            'image/svg+xml': '.svg',
            'image/avif': '.avif',
            'image/heic': '.heic',
        }
        return format_map.get(content_type.split(';')[0], url_ext or '.jpg')
    
    # Return URL extension or default to jpg
    return url_ext if url_ext else '.jpg'

def clean_filename(filename):
    """Clean filename by removing invalid characters"""
    invalid_chars = '<>:"/\\|?*&'
    for char in invalid_chars:
        filename = filename.replace(char, '_')
    return filename

def enhance_image_url(url):
    """Enhance image URL for higher quality"""
    try:
        parsed_url = urlparse(url)
        query_params = parse_qs(parsed_url.query)
        
        # Common quality parameters to maximize
        quality_params = {
            'w': '1920',      # Width
            'h': '1080',      # Height
            'q': '100',       # Quality (0-100)
            'quality': '100', # Alternative quality parameter
            'size': 'large',  # Size parameter
            'format': 'jpg',  # Ensure JPG format
            'resize': '1920x1080',  # Resize parameter
        }
        
        # Update query parameters for higher quality
        for param, value in quality_params.items():
            query_params[param] = [value]
        
        # Rebuild URL with enhanced parameters
        new_query = urlencode(query_params, doseq=True)
        enhanced_url = f"{parsed_url.scheme}://{parsed_url.netloc}{parsed_url.path}?{new_query}"
        
        return enhanced_url
    except:
        return url

def get_image_caption(img_tag):
    """Extract caption from image tag"""
    # Try different attributes for caption
    caption_sources = [
        img_tag.get('alt', ''),
        img_tag.get('title', ''),
        img_tag.get('data-caption', ''),
        img_tag.get('data-title', ''),
        img_tag.get('aria-label', ''),
    ]
    
    # Get the first non-empty caption
    for caption in caption_sources:
        if caption and caption.strip():
            return caption.strip()
    
    # If no caption found, try to get from parent elements
    parent = img_tag.parent
    if parent:
        # Check for figcaption
        figcaption = parent.find('figcaption')
        if figcaption:
            return figcaption.get_text(strip=True)
        
        # Check for caption in nearby text
        caption_text = parent.get_text(strip=True)
        if caption_text and len(caption_text) < 200:  # Reasonable caption length
            return caption_text
    
    return "No caption available"

def scrape_images(url, output_dir="images"):
    # Create output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Send request to the website
    try:
        response = requests.get(url)
        response.raise_for_status()
    except requests.RequestException as e:
        print(f"Error fetching the website: {e}")
        return

    # Parse the HTML content
    soup = BeautifulSoup(response.text, 'html.parser')

    # Identify main content (common tags: main, article, div with specific classes)
    main_content = soup.find('main') or soup.find('article') or soup.find('div', class_=['content', 'main-content', 'post-content', 'article-content'])

    if not main_content:
        print("Could not identify main content area. Using entire page.")
        main_content = soup

    # Find all image tags in the main content
    images = main_content.find_all('img')

    # Filter out images from headers, sidebars, and GIFs
    filtered_images = []
    for img in images:
        # Skip images in header or sidebar
        if img.find_parent(['header', 'nav', 'aside', 'footer']):
            continue
        # Skip images with GIF extension
        src = img.get('src', '')
        if src.lower().endswith('.gif'):
            continue
        # Skip images with classes or attributes indicating icons
        if 'class' in img.attrs and any(cls in ['icon', 'logo', 'thumbnail'] for cls in img.get('class', [])):
            continue
        filtered_images.append(img)

    print(f"Found {len(filtered_images)} images to download")

    # Download images
    for i, img in enumerate(filtered_images):
        src = img.get('src')
        if not src:
            continue
        
        # Convert relative URLs to absolute
        full_url = urljoin(url, src)
        
        # Enhance URL for higher quality
        enhanced_url = enhance_image_url(full_url)
        
        try:
            # Get image content to determine format
            img_response = requests.get(enhanced_url, stream=True)
            if img_response.status_code != 200:
                # Fallback to original URL if enhanced fails
                img_response = requests.get(full_url, stream=True)
                if img_response.status_code != 200:
                    print(f"Failed to download {full_url}")
                    continue
            
            # Get content type
            content_type = img_response.headers.get('content-type', '')
            
            # Get proper extension
            ext = get_image_extension(full_url, content_type)
            
            # Generate clean filename
            filename = f"image_{i+1}{ext}"
            filepath = os.path.join(output_dir, filename)
            
            # Download image
            with open(filepath, 'wb') as f:
                for chunk in img_response.iter_content(1024):
                    f.write(chunk)
            
            # Get caption
            caption = get_image_caption(img)
            
            # Save caption with same filename
            caption_filename = f"image_{i+1}.txt"
            caption_filepath = os.path.join(output_dir, caption_filename)
            with open(caption_filepath, 'w', encoding='utf-8') as f:
                f.write(caption)
            
            print(f"Downloaded: {filename} ({content_type}) - {len(img_response.content)} bytes")
            print(f"Caption: {caption[:50]}..." if len(caption) > 50 else f"Caption: {caption}")
            
        except Exception as e:
            print(f"Error downloading {full_url}: {e}")

if __name__ == "__main__":
    # Example usage
    target_url = "https://www.grtjewels.com/silver-jewellery.html"
    scrape_images(target_url)

