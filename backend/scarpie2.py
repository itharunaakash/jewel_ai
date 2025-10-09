import requests
from bs4 import BeautifulSoup
import os
from urllib.parse import urljoin, urlparse
import mimetypes
import time
from urllib.robotparser import RobotFileParser
import random

# Proxy pool configuration
PROXY_POOL = [
    "142.111.48.253:7030:yvbyieal:npsvleu7rvu1",
    "31.59.20.176:6754:yvbyieal:npsvleu7rvu1",
    "198.23.239.134:6540:yvbyieal:npsvleu7rvu1",
    "45.38.107.97:6014:yvbyieal:npsvleu7rvu1",
    "107.172.163.27:6543:yvbyieal:npsvleu7rvu1",
    "64.137.96.74:6641:yvbyieal:npsvleu7rvu1",
    "84.247.60.125:6095:yvbyieal:npsvleu7rvu1",
    "216.10.27.159:6837:yvbyieal:npsvleu7rvu1",
    "142.111.67.146:5611:yvbyieal:npsvleu7rvu1",
    "142.147.128.93:6593:yvbyieal:npsvleu7rvu1"
]

def get_proxy_config():
    """Get random proxy configuration from pool"""
    proxy_string = random.choice(PROXY_POOL)
    ip, port, username, password = proxy_string.split(':')
    
    proxy_url = f"http://{username}:{password}@{ip}:{port}/"
    
    return {
        "http": proxy_url,
        "https": proxy_url
    }

def test_proxy():
    """Test if any proxy is working"""
    for i, proxy_string in enumerate(PROXY_POOL):
        try:
            ip, port, username, password = proxy_string.split(':')
            proxy_url = f"http://{username}:{password}@{ip}:{port}/"
            proxy_config = {"http": proxy_url, "https": proxy_url}
            
            response = requests.get("https://httpbin.org/ip", proxies=proxy_config, timeout=10)
            if response.status_code == 200:
                print(f"Proxy {i+1} test successful: {response.json()}")
                return True
        except Exception as e:
            print(f"Proxy {i+1} test failed: {e}")
            continue
    
    print("All proxy tests failed")
    return False

def get_robots_txt(url):
    """Check robots.txt to respect website crawling rules"""
    try:
        parsed_url = urlparse(url)
        robots_url = f"{parsed_url.scheme}://{parsed_url.netloc}/robots.txt"
        print(f"Checking robots.txt: {robots_url}")
        rp = RobotFileParser()
        rp.set_url(robots_url)
        rp.read()
        return rp
    except Exception as e:
        print(f"Robots.txt check failed: {e}")
        return None

def make_request_with_retry(url, max_retries=3):
    """Make request with proxy rotation and retry logic"""
    for attempt in range(max_retries):
        try:
            proxy_config = get_proxy_config()
            print(f"Attempt {attempt + 1}: Using proxy {proxy_config['http']}")
            
            response = requests.get(url, proxies=proxy_config, timeout=15)
            print(f"Response status: {response.status_code}")
            
            if response.status_code == 200:
                return response
            elif response.status_code == 403:
                print(f"403 Forbidden - trying different proxy...")
                time.sleep(random.uniform(2, 5))
                continue
            elif response.status_code == 429:
                print(f"Rate limited - waiting and trying different proxy...")
                time.sleep(random.uniform(5, 10))
                continue
            else:
                print(f"Unexpected status code: {response.status_code}")
                time.sleep(random.uniform(1, 3))
                continue
                
        except Exception as e:
            print(f"Request error (attempt {attempt + 1}): {e}")
            time.sleep(random.uniform(2, 5))
            continue
    
    return None

def discover_pages(base_url, max_pages=50):
    """
    Discover all pages on the website by following links
    Returns a list of URLs to scrape
    """
    discovered_urls = set()
    to_visit = [base_url]
    visited = set()
    robots = get_robots_txt(base_url)
    
    print(f"Starting page discovery from {base_url}")
    
    # Test proxy first
    if not test_proxy():
        print("Warning: All proxy tests failed, but continuing...")
    
    while to_visit and len(discovered_urls) < max_pages:
        current_url = to_visit.pop(0)
        
        if current_url in visited:
            continue
            
        # Check robots.txt
        if robots and not robots.can_fetch('*', current_url):
            print(f"Skipping {current_url} - blocked by robots.txt")
            continue
        
        response = make_request_with_retry(current_url)
        if not response:
            print(f"Failed to fetch {current_url} after all retries")
            continue
            
        soup = BeautifulSoup(response.text, 'html.parser')
        visited.add(current_url)
        discovered_urls.add(current_url)
        
        # Find all links on the page
        links = soup.find_all('a', href=True)
        base_domain = urlparse(base_url).netloc
        
        print(f"Found {len(links)} links on {current_url}")
        
        new_links_found = 0
        for link in links:
            href = link.get('href')
            if not href:
                continue
                
            # Convert relative URLs to absolute
            full_url = urljoin(current_url, href)
            parsed_url = urlparse(full_url)
            
            # Only follow links from the same domain
            if parsed_url.netloc == base_domain:
                if full_url not in visited and full_url not in to_visit:
                    to_visit.append(full_url)
                    new_links_found += 1
                    print(f"  Added new link: {full_url}")
        
        print(f"Added {new_links_found} new links to visit queue")
        print(f"Total links to visit: {len(to_visit)}")
        
        # Add random delay to be respectful
        time.sleep(random.uniform(2, 5))
    
    print(f"Discovered {len(discovered_urls)} pages")
    return list(discovered_urls)

def is_content_image(img_tag):
    """
    Check if an image is from content area (not header, sidebar, footer, nav)
    Returns True if image should be scraped
    """
    # Get parent elements to check context
    parent = img_tag.parent
    grandparent = parent.parent if parent else None
    
    # Check for common non-content selectors
    non_content_selectors = [
        'header', 'nav', 'navbar', 'navigation', 'menu',
        'sidebar', 'aside', 'footer', 'banner', 'advertisement',
        'ad', 'logo', 'brand', 'social', 'share', 'widget'
    ]
    
    # Check if image or its parents have non-content classes/ids
    for element in [img_tag, parent, grandparent]:
        if not element:
            continue
            
        # Check class names
        class_names = element.get('class', [])
        if isinstance(class_names, str):
            class_names = [class_names]
        
        for class_name in class_names:
            if any(selector in class_name.lower() for selector in non_content_selectors):
                return False
        
        # Check id names
        element_id = element.get('id', '').lower()
        if any(selector in element_id for selector in non_content_selectors):
            return False
    
    # Check image attributes for non-content indicators
    img_src = img_tag.get('src', '').lower()
    img_alt = img_tag.get('alt', '').lower()
    img_title = img_tag.get('title', '').lower()
    
    # Skip common non-content image patterns
    non_content_patterns = [
        'logo', 'banner', 'ad', 'advertisement', 'social', 'icon',
        'nav', 'menu', 'header', 'footer', 'sidebar', 'widget',
        'button', 'arrow', 'close', 'search', 'cart', 'user'
    ]
    
    for pattern in non_content_patterns:
        if (pattern in img_src or pattern in img_alt or pattern in img_title):
            return False
    
    # Check image dimensions (very small images are likely icons)
    width = img_tag.get('width')
    height = img_tag.get('height')
    if width and height:
        try:
            w, h = int(width), int(height)
            if w < 100 or h < 100:  # Skip very small images
                return False
        except:
            pass
    
    return True

def scrape_images_from_page(url, output_dir, image_counter):
    """
    Scrape images from a single page (content area only)
    Returns the updated image counter
    """
    response = make_request_with_retry(url)
    if not response:
        print(f"Failed to fetch {url}")
        return image_counter
    
    soup = BeautifulSoup(response.text, 'html.parser')
    images = soup.find_all('img')
    
    # Filter images to only include content images
    content_images = [img for img in images if is_content_image(img)]
    
    print(f"Found {len(images)} total images, {len(content_images)} content images on {url}")
    
    for img in content_images:
        img_src = img.get('src') or img.get('data-src')
        if not img_src:
            continue
        
        img_url = urljoin(url, img_src)
        
        try:
            img_response = make_request_with_retry(img_url)
            if img_response and img_response.status_code == 200:
                # Get content type from response headers
                content_type = img_response.headers.get('content-type', '').lower()
                
                # Determine file extension from content-type or URL
                ext = None
                if 'image/' in content_type:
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
                    ext = format_map.get(content_type.split(';')[0], None)
                
                # Fallback to URL extension
                if not ext:
                    ext = os.path.splitext(img_url)[1].lower()
                
                # Magic bytes detection
                if not ext or ext == '.':
                    img_response_copy = make_request_with_retry(img_url)
                    if img_response_copy:
                        first_bytes = img_response_copy.content[:10]
                        
                        if first_bytes.startswith(b'\xff\xd8\xff'):
                            ext = '.jpg'
                        elif first_bytes.startswith(b'\x89PNG'):
                            ext = '.png'
                        elif first_bytes.startswith(b'GIF8'):
                            ext = '.gif'
                        elif first_bytes.startswith(b'RIFF') and b'WEBP' in first_bytes:
                            ext = '.webp'
                        elif first_bytes.startswith(b'BM'):
                            ext = '.bmp'
                        elif first_bytes.startswith(b'<svg') or first_bytes.startswith(b'<?xml'):
                            ext = '.svg'
                        else:
                            ext = '.jpg'
                
                img_filename = f"{image_counter}{ext}"
                img_path = os.path.join(output_dir, img_filename)
                
                with open(img_path, 'wb') as f:
                    for chunk in img_response.iter_content(1024):
                        f.write(chunk)
                
                # Get caption from alt or title
                caption = img.get('alt') or img.get('title') or 'No caption available'
                
                # Save caption to txt file
                txt_filename = f"{image_counter}.txt"
                txt_path = os.path.join(output_dir, txt_filename)
                with open(txt_path, 'w', encoding='utf-8') as f:
                    f.write(caption)
                
                print(f"Saved content image: {img_filename} and {txt_filename}")
                image_counter += 1
                
        except Exception as e:
            print(f"Error downloading {img_url}: {e}")
            continue
    
    return image_counter

def scrape_all_pages(base_url, output_dir='scraped_images', max_pages=50):
    """
    Scrape images from all pages of a website using proxy rotation (content area only)
    """
    # Create output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    print(f"Using proxy pool with {len(PROXY_POOL)} proxies")
    print("Filtering out header, sidebar, and navigation images - only content images will be scraped")
    
    # Discover all pages
    pages = discover_pages(base_url, max_pages)
    
    if not pages:
        print("No pages discovered to scrape")
        print("Trying to scrape just the base URL...")
        pages = [base_url]
    
    print(f"Starting to scrape content images from {len(pages)} pages")
    
    image_counter = 1
    
    for i, page_url in enumerate(pages, 1):
        print(f"\nScraping page {i}/{len(pages)}: {page_url}")
        image_counter = scrape_images_from_page(page_url, output_dir, image_counter)
        
        # Add random delay between pages
        time.sleep(random.uniform(3, 7))
    
    print(f"\nScraping completed! Total content images saved: {image_counter - 1}")

# Example usage:
if __name__ == "__main__":
    scrape_all_pages('https://www.grtjewels.com/', max_pages=20)