"""
FastAPI Main Application for Jewelry Try-On System
Provides endpoints for uploading user images, jewel images, and processing them
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import os
import shutil
import uuid
import json
import time
from typing import Optional, List
import cv2
import numpy as np
from pathlib import Path

# Import our modules
from jewelry_tryon_system import JewelryTryOnSystem
from jewelry_result_processor import JewelryResultProcessor
from jewelry_inpaint_processor import JewelryInpaintProcessor
from enhanced_jewelry_tryon_system import EnhancedJewelryTryOnSystem

app = FastAPI(
    title="Jewelry Try-On API",
    description="API for jewelry try-on system with image upload and processing",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize systems
print("Initializing jewelry systems...")
try:
    jewelry_system = JewelryTryOnSystem()
    result_processor = JewelryResultProcessor(use_sd=False)  # Use basic enhancement by default
    inpaint_processor = JewelryInpaintProcessor(use_sd=True)  # Use SD inpainting
    enhanced_system = EnhancedJewelryTryOnSystem(use_enhanced_processing=True)  # Enhanced system
    print("Systems initialized successfully")
except Exception as e:
    print(f"Error initializing systems: {str(e)}")
    raise

# Ensure directories exist
os.makedirs("images/user", exist_ok=True)
os.makedirs("images/jewel", exist_ok=True)
os.makedirs("finaloutput", exist_ok=True)
os.makedirs("enhanced_results", exist_ok=True)

@app.get("/api/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Jewelry Try-On API",
        "version": "1.0.0",
        "endpoints": {
            "upload_user_image": "POST /api/upload/user",
            "upload_jewel_image": "POST /api/upload/jewel", 
            "process_jewelry": "POST /api/process",
            "process_jewelry_inpaint": "POST /api/process-inpaint",
            "list_user_images": "GET /api/images/user",
            "list_jewel_images": "GET /api/images/jewel",
            "list_results": "GET /api/results"
        }
    }

@app.post("/api/upload/user")
async def upload_user_image(file: UploadFile = File(...)):
    """
    Upload user image to images/user directory
    
    Args:
        file: Image file (jpg, jpeg, png)
    
    Returns:
        JSON response with upload status and file info
    """
    try:
        # Validate file type
        if not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Generate unique filename
        file_extension = os.path.splitext(file.filename)[1]
        unique_filename = f"user_{uuid.uuid4().hex}{file_extension}"
        file_path = os.path.join("images/user", unique_filename)
        
        # Save file
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Get image info
        image = cv2.imread(file_path)
        if image is None:
            os.remove(file_path)
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        height, width = image.shape[:2]
        
        return {
            "success": True,
            "message": "User image uploaded successfully",
            "filename": unique_filename,
            "file_path": file_path,
            "image_info": {
                "width": width,
                "height": height,
                "channels": image.shape[2] if len(image.shape) > 2 else 1
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

@app.post("/api/upload/jewel")
async def upload_jewel_image(file: UploadFile = File(...)):
    """
    Upload jewel image to images/jewel directory
    
    Args:
        file: Image file (jpg, jpeg, png)
    
    Returns:
        JSON response with upload status and file info
    """
    try:
        # Validate file type
        if not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Generate unique filename
        file_extension = os.path.splitext(file.filename)[1]
        unique_filename = f"jewel_{uuid.uuid4().hex}{file_extension}"
        file_path = os.path.join("images/jewel", unique_filename)
        
        # Save file
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Get image info
        image = cv2.imread(file_path)
        if image is None:
            os.remove(file_path)
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        height, width = image.shape[:2]
        
        return {
            "success": True,
            "message": "Jewel image uploaded successfully",
            "filename": unique_filename,
            "file_path": file_path,
            "image_info": {
                "width": width,
                "height": height,
                "channels": image.shape[2] if len(image.shape) > 2 else 1
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

@app.post("/api/process")
async def process_jewelry(
    user_image: UploadFile = File(..., description="User image file"),
    jewel_image: UploadFile = File(..., description="Jewel image file"),
    jewelry_type: str = Form(..., description="Type of jewelry (earring, necklace, ring, etc.)"),
    enhancement_strength: float = Form(0.7, description="Enhancement strength (0.0-1.0)"),
    size_multiplier: float = Form(1.0, description="Size multiplier for jewelry")
):
    """
    Process jewelry try-on with user and jewel images
    
    Args:
        user_image: User image file upload
        jewel_image: Jewel image file upload
        jewelry_type: Type of jewelry to place
        enhancement_strength: Enhancement strength for final output
        size_multiplier: Size multiplier for jewelry
    
    Returns:
        JSON response with processing results and file paths
    """
    try:
        # Validate jewelry type
        if jewelry_type not in jewelry_system.supported_jewelry_types:
            raise HTTPException(
                status_code=400, 
                detail=f"Unsupported jewelry type. Supported types: {jewelry_system.supported_jewelry_types}"
            )
        
        # Validate file types
        if not user_image.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="User image must be an image file")
        
        if not jewel_image.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="Jewel image must be an image file")
        
        # Generate unique filenames for temporary storage
        user_extension = os.path.splitext(user_image.filename)[1] if user_image.filename else ".jpg"
        jewel_extension = os.path.splitext(jewel_image.filename)[1] if jewel_image.filename else ".jpg"
        
        user_temp_filename = f"temp_user_{uuid.uuid4().hex}{user_extension}"
        jewel_temp_filename = f"temp_jewel_{uuid.uuid4().hex}{jewel_extension}"
        
        user_image_path = os.path.join("images/user", user_temp_filename)
        jewel_image_path = os.path.join("images/jewel", jewel_temp_filename)
        
        # Save uploaded files temporarily
        with open(user_image_path, "wb") as buffer:
            shutil.copyfileobj(user_image.file, buffer)
        
        with open(jewel_image_path, "wb") as buffer:
            shutil.copyfileobj(jewel_image.file, buffer)
        
        # Validate saved images
        user_img = cv2.imread(user_image_path)
        jewel_img = cv2.imread(jewel_image_path)
        
        if user_img is None:
            os.remove(user_image_path)
            raise HTTPException(status_code=400, detail="Invalid user image file")
        
        if jewel_img is None:
            os.remove(jewel_image_path)
            os.remove(user_image_path)
            raise HTTPException(status_code=400, detail="Invalid jewel image file")
        
        # Generate unique output filename
        timestamp = int(time.time())
        output_filename = f"result_{timestamp}.jpg"
        output_path = os.path.join("finaloutput", output_filename)
        
        print(f"\n=== PROCESSING JEWELRY TRY-ON ===")
        print(f"User image: {user_image_path}")
        print(f"Jewel image: {jewel_image_path}")
        print(f"Jewelry type: {jewelry_type}")
        print(f"Output path: {output_path}")
        
        # Step 1: Process jewelry try-on
        result_image, placement_info = jewelry_system.process_image_with_jewelry(
            user_image_path, jewel_image_path, jewelry_type, output_path,
            remove_background=True, show_markers=False, size_multiplier=size_multiplier,
            auto_save=False  # We'll handle saving manually
        )
        
        if result_image is None:
            raise HTTPException(status_code=500, detail="Jewelry try-on processing failed")
        
        # Step 2: Enhance the result
        enhanced_filename = f"result_{timestamp}_enhanced.jpg"
        enhanced_path = os.path.join("enhanced_results", enhanced_filename)
        
        enhanced_image, enhancement_info = result_processor.process_result(
            output_path, user_image_path, jewelry_type, enhanced_path, enhancement_strength
        )
        
        if enhanced_image is None:
            # If enhancement fails, use the original result
            enhanced_path = output_path
            enhanced_filename = output_filename
            print("Warning: Enhancement failed, using original result")
        
        # Prepare response
        response_data = {
            "success": True,
            "message": "Jewelry try-on processed successfully",
            "processing_info": {
                "jewelry_type": jewelry_type,
                "size_multiplier": size_multiplier,
                "enhancement_strength": enhancement_strength,
                "processing_time": time.time()
            },
            "files": {
                "original_result": {
                    "filename": output_filename,
                    "path": output_path,
                    "url": f"/api/download/{output_filename}"
                },
                "enhanced_result": {
                    "filename": enhanced_filename,
                    "path": enhanced_path,
                    "url": f"/api/download/{enhanced_filename}"
                }
            },
            "placement_info": placement_info,
            "enhancement_info": enhancement_info if enhanced_image is not None else None
        }
        
        print(f"SUCCESS: Processing completed!")
        print(f"Original result: {output_path}")
        print(f"Enhanced result: {enhanced_path}")
        
        # Clean up temporary files
        try:
            os.remove(user_image_path)
            os.remove(jewel_image_path)
            print("Temporary files cleaned up")
        except Exception as e:
            print(f"Warning: Failed to clean up temporary files: {str(e)}")
        
        return response_data
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error in processing: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")

@app.post("/api/process-inpaint")
async def process_jewelry_with_inpainting(
    user_image: UploadFile = File(..., description="User image file"),
    jewel_image: UploadFile = File(..., description="Jewel image file"),
    jewelry_type: str = Form(..., description="Type of jewelry (earring, necklace, ring, etc.)"),
    enhancement_strength: float = Form(0.7, description="Enhancement strength (0.0-1.0)"),
    size_multiplier: float = Form(1.0, description="Size multiplier for jewelry"),
    custom_prompt: str = Form(None, description="Custom inpainting prompt")
):
    """
    Process jewelry try-on with inpainting enhancement for better SD results
    
    Args:
        user_image: User image file upload
        jewel_image: Jewel image file upload
        jewelry_type: Type of jewelry to place
        enhancement_strength: Enhancement strength for final output
        size_multiplier: Size multiplier for jewelry
        custom_prompt: Custom inpainting prompt for SD
    
    Returns:
        JSON response with processing results and file paths
    """
    try:
        print(f"\n=== PROCESSING REQUEST WITH INPAINTING ===")
        print(f"User image: {user_image.filename}")
        print(f"Jewel image: {jewel_image.filename}")
        print(f"Jewelry type: {jewelry_type}")
        print(f"Custom prompt: {custom_prompt}")
        
        # Validate jewelry type
        if jewelry_type not in jewelry_system.supported_jewelry_types:
            raise HTTPException(
                status_code=400, 
                detail=f"Unsupported jewelry type. Supported types: {jewelry_system.supported_jewelry_types}"
            )
        
        # Validate file types
        if not user_image.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="User image must be an image file")
        
        if not jewel_image.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="Jewel image must be an image file")
        
        # Generate unique filenames for temporary storage
        user_extension = os.path.splitext(user_image.filename)[1] if user_image.filename else ".jpg"
        jewel_extension = os.path.splitext(jewel_image.filename)[1] if jewel_image.filename else ".jpg"
        
        user_temp_filename = f"temp_user_{uuid.uuid4().hex}{user_extension}"
        jewel_temp_filename = f"temp_jewel_{uuid.uuid4().hex}{jewel_extension}"
        
        user_image_path = os.path.join("images/user", user_temp_filename)
        jewel_image_path = os.path.join("images/jewel", jewel_temp_filename)
        
        print(f"Saving files to: {user_image_path}, {jewel_image_path}")
        
        # Save uploaded files temporarily
        with open(user_image_path, "wb") as buffer:
            shutil.copyfileobj(user_image.file, buffer)
        
        with open(jewel_image_path, "wb") as buffer:
            shutil.copyfileobj(jewel_image.file, buffer)
        
        # Validate saved images
        user_img = cv2.imread(user_image_path)
        jewel_img = cv2.imread(jewel_image_path)
        
        if user_img is None:
            os.remove(user_image_path)
            raise HTTPException(status_code=400, detail="Invalid user image file")
        
        if jewel_img is None:
            os.remove(jewel_image_path)
            os.remove(user_image_path)
            raise HTTPException(status_code=400, detail="Invalid jewel image file")
        
        print(f"Images loaded successfully: {user_img.shape}, {jewel_img.shape}")
        
        # Generate unique output filename
        timestamp = int(time.time())
        output_filename = f"result_{timestamp}.jpg"
        output_path = os.path.join("finaloutput", output_filename)
        
        print(f"Processing jewelry try-on with enhanced masking...")
        
        # Step 1: Process jewelry try-on
        result_image, placement_info = jewelry_system.process_image_with_jewelry(
            user_image_path, jewel_image_path, jewelry_type, output_path,
            remove_background=True, show_markers=False, size_multiplier=size_multiplier,
            auto_save=False  # We'll handle saving manually
        )
        
        if result_image is None:
            raise HTTPException(status_code=500, detail="Jewelry try-on processing failed")
        
        print(f"Jewelry try-on completed successfully")
        
        # Step 2: Enhanced inpainting with paper's masking techniques
        enhanced_filename = f"result_{timestamp}_enhanced_masking.jpg"
        enhanced_path = os.path.join("enhanced_results", enhanced_filename)
        
        print(f"Applying enhanced inpainting with paper's masking techniques...")
        enhanced_image, enhancement_info = inpaint_processor.process_result_with_inpainting(
            output_path, user_image_path, jewelry_type, placement_info,
            enhanced_path, enhancement_strength, custom_prompt
        )
        
        if enhanced_image is None:
            # If inpainting fails, use basic enhancement
            print("Inpainting failed, falling back to basic enhancement")
            enhanced_image, enhancement_info = result_processor.process_result(
                output_path, user_image_path, jewelry_type, enhanced_path, enhancement_strength
            )
            if enhanced_image is None:
                # If both fail, use original result
                enhanced_path = output_path
                enhanced_filename = output_filename
                print("All enhancement failed, using original result")
        
        # Prepare response
        response_data = {
            "success": True,
            "message": "Jewelry try-on with enhanced masking processed successfully",
            "processing_info": {
                "jewelry_type": jewelry_type,
                "size_multiplier": size_multiplier,
                "enhancement_strength": enhancement_strength,
                "custom_prompt": custom_prompt,
                "processing_time": time.time()
            },
            "files": {
                "original_result": {
                    "filename": output_filename,
                    "path": output_path,
                    "url": f"/api/download/{output_filename}"
                },
                "enhanced_masking_result": {
                    "filename": enhanced_filename,
                    "path": enhanced_path,
                    "url": f"/api/download/{enhanced_filename}"
                }
            },
            "placement_info": placement_info,
            "enhancement_info": enhancement_info
        }
        
        print(f"SUCCESS: Processing with enhanced masking completed!")
        print(f"Original result: {output_path}")
        print(f"Enhanced masking result: {enhanced_path}")
        
        # Clean up temporary files
        try:
            os.remove(user_image_path)
            os.remove(jewel_image_path)
            print("Temporary files cleaned up")
        except Exception as e:
            print(f"Warning: Failed to clean up temporary files: {str(e)}")
        
        return response_data
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error in inpainting processing: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Inpainting processing failed: {str(e)}")

@app.get("/api/images/user")
async def list_user_images():
    """List all uploaded user images"""
    try:
        user_dir = "images/user"
        if not os.path.exists(user_dir):
            return {"images": []}
        
        images = []
        for filename in os.listdir(user_dir):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                file_path = os.path.join(user_dir, filename)
                file_size = os.path.getsize(file_path)
                images.append({
                    "filename": filename,
                    "size": file_size,
                    "url": f"/api/download/{filename}"
                })
        
        return {"images": images}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list user images: {str(e)}")

@app.get("/api/images/jewel")
async def list_jewel_images():
    """List all uploaded jewel images"""
    try:
        jewel_dir = "images/jewel"
        if not os.path.exists(jewel_dir):
            return {"images": []}
        
        images = []
        for filename in os.listdir(jewel_dir):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                file_path = os.path.join(jewel_dir, filename)
                file_size = os.path.getsize(file_path)
                images.append({
                    "filename": filename,
                    "size": file_size,
                    "url": f"/api/download/{filename}"
                })
        
        return {"images": images}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list jewel images: {str(e)}")

@app.get("/api/results")
async def list_results():
    """List all processing results"""
    try:
        results = []
        
        # List original results
        finaloutput_dir = "finaloutput"
        if os.path.exists(finaloutput_dir):
            for filename in os.listdir(finaloutput_dir):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    file_path = os.path.join(finaloutput_dir, filename)
                    file_size = os.path.getsize(file_path)
                    results.append({
                        "filename": filename,
                        "type": "original",
                        "size": file_size,
                        "url": f"/api/download/{filename}"
                    })
        
        # List enhanced results
        enhanced_dir = "enhanced_results"
        if os.path.exists(enhanced_dir):
            for filename in os.listdir(enhanced_dir):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    file_path = os.path.join(enhanced_dir, filename)
                    file_size = os.path.getsize(file_path)
                    results.append({
                        "filename": filename,
                        "type": "enhanced",
                        "size": file_size,
                        "url": f"/api/download/{filename}"
                    })
        
        return {"results": results}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list results: {str(e)}")

@app.get("/api/download/{filename}")
async def download_file(filename: str):
    """Download a file by filename"""
    try:
        # Search in all directories
        search_dirs = ["images/user", "images/jewel", "finaloutput", "enhanced_results"]
        
        for directory in search_dirs:
            file_path = os.path.join(directory, filename)
            if os.path.exists(file_path):
                return FileResponse(
                    path=file_path,
                    filename=filename,
                    media_type="image/jpeg"
                )
        
        raise HTTPException(status_code=404, detail="File not found")
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Download failed: {str(e)}")

@app.get("/api/supported-jewelry-types")
async def get_supported_jewelry_types():
    """Get list of supported jewelry types"""
    return {
        "supported_types": jewelry_system.supported_jewelry_types,
        "descriptions": {
            "earring": "Earrings for ears",
            "nose_ring": "Nose rings/piercings",
            "bindi": "Forehead decoration",
            "necklace": "Neck jewelry",
            "bracelet": "Wrist jewelry",
            "ring": "Finger rings",
            "watch": "Wrist watches"
        }
    }

@app.post("/api/process-enhanced")
async def process_jewelry_enhanced(
    user_image: UploadFile = File(...),
    jewel_image: UploadFile = File(...),
    jewelry_type: str = Form(...),
    custom_prompt: str = Form(None),
    enhancement_strength: float = Form(0.7),
    size_multiplier: float = Form(1.0)
):
    """
    Process jewelry try-on with enhanced pose control and SAM integration
    """
    try:
        # Validate jewelry type
        if jewelry_type not in jewelry_system.supported_jewelry_types:
            raise HTTPException(
                status_code=400, 
                detail=f"Unsupported jewelry type. Supported types: {jewelry_system.supported_jewelry_types}"
            )
        
        # Validate enhancement strength
        if not 0.0 <= enhancement_strength <= 1.0:
            raise HTTPException(
                status_code=400,
                detail="Enhancement strength must be between 0.0 and 1.0"
            )
        
        # Generate unique filenames
        timestamp = int(time.time())
        user_filename = f"user_{timestamp}_{uuid.uuid4().hex[:8]}.jpg"
        jewel_filename = f"jewel_{timestamp}_{uuid.uuid4().hex[:8]}.jpg"
        output_filename = f"result_{timestamp}_enhanced.jpg"
        
        # Save uploaded files
        user_path = os.path.join("images/user", user_filename)
        jewel_path = os.path.join("images/jewel", jewel_filename)
        output_path = os.path.join("enhanced_results", output_filename)
        
        # Save user image
        with open(user_path, "wb") as buffer:
            shutil.copyfileobj(user_image.file, buffer)
        
        # Save jewel image
        with open(jewel_path, "wb") as buffer:
            shutil.copyfileobj(jewel_image.file, buffer)
        
        # Process with enhanced system
        result_image, processing_info = enhanced_system.process_image_with_enhanced_inpainting(
            user_path, jewel_path, jewelry_type, output_path,
            custom_prompt, enhancement_strength, size_multiplier
        )
        
        if result_image is None:
            raise HTTPException(
                status_code=500,
                detail=f"Processing failed: {processing_info.get('error', 'Unknown error')}"
            )
        
        # Get processing capabilities
        capabilities = enhanced_system.get_processing_capabilities()
        
        return {
            "success": True,
            "message": "Enhanced jewelry processing completed successfully",
            "processing_info": processing_info,
            "capabilities": capabilities,
            "files": {
                "enhanced_result": {
                    "filename": output_filename,
                    "url": f"/api/download/{output_filename}"
                }
            },
            "input_files": {
                "user_image": {
                    "filename": user_filename,
                    "url": f"/api/download/{user_filename}"
                },
                "jewel_image": {
                    "filename": jewel_filename,
                    "url": f"/api/download/{jewel_filename}"
                }
            }
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Enhanced processing failed: {str(e)}")

@app.get("/api/capabilities")
async def get_processing_capabilities():
    """Get information about processing capabilities"""
    try:
        capabilities = enhanced_system.get_processing_capabilities()
        return {
            "capabilities": capabilities,
            "enhanced_processing_available": capabilities.get('enhanced_processing', False),
            "pose_detection_available": capabilities.get('pose_detection', False),
            "sam_segmentation_available": capabilities.get('sam_segmentation', False),
            "controlnet_available": capabilities.get('controlnet', False)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get capabilities: {str(e)}")

@app.delete("/api/cleanup")
async def cleanup_files():
    """Clean up all uploaded files and results (for testing)"""
    try:
        # Clean up directories
        cleanup_dirs = ["images/user", "images/jewel", "finaloutput", "enhanced_results"]
        
        for directory in cleanup_dirs:
            if os.path.exists(directory):
                for filename in os.listdir(directory):
                    file_path = os.path.join(directory, filename)
                    if os.path.isfile(file_path):
                        os.remove(file_path)
        
        return {"message": "Cleanup completed successfully"}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Cleanup failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    print("Starting Jewelry Try-On API...")
    print("API Documentation: http://localhost:8000/api/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)
