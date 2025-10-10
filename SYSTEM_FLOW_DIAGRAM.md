# Virtual Jewelry Try-On System - Flow Diagram

## Complete System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                           VIRTUAL JEWELRY TRY-ON SYSTEM                        │
└─────────────────────────────────────────────────────────────────────────────────┘

┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   FRONTEND      │    │    BACKEND      │    │   EXTERNAL      │
│   (Next.js)     │    │   (FastAPI)     │    │   SERVICES      │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│ 1. User Upload  │    │ 2. API Handler  │    │ 3. SD API       │
│    Interface    │◄──►│   main.py       │◄──►│  (Optional)     │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│ Image Selection │    │ File Validation │    │ SAM Model       │
│ & Configuration │    │ & Storage       │    │ (Optional)      │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│ Jewelry Type    │    │ Pose Detection  │    │ CLIP Model      │
│ Selection       │    │ pose_detection_ │    │ (Optional)      │
│                 │    │ image.py        │    │                 │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│ Processing      │    │ Landmark        │    │ ReferenceNet    │
│ Options         │    │ Extraction      │    │ (Optional)      │
│                 │    │ (468 face +     │    │                 │
│                 │    │  33 pose +      │    │                 │
│                 │    │  42 hand)       │    │                 │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│ Generate        │    │ Jewelry         │    │ Enhanced        │
│ Try-On Button   │    │ Placement       │    │ Processing      │
│                 │    │ jewelry_overlayer│    │ (Optional)      │
│                 │    │ .py             │    │                 │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│ Processing      │    │ Background      │    │ Mask Generation │
│ Status          │    │ Removal         │    │ & Refinement    │
│                 │    │ (rembg)         │    │                 │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│ Result          │    │ Dynamic         │    │ Inpainting      │
│ Display         │    │ Scaling         │    │ & Enhancement   │
│                 │    │ dynamic_scaling │    │                 │
│                 │    │ _system.py      │    │                 │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│ Download        │    │ Alpha Blending  │    │ Quality         │
│ & Share         │    │ & Overlay       │    │ Assessment      │
│                 │    │                 │    │                 │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## Detailed Processing Pipeline

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              PROCESSING PIPELINE                               │
└─────────────────────────────────────────────────────────────────────────────────┘

INPUT IMAGES
     │
     ▼
┌─────────────────┐
│ User Image      │
│ + Jewelry Image │
└─────────────────┘
     │
     ▼
┌─────────────────┐
│ File Validation │
│ & Storage       │
└─────────────────┘
     │
     ▼
┌─────────────────┐
│ MediaPipe       │
│ Pose Detection  │
│ (Holistic)      │
└─────────────────┘
     │
     ▼
┌─────────────────┐
│ Landmark        │
│ Extraction      │
│ • 468 Face      │
│ • 33 Pose       │
│ • 42 Hand       │
└─────────────────┘
     │
     ▼
┌─────────────────┐
│ Jewelry Type    │
│ Detection       │
│ & Positioning   │
└─────────────────┘
     │
     ▼
┌─────────────────┐
│ Background      │
│ Removal         │
│ (rembg)         │
└─────────────────┘
     │
     ▼
┌─────────────────┐
│ Dynamic         │
│ Scaling         │
│ Calculation     │
└─────────────────┘
     │
     ▼
┌─────────────────┐
│ Jewelry         │
│ Overlay         │
│ (Alpha Blending)│
└─────────────────┘
     │
     ▼
┌─────────────────┐
│ Enhanced        │
│ Processing      │
│ (Optional)      │
└─────────────────┘
     │
     ▼
┌─────────────────┐
│ Result          │
│ Generation      │
│ & Storage       │
└─────────────────┘
     │
     ▼
┌─────────────────┐
│ API Response    │
│ & File URLs     │
└─────────────────┘
```

## Enhanced Processing Flow (Optional)

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                           ENHANCED PROCESSING FLOW                             │
└─────────────────────────────────────────────────────────────────────────────────┘

BASIC RESULT
     │
     ▼
┌─────────────────┐
│ SAM Mask        │
│ Generation      │
│ (Optional)      │
└─────────────────┘
     │
     ▼
┌─────────────────┐
│ CLIP Feature    │
│ Extraction      │
│ (Optional)      │
└─────────────────┘
     │
     ▼
┌─────────────────┐
│ ReferenceNet    │
│ Integration     │
│ (Optional)      │
└─────────────────┘
     │
     ▼
┌─────────────────┐
│ ControlNet      │
│ Pose Control    │
│ (Optional)      │
└─────────────────┘
     │
     ▼
┌─────────────────┐
│ Iterative       │
│ Mask Refinement │
│ (MLP)           │
└─────────────────┘
     │
     ▼
┌─────────────────┐
│ Attention       │
│ Guidance        │
│ (Optional)      │
└─────────────────┘
     │
     ▼
┌─────────────────┐
│ Stable          │
│ Diffusion       │
│ Inpainting      │
│ (Optional)      │
└─────────────────┘
     │
     ▼
┌─────────────────┐
│ Enhanced        │
│ Result          │
└─────────────────┘
```

## Key Components and Their Roles

### Frontend Components
- **Home Page**: Landing page with jewelry showcase
- **Try Page**: Main virtual try-on interface
- **Image Upload**: User photo and jewelry selection
- **Configuration**: Processing options and settings
- **Result Display**: Show generated try-on results

### Backend Components
- **main.py**: FastAPI application and API endpoints
- **jewelry_tryon_system.py**: Core try-on processing
- **pose_detection_image.py**: MediaPipe pose detection
- **jewelry_overlayer.py**: Jewelry placement and overlay
- **enhanced_masking_system.py**: Advanced masking techniques
- **dynamic_scaling_system.py**: Body-proportional scaling
- **jewelry_inpaint_processor.py**: Inpainting and enhancement

### External Services
- **Stable Diffusion API**: Advanced inpainting (optional)
- **SAM Model**: Segmentation for mask generation (optional)
- **CLIP Model**: Semantic feature extraction (optional)
- **ReferenceNet**: Ornament feature extraction (optional)

## Data Flow

```
User Input → File Upload → Validation → Pose Detection → Landmark Extraction → 
Jewelry Positioning → Background Removal → Dynamic Scaling → Alpha Blending → 
Enhanced Processing (Optional) → Result Generation → API Response → Frontend Display
```

## Error Handling Flow

```
Error Detection → Error Classification → Fallback Selection → 
Graceful Degradation → Error Response → User Notification
```

## Performance Optimization

```
Memory Management → Resource Cleanup → Caching → 
Parallel Processing → Quality vs Speed Trade-offs → 
Production Optimization
```
