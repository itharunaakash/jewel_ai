"use client"

import React, { useState, useRef } from "react"
import { Button } from "@/components/ui/button"
import { Card, CardContent } from "@/components/ui/card"
import { ArrowLeft, Upload, Download, Sparkles, Loader2, X, Check } from "lucide-react"
import { useRouter } from "next/navigation"
import { useToast } from "@/hooks/use-toast"
import { apiService, type ProcessingResult } from "@/lib/api"

interface JewelryItem {
  id: string
  src: string
  alt: string
  title: string
}

interface SelectedImages {
  userImage: File | null
  jewelryImage: File | null
  jewelryType: string
}

export default function TryPage() {
  const router = useRouter()
  const { toast } = useToast()
  
  // State management for image selection and processing
  const [selectedImages, setSelectedImages] = useState<SelectedImages>({
    userImage: null,
    jewelryImage: null,
    jewelryType: 'earring'
  })
  const [isProcessing, setIsProcessing] = useState(false)
  const [result, setResult] = useState<ProcessingResult | null>(null)
  const [supportedJewelryTypes, setSupportedJewelryTypes] = useState<string[]>([])
  const [useEnhancedProcessing, setUseEnhancedProcessing] = useState(false)
  const [customPrompt, setCustomPrompt] = useState('')
  const [enhancementStrength, setEnhancementStrength] = useState(0.7)
  const [capabilities, setCapabilities] = useState<any>(null)
  
  // Refs for file inputs
  const userImageInputRef = useRef<HTMLInputElement>(null)
  const jewelryImageInputRef = useRef<HTMLInputElement>(null)

  // Helper function to get full backend URL
  const getBackendUrl = (url: string) => {
    if (url.startsWith('http')) {
      return url
    }
    // If it's a relative URL, prepend the backend base URL
    const backendBaseUrl = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'
    return `${backendBaseUrl}${url.startsWith('/') ? '' : '/'}${url}`
  }

  // Static jewelry items for right scroller (Jewelry Collection from /jewelry folder)
  const jewelryItems: JewelryItem[] = [
    { id: "6", src: "/jewelry/elegant-diamond-ring-on-dark-background.jpg", alt: "Diamond Ring", title: "Diamond Ring" },
    { id: "7", src: "/jewelry/gold-necklace-with-pendant-luxury-jewelry.jpg", alt: "Gold Necklace", title: "Gold Necklace" },
    { id: "8", src: "/jewelry/pearl-earrings-elegant-white-background.jpg", alt: "Pearl Earrings", title: "Pearl Earrings" },
    { id: "9", src: "/jewelry/sapphire-bracelet-blue-gemstone-jewelry.jpg", alt: "Sapphire Bracelet", title: "Sapphire Bracelet" },
    { id: "10", src: "/jewelry/emerald-pendant-necklace-green-gemstone.jpg", alt: "Emerald Pendant", title: "Emerald Pendant" },
  ]

  // Load supported jewelry types and capabilities on component mount
  React.useEffect(() => {
    const loadData = async () => {
      try {
        // Load jewelry types
        const jewelryResponse = await apiService.getSupportedJewelryTypes()
        setSupportedJewelryTypes(jewelryResponse.supported_types || [])
        
        // Load capabilities
        const capabilitiesResponse = await apiService.getCapabilities()
        setCapabilities(capabilitiesResponse)
        
        // Enable enhanced processing if available
        if (capabilitiesResponse.enhanced_processing_available) {
          setUseEnhancedProcessing(true)
        }
      } catch (error) {
        console.error('Failed to load data:', error)
        // Fallback jewelry types if API fails
        setSupportedJewelryTypes([
          'earring',
          'necklace', 
          'ring',
          'bracelet',
          'nose_ring',
          'bindi',
          'watch'
        ])
      }
    }
    loadData()
  }, [])

  // Handle user image upload
  const handleUserImageUpload = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0]
    if (!file) return

    // Validate file type
    if (!file.type.startsWith('image/')) {
      toast({
        title: "Invalid file type",
        description: "Please select an image file (JPG, PNG, or JPEG)",
        variant: "destructive"
      })
      return
    }

    // Validate file size (max 10MB)
    if (file.size > 10 * 1024 * 1024) {
      toast({
        title: "File too large",
        description: "Please select an image smaller than 10MB",
        variant: "destructive"
      })
      return
    }

    setSelectedImages(prev => ({ ...prev, userImage: file }))
    toast({
      title: "User image selected",
      description: "Your photo has been uploaded successfully"
    })
  }

  // Handle jewelry image upload
  const handleJewelryImageUpload = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0]
    if (!file) return

    // Validate file type
    if (!file.type.startsWith('image/')) {
      toast({
        title: "Invalid file type",
        description: "Please select an image file (JPG, PNG, or JPEG)",
        variant: "destructive"
      })
      return
    }

    // Validate file size (max 10MB)
    if (file.size > 10 * 1024 * 1024) {
      toast({
        title: "File too large",
        description: "Please select an image smaller than 10MB",
        variant: "destructive"
      })
      return
    }

    setSelectedImages(prev => ({ ...prev, jewelryImage: file }))
    toast({
      title: "Jewelry image selected",
      description: "Jewelry item has been selected successfully"
    })
  }

  // Handle jewelry type change
  const handleJewelryTypeChange = (type: string) => {
    setSelectedImages(prev => ({ ...prev, jewelryType: type }))
  }

  // Handle generate try-on
  const handleGenerate = async () => {
    if (!selectedImages.userImage || !selectedImages.jewelryImage) {
      toast({
        title: "Missing images",
        description: "Please select both a user image and jewelry image",
        variant: "destructive"
      })
      return
    }

    setIsProcessing(true)
    setResult(null)

    try {
      let response
      
      if (useEnhancedProcessing && capabilities?.enhanced_processing_available) {
        // Use enhanced processing
        response = await apiService.processJewelryEnhanced(
          selectedImages.userImage,
          selectedImages.jewelryImage,
          selectedImages.jewelryType,
          customPrompt || undefined,
          enhancementStrength,
          1.0  // size multiplier
        )
      } else {
        // Use basic processing
        response = await apiService.processJewelry(
          selectedImages.userImage,
          selectedImages.jewelryImage,
          selectedImages.jewelryType,
          enhancementStrength,
          1.0  // size multiplier
        )
      }

      setResult(response)
      toast({
        title: "Try-on generated successfully!",
        description: useEnhancedProcessing ? "Enhanced virtual jewelry try-on is ready" : "Your virtual jewelry try-on is ready"
      })
    } catch (error) {
      console.error('Error generating try-on:', error)
      toast({
        title: "Generation failed",
        description: "Failed to generate virtual try-on. Please try again.",
        variant: "destructive"
      })
    } finally {
      setIsProcessing(false)
    }
  }

  // Handle download result
  const handleDownloadResult = () => {
    if (result?.files?.enhanced_result?.url) {
      const downloadUrl = getBackendUrl(result.files.enhanced_result.url)
      
      const link = document.createElement('a')
      link.href = downloadUrl
      link.download = result.files.enhanced_result.filename
      document.body.appendChild(link)
      link.click()
      document.body.removeChild(link)
    }
  }

  // Handle reset
  const handleReset = () => {
    setSelectedImages({
      userImage: null,
      jewelryImage: null,
      jewelryType: 'earring'
    })
    setResult(null)
    if (userImageInputRef.current) userImageInputRef.current.value = ''
    if (jewelryImageInputRef.current) jewelryImageInputRef.current.value = ''
  }

  return (
    <div className="min-h-screen bg-background">
      {/* Header */}
      <header className="flex items-center justify-between px-6 py-4 border-b border-border/60">
        <div className="flex items-center gap-4">
          <Button variant="ghost" size="sm" onClick={() => router.back()} className="gap-2">
            <ArrowLeft className="w-4 h-4" />
          </Button>
          <div className="flex items-center gap-2">
            <Sparkles className="w-6 h-6 text-primary" />
            <h1 className="text-xl font-serif font-semibold tracking-wide">VirtuOrna</h1>
          </div>
        </div>
        {/* <h2 className="text-lg font-medium">Virtual Showcase</h2> */}
      </header>

      {/* Main Content */}
      <div className="flex h-[calc(100vh-73px)]">
        {/* Left Scroller - User Image Upload */}
        <div className="w-1/4 border-r border-border/60 flex flex-col">
          <div className="p-4 border-b border-border/60">
            <div className="flex items-center justify-between mb-2">
              <h3 className="font-medium">Your Photo</h3>
              <Button 
                size="sm" 
                variant="outline" 
                onClick={() => userImageInputRef.current?.click()} 
                className="gap-2"
              >
                <Upload className="w-4 h-4" />
                Upload
              </Button>
            </div>
            <p className="text-sm text-muted-foreground">Upload your photo to try on jewelry virtually</p>
            <input
              ref={userImageInputRef}
              type="file"
              accept="image/*"
              onChange={handleUserImageUpload}
              className="hidden"
            />
          </div>

          <div className="flex-1 overflow-y-auto p-4">
            {selectedImages.userImage ? (
              <Card className="mb-4">
                <CardContent className="p-2">
                  <div className="w-full h-48 bg-muted/30 rounded-lg overflow-hidden mb-2 flex items-center justify-center">
                    <img 
                      src={URL.createObjectURL(selectedImages.userImage)} 
                      alt="Your photo" 
                      className="max-w-full max-h-full object-contain rounded-lg"
                    />
                  </div>
                  <div className="flex items-center justify-between">
                    <p className="text-sm font-medium text-center flex-1">{selectedImages.userImage.name}</p>
                    <Button
                      size="sm"
                      variant="ghost"
                      onClick={() => setSelectedImages(prev => ({ ...prev, userImage: null }))}
                      className="h-6 w-6 p-0"
                    >
                      <X className="w-4 h-4" />
                    </Button>
                  </div>
                </CardContent>
              </Card>
            ) : (
              <div className="w-full h-48 bg-muted/30 rounded-lg flex items-center justify-center border-2 border-dashed border-muted-foreground/25">
                <div className="text-center">
                  <Upload className="w-8 h-8 text-muted-foreground mx-auto mb-2" />
                  <p className="text-sm text-muted-foreground">No photo selected</p>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Center Display Area */}
        <div className="flex-1 flex flex-col items-center justify-center bg-gradient-to-br from-background via-background/95 to-accent/10 p-6">
           {result ? (
            <div className="text-center max-w-lg">
              <div className="max-w-80 max-h-96 bg-card rounded-2xl shadow-lg overflow-hidden mb-6 flex items-center justify-center">
                <img
                   src={getBackendUrl(result.files.enhanced_result?.url || result.files.original_result.url)}
                   alt="Virtual try-on result"
                  className="max-w-full max-h-full object-contain"
                />
              </div>
              <h3 className="text-2xl font-serif font-medium mb-4">Your Virtual Try-On</h3>
              <div className="flex gap-3 justify-center">
                <Button onClick={handleDownloadResult} size="lg" className="gap-2">
                <Download className="w-5 h-5" />
                  Download Result
                </Button>
                <Button onClick={handleReset} variant="outline" size="lg" className="gap-2">
                  <X className="w-5 h-5" />
                  Try Another
              </Button>
              </div>
            </div>
          ) : selectedImages.userImage ? (
            <div className="text-center max-w-lg">
              <div className="max-w-80 max-h-96 bg-card rounded-2xl shadow-lg overflow-hidden mb-6 flex items-center justify-center">
                <img
                  src={URL.createObjectURL(selectedImages.userImage)}
                  alt="Your photo"
                  className="max-w-full max-h-full object-contain"
                />
              </div>
              
              {/* Jewelry Type Selection */}
        <div className="mb-6">
          <label className="block text-sm font-medium mb-3 text-center">Select Jewelry Type</label>
          <div className="relative">
            <select
              value={selectedImages.jewelryType}
              onChange={(e) => handleJewelryTypeChange(e.target.value)}
              className="w-full max-w-xs px-4 py-3 border border-border rounded-lg bg-background text-foreground text-center font-medium shadow-sm hover:border-primary/50 focus:border-primary focus:ring-2 focus:ring-primary/20 transition-all duration-200 appearance-none cursor-pointer"
            >
              {supportedJewelryTypes.length > 0 ? (
                supportedJewelryTypes.map((type) => (
                  <option key={type} value={type}>
                    {type.charAt(0).toUpperCase() + type.slice(1).replace('_', ' ')}
                  </option>
                ))
              ) : (
                <option value="earring">Earring</option>
              )}
            </select>
            <div className="absolute inset-y-0 right-0 flex items-center pr-3 pointer-events-none">
              <svg className="w-4 h-4 text-muted-foreground" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
              </svg>
            </div>
          </div>
          <p className="text-xs text-muted-foreground text-center mt-2">
            Choose the type of jewelry for accurate placement
          </p>
        </div>

        {/* Enhanced Processing Options */}
        {capabilities?.enhanced_processing_available && (
          <div className="mb-6 p-4 bg-accent/10 rounded-lg border border-accent/20">
            <div className="flex items-center justify-between mb-3">
              <label className="text-sm font-medium">Enhanced Processing</label>
              <div className="flex items-center space-x-2">
                <input
                  type="checkbox"
                  id="enhanced-processing"
                  checked={useEnhancedProcessing}
                  onChange={(e) => setUseEnhancedProcessing(e.target.checked)}
                  className="w-4 h-4 text-primary bg-background border-border rounded focus:ring-primary focus:ring-2"
                />
                <label htmlFor="enhanced-processing" className="text-xs text-muted-foreground">
                  Use AI-powered pose detection & SAM
                </label>
              </div>
            </div>
            
            {useEnhancedProcessing && (
              <div className="space-y-3">
                <div>
                  <label className="block text-xs font-medium mb-2">Custom Prompt (Optional)</label>
                  <input
                    type="text"
                    value={customPrompt}
                    onChange={(e) => setCustomPrompt(e.target.value)}
                    placeholder="e.g., elegant gold necklace, luxury jewelry"
                    className="w-full px-3 py-2 text-sm border border-border rounded-md bg-background text-foreground placeholder:text-muted-foreground focus:border-primary focus:ring-1 focus:ring-primary/20"
                  />
                </div>
                
                <div>
                  <label className="block text-xs font-medium mb-2">
                    Enhancement Strength: {Math.round(enhancementStrength * 100)}%
                  </label>
                  <input
                    type="range"
                    min="0.1"
                    max="1.0"
                    step="0.1"
                    value={enhancementStrength}
                    onChange={(e) => setEnhancementStrength(parseFloat(e.target.value))}
                    className="w-full h-2 bg-border rounded-lg appearance-none cursor-pointer slider"
                  />
                </div>
                
                <div className="flex items-center space-x-4 text-xs text-muted-foreground">
                  {capabilities.pose_detection && (
                    <div className="flex items-center space-x-1">
                      <div className="w-2 h-2 bg-green-500 rounded-full"></div>
                      <span>Pose Detection</span>
                    </div>
                  )}
                  {capabilities.sam_segmentation && (
                    <div className="flex items-center space-x-1">
                      <div className="w-2 h-2 bg-blue-500 rounded-full"></div>
                      <span>SAM Segmentation</span>
                    </div>
                  )}
                  {capabilities.controlnet && (
                    <div className="flex items-center space-x-1">
                      <div className="w-2 h-2 bg-purple-500 rounded-full"></div>
                      <span>ControlNet</span>
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
        )}

              {/* Selected Jewelry Type Display */}
              {selectedImages.jewelryImage && (
                <div className="mb-4 p-3 bg-accent/20 rounded-lg border border-accent/30">
                  <div className="flex items-center justify-center gap-2">
                    <Check className="w-4 h-4 text-primary" />
                    <span className="text-sm font-medium">
                      {selectedImages.jewelryType.charAt(0).toUpperCase() + selectedImages.jewelryType.slice(1).replace('_', ' ')} selected
                    </span>
                  </div>
                </div>
              )}

              {/* Generate Button */}
              <Button 
                onClick={handleGenerate} 
                size="lg" 
                disabled={!selectedImages.jewelryImage || isProcessing}
                className="gap-2"
              >
                {isProcessing ? (
                  <>
                    <Loader2 className="w-5 h-5 animate-spin" />
                    Generating...
                  </>
                ) : (
                  <>
                    <Sparkles className="w-5 h-5" />
                    Generate Try-On
                  </>
                )}
              </Button>
              
              {!selectedImages.jewelryImage && (
                <p className="text-sm text-muted-foreground mt-2">
                  Please select a jewelry item from the right panel
                </p>
              )}
            </div>
          ) : (
            <div className="text-center max-w-md">
              <div className="w-32 h-32 bg-muted/30 rounded-full flex items-center justify-center mx-auto mb-6">
                <Sparkles className="w-16 h-16 text-muted-foreground" />
              </div>
              <h3 className="text-xl font-serif font-medium mb-4">Upload Your Photo</h3>
              <p className="text-muted-foreground mb-4">Upload your photo to start your virtual jewelry try-on experience</p>
              <Button 
                onClick={() => userImageInputRef.current?.click()} 
                size="lg" 
                className="gap-2"
              >
                <Upload className="w-5 h-5" />
                Upload Photo
              </Button>
            </div>
          )}
        </div>

        {/* Right Scroller - Jewelry Items */}
        <div className="w-1/4 border-l border-border/60 flex flex-col">
          <div className="p-4 border-b border-border/60">
            <div className="flex items-center justify-between mb-2">
              <h3 className="font-medium">Jewelry Collection</h3>
              <Button 
                size="sm" 
                variant="outline" 
                onClick={() => jewelryImageInputRef.current?.click()} 
                className="gap-2"
              >
                <Upload className="w-4 h-4" />
                Upload
              </Button>
            </div>
            <p className="text-sm text-muted-foreground">Select a jewelry piece for virtual try-on</p>
            <input
              ref={jewelryImageInputRef}
              type="file"
              accept="image/*"
              onChange={handleJewelryImageUpload}
              className="hidden"
            />
          </div>

          <div className="flex-1 overflow-y-auto p-4 space-y-4">
            {/* Uploaded jewelry image */}
            {selectedImages.jewelryImage && (
              <Card className="ring-2 ring-primary">
                <CardContent className="p-2">
                  <div className="w-full h-48 bg-muted/30 rounded-lg overflow-hidden mb-2 flex items-center justify-center">
                    <img 
                      src={URL.createObjectURL(selectedImages.jewelryImage)} 
                      alt="Selected jewelry" 
                      className="max-w-full max-h-full object-contain rounded-lg"
                    />
                  </div>
                  <div className="flex items-center justify-between">
                    <p className="text-sm font-medium text-center flex-1">{selectedImages.jewelryImage.name}</p>
                    <div className="flex items-center gap-1">
                      <Check className="w-4 h-4 text-primary" />
                      <Button
                        size="sm"
                        variant="ghost"
                        onClick={() => setSelectedImages(prev => ({ ...prev, jewelryImage: null }))}
                        className="h-6 w-6 p-0"
                      >
                        <X className="w-4 h-4" />
                      </Button>
                    </div>
                  </div>
                </CardContent>
              </Card>
            )}

            {/* Static jewelry items */}
            {jewelryItems.map((item) => (
              <Card
                key={item.id}
                className={`cursor-pointer transition-all duration-200 hover:shadow-md ${
                  selectedImages.jewelryImage ? "opacity-50" : ""
                }`}
                onClick={() => {
                  // Convert static image to File object for API compatibility
                  fetch(item.src)
                    .then(res => res.blob())
                    .then(blob => {
                      const file = new File([blob], `${item.title}.jpg`, { type: 'image/jpeg' })
                      setSelectedImages(prev => ({ ...prev, jewelryImage: file }))
                      toast({
                        title: "Jewelry selected",
                        description: `${item.title} has been selected for try-on`
                      })
                    })
                    .catch(error => {
                      console.error('Error loading jewelry image:', error)
                      toast({
                        title: "Selection failed",
                        description: "Failed to select jewelry item. Please try again.",
                        variant: "destructive"
                      })
                    })
                }}
              >
                <CardContent className="p-1">
                  <div className="w-full h-48 bg-muted/30 rounded-lg overflow-hidden mb-2 flex items-center justify-center">
                    <img src={item.src || "/placeholder.svg"} alt={item.alt} className="max-w-full max-h-full object-contain" />
                  </div>
                  <p className="text-sm font-medium text-center">{item.title}</p>
                </CardContent>
              </Card>
            ))}
          </div>
        </div>
      </div>
    </div>
  )
}
