/**
 * API service for communicating with the backend
 * All endpoints include /api prefix as required
 */

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

// API endpoints with /api prefix
export const API_ENDPOINTS = {
  // Root endpoint
  ROOT: `${API_BASE_URL}/api/`,
  
  // Upload endpoints
  UPLOAD_USER: `${API_BASE_URL}/api/upload/user`,
  UPLOAD_JEWEL: `${API_BASE_URL}/api/upload/jewel`,
  
  // Processing endpoints
  PROCESS: `${API_BASE_URL}/api/process`,
  PROCESS_INPAINT: `${API_BASE_URL}/api/process-inpaint`,
  
  // List endpoints
  LIST_USER_IMAGES: `${API_BASE_URL}/api/images/user`,
  LIST_JEWEL_IMAGES: `${API_BASE_URL}/api/images/jewel`,
  LIST_RESULTS: `${API_BASE_URL}/api/results`,
  
  // Utility endpoints
  DOWNLOAD: `${API_BASE_URL}/api/download`,
  SUPPORTED_JEWELRY_TYPES: `${API_BASE_URL}/api/supported-jewelry-types`,
  CLEANUP: `${API_BASE_URL}/api/cleanup`,
} as const

// API service class for making requests
export class ApiService {
  private baseUrl: string

  constructor(baseUrl: string = API_BASE_URL) {
    this.baseUrl = baseUrl
  }

  // Generic request method
  private async request<T>(
    endpoint: string,
    options: RequestInit = {}
  ): Promise<T> {
    const url = `${this.baseUrl}${endpoint}`
    
    try {
      const response = await fetch(url, {
        headers: {
          'Content-Type': 'application/json',
          ...options.headers,
        },
        ...options,
      })

      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`)
      }

      return await response.json()
    } catch (error) {
      console.error(`API request failed for ${endpoint}:`, error)
      throw error
    }
  }

  // Upload user image
  async uploadUserImage(file: File): Promise<any> {
    const formData = new FormData()
    formData.append('file', file)

    return this.request('/api/upload/user', {
      method: 'POST',
      body: formData,
      headers: {}, // Let browser set Content-Type for FormData
    })
  }

  // Upload jewel image
  async uploadJewelImage(file: File): Promise<any> {
    const formData = new FormData()
    formData.append('file', file)

    return this.request('/api/upload/jewel', {
      method: 'POST',
      body: formData,
      headers: {}, // Let browser set Content-Type for FormData
    })
  }

  // Process jewelry try-on
  async processJewelry(
    userImage: File,
    jewelImage: File,
    jewelryType: string,
    enhancementStrength: number = 0.7,
    sizeMultiplier: number = 1.0
  ): Promise<any> {
    const formData = new FormData()
    formData.append('user_image', userImage)
    formData.append('jewel_image', jewelImage)
    formData.append('jewelry_type', jewelryType)
    formData.append('enhancement_strength', enhancementStrength.toString())
    formData.append('size_multiplier', sizeMultiplier.toString())

    return this.request('/api/process', {
      method: 'POST',
      body: formData,
      headers: {}, // Let browser set Content-Type for FormData
    })
  }

  // Process jewelry with inpainting
  async processJewelryWithInpainting(
    userImage: File,
    jewelImage: File,
    jewelryType: string,
    enhancementStrength: number = 0.7,
    sizeMultiplier: number = 1.0,
    customPrompt?: string
  ): Promise<any> {
    const formData = new FormData()
    formData.append('user_image', userImage)
    formData.append('jewel_image', jewelImage)
    formData.append('jewelry_type', jewelryType)
    formData.append('enhancement_strength', enhancementStrength.toString())
    formData.append('size_multiplier', sizeMultiplier.toString())
    if (customPrompt) {
      formData.append('custom_prompt', customPrompt)
    }

    return this.request('/api/process-inpaint', {
      method: 'POST',
      body: formData,
      headers: {}, // Let browser set Content-Type for FormData
    })
  }

  // List user images
  async listUserImages(): Promise<any> {
    return this.request('/api/images/user')
  }

  // List jewel images
  async listJewelImages(): Promise<any> {
    return this.request('/api/images/jewel')
  }

  // List results
  async listResults(): Promise<any> {
    return this.request('/api/results')
  }

  // Get supported jewelry types
  async getSupportedJewelryTypes(): Promise<any> {
    return this.request('/api/supported-jewelry-types')
  }

  // Cleanup files
  async cleanupFiles(): Promise<any> {
    return this.request('/api/cleanup', {
      method: 'DELETE',
    })
  }

  // Enhanced processing with pose control and SAM
  async processJewelryEnhanced(
    userImage: File,
    jewelImage: File,
    jewelryType: string,
    customPrompt?: string,
    enhancementStrength: number = 0.7,
    sizeMultiplier: number = 1.0
  ): Promise<ProcessingResult> {
    const formData = new FormData()
    formData.append('user_image', userImage)
    formData.append('jewel_image', jewelImage)
    formData.append('jewelry_type', jewelryType)
    if (customPrompt) {
      formData.append('custom_prompt', customPrompt)
    }
    formData.append('enhancement_strength', enhancementStrength.toString())
    formData.append('size_multiplier', sizeMultiplier.toString())

    return this.request<ProcessingResult>('/api/process-enhanced', {
      method: 'POST',
      body: formData,
      headers: {}, // Let browser set Content-Type for FormData
    })
  }

  // Get processing capabilities
  async getCapabilities(): Promise<any> {
    return this.request('/api/capabilities')
  }

  // Get download URL for a file
  getDownloadUrl(filename: string): string {
    return `${this.baseUrl}/api/download/${filename}`
  }
}

// Export default instance
export const apiService = new ApiService()

// Export types
export interface JewelryItem {
  id: string
  src: string
  alt: string
  title: string
}

export interface ProcessingResult {
  success: boolean
  message: string
  files: {
    original_result: {
      filename: string
      path: string
      url: string
    }
    enhanced_result?: {
      filename: string
      path: string
      url: string
    }
    inpaint_enhanced_result?: {
      filename: string
      path: string
      url: string
    }
  }
  placement_info?: any
  enhancement_info?: any
}
